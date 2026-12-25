"""Stage 1 — static dataflow extraction (SPEC §8.1).

Builds the static :class:`CausalEdge` records of a single trace's
observations, using only static lexical/structural analysis (no
LLM, no replay). The five edge classes per §8.1:

  * **parent/child span** — always found, low base confidence.
  * **HANDOFF** — explicit ``handoff_target_agent_id`` set, or the OTel-GenAI
    handoff operation, or A2A task lineage from ``metadata['a2a.task_id']``.
  * **TOOL_DEPENDENCY** — tool args contain a substring (``≥ MIN_LEN`` chars)
    of a prior observation's output.
  * **PROMPT_CONDITIONING** — a ``GENERATION``'s input contains a prior
    sibling's output.
  * **DATAFLOW (retrieval→generation)** — a ``RETRIEVAL``'s output appears in
    the next ``GENERATION``'s input.

Several classes can link the same pair of observations. The ``causal_edges``
key holds one STATIC row per (source, target), so they are collapsed to one
edge: the highest-confidence class, with the evidence of all (§16 Q-30).

Tunables per §8.1:

  * ``MIN_LEN`` — substring match length, 32 chars.
  * ``MAX_LOOKBACK_SPANS`` — cap pairwise comparisons, 50.
  * ``MIN_SIM`` (cosine, optional embedding pass) — 0.85; not used at Stage 1
    unless an embedding hook is wired (Phase 2).

Output is deterministic given an input observation list: edges are returned
sorted by ``(source_observation_id, target_observation_id)``.

``replay_supported`` is set per edge from the framework of the edge's
target — the same key and predicate Stage 2's ``rank_for_replay`` uses.

This module is **pure** — no I/O, no network, no storage. The pipeline
(:mod:`hfao.compute.causal.pipeline`) is responsible for persistence.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING

import msgspec

from hfao.compute.causal.replay_support import framework_of, is_replay_supported
from hfao.schema.causal import CausalEdge

if TYPE_CHECKING:
    from collections.abc import Sequence

    from hfao.schema.causal import EdgeType
    from hfao.schema.events import Observation, ToolCall

# Tunables (§8.1)
MIN_LEN = 32
MAX_LOOKBACK_SPANS = 50

# Base confidence by edge type. Calibrated so the most structurally clear
# signals score highest; LLM-judge edges land later with their own scores.
_CONF_PARENT = 0.30
_CONF_HANDOFF = 0.95
_CONF_HANDOFF_DERIVED = 0.75  # derived from A2A metadata, not explicit field
_CONF_TOOL_DEPENDENCY = 0.85
_CONF_PROMPT_CONDITIONING = 0.70
_CONF_RETRIEVAL_TO_GEN = 0.80


def stage1_static(observations: list[Observation]) -> list[CausalEdge]:
    """Return all static causal edges for ``observations``.

    Empty input → empty output. Observations are processed in their given
    order; the caller is responsible for sorting by ``start_time`` if a
    chronological pass matters (the parent/child relations don't depend on it).
    """
    if not observations:
        return []
    ctx = _Ctx(
        project_id=observations[0].project_id,
        trace_id=observations[0].trace_id,
        now=datetime.now(timezone.utc),
        # Per-target flag: the same key + predicate Stage 2's rank_for_replay
        # uses, so no edge claims replay support for a span Stage 2 won't
        # replay.
        replay={
            o.observation_id: is_replay_supported(framework_of(o))
            for o in observations
        },
    )
    edges: list[CausalEdge] = []

    edges.extend(_parent_child(observations, ctx))
    edges.extend(_handoffs(observations, ctx))
    edges.extend(_tool_dependency(observations, ctx))
    edges.extend(_prompt_conditioning(observations, ctx))
    edges.extend(_retrieval_to_generation(observations, ctx))

    return _collapse(edges)


def _collapse(edges: list[CausalEdge]) -> list[CausalEdge]:
    """One edge per (source, target), sorted by that pair (§16 Q-30)."""
    pairs: dict[tuple[str, str], list[CausalEdge]] = {}
    for e in edges:
        pairs.setdefault((e.source_observation_id, e.target_observation_id), []).append(e)
    out: list[CausalEdge] = []
    for _, group in sorted(pairs.items()):
        group.sort(key=lambda e: (-e.confidence, e.edge_type))
        evidence = "; ".join(dict.fromkeys(e.evidence for e in group))
        out.append(msgspec.structs.replace(group[0], evidence=evidence))
    return out


# --------------------------------------------------------------------------- #


def _empty_bodies() -> dict[str, _Body]:
    return {}


@dataclass
class _Ctx:
    """Per-trace state shared by the edge extractors."""

    project_id: str
    trace_id: str
    now: datetime
    replay: dict[str, bool]
    # Indexed bodies, cached per observation so each text is indexed once no
    # matter how many lookback comparisons it takes part in.
    outputs: dict[str, _Body] = field(default_factory=_empty_bodies)
    inputs: dict[str, _Body] = field(default_factory=_empty_bodies)

    def edge(
        self,
        *,
        source: str,
        target: str,
        edge_type: EdgeType,
        confidence: float,
        evidence: str,
    ) -> CausalEdge:
        return CausalEdge(
            project_id=self.project_id,
            trace_id=self.trace_id,
            source_observation_id=source,
            target_observation_id=target,
            edge_type=edge_type,
            confidence=confidence,
            method="STATIC",
            evidence=evidence,
            replay_supported=self.replay.get(target, False),
            computed_at=self.now,
        )

    def output_of(self, o: Observation) -> _Body:
        body = self.outputs.get(o.observation_id)
        if body is None:
            body = _Body((o.output or "").strip())
            self.outputs[o.observation_id] = body
        return body

    def input_of(self, o: Observation) -> _Body:
        body = self.inputs.get(o.observation_id)
        if body is None:
            body = _Body((o.input or "").strip())
            self.inputs[o.observation_id] = body
        return body


def _parent_child(obs: list[Observation], ctx: _Ctx) -> list[CausalEdge]:
    out: list[CausalEdge] = []
    for o in obs:
        if o.parent_observation_id:
            out.append(
                ctx.edge(
                    source=o.parent_observation_id,
                    target=o.observation_id,
                    edge_type="DATAFLOW",
                    confidence=_CONF_PARENT,
                    evidence="parent/child span relation from OTLP span graph",
                )
            )
    return out


def _handoffs(obs: list[Observation], ctx: _Ctx) -> list[CausalEdge]:
    """Two paths: explicit ``handoff_target_agent_id`` + A2A task lineage.

    An explicit handoff resolves to the target agent's first observation that
    starts at or after the handing-off observation, so ping-pong / supervisor
    patterns point forward in time. A handoff to the span's own agent is not a
    handoff (mirrors the A2A rule below), and a target agent that only appears
    *before* the handoff yields no edge — a backward edge is never a handoff.
    """
    out: list[CausalEdge] = []
    by_agent: dict[str, list[Observation]] = {}
    for o in obs:
        if o.agent_id:
            by_agent.setdefault(o.agent_id, []).append(o)
    for members in by_agent.values():
        members.sort(key=lambda m: (m.start_time, m.observation_id))
    for o in obs:
        target_agent = o.handoff_target_agent_id
        if not target_agent or target_agent == o.agent_id:
            continue
        resolved = next(
            (
                m
                for m in by_agent.get(target_agent, [])
                if m.start_time >= o.start_time
                and m.observation_id != o.observation_id
            ),
            None,
        )
        if resolved is None:
            continue
        out.append(
            ctx.edge(
                source=o.observation_id,
                target=resolved.observation_id,
                edge_type="HANDOFF",
                confidence=_CONF_HANDOFF,
                evidence=(
                    f"handoff_target_agent_id={target_agent!r} resolved to "
                    f"observation {resolved.observation_id!r}"
                ),
            )
        )
    out.extend(_a2a_handoffs(obs, ctx))
    return out


def _a2a_handoffs(obs: list[Observation], ctx: _Ctx) -> list[CausalEdge]:
    """Group spans by A2A task_id; chain them in start_time order."""
    by_task: dict[str, list[Observation]] = {}
    for o in obs:
        task = o.metadata.get("a2a.task_id") if o.metadata else None
        if task:
            by_task.setdefault(task, []).append(o)
    out: list[CausalEdge] = []
    for task, members in by_task.items():
        if len(members) < 2:
            continue
        ordered = sorted(members, key=lambda o: o.start_time)
        for prev, nxt in zip(ordered, ordered[1:], strict=False):
            if prev.agent_id == nxt.agent_id:
                # Same agent within a task is not a handoff.
                continue
            out.append(
                ctx.edge(
                    source=prev.observation_id,
                    target=nxt.observation_id,
                    edge_type="HANDOFF",
                    confidence=_CONF_HANDOFF_DERIVED,
                    evidence=(
                        f"A2A task lineage: shared a2a.task_id={task!r} across "
                        f"distinct agents {prev.agent_id!r} → {nxt.agent_id!r}"
                    ),
                )
            )
    return out


def _tool_dependency(obs: list[Observation], ctx: _Ctx) -> list[CausalEdge]:
    """Tool args quote a prior observation's output (≥ ``MIN_LEN`` chars).

    Arguments come from ``tool_calls``. A ``TOOL`` observation none of whose
    tool calls carries ``≥ MIN_LEN`` chars of arguments falls back to its
    ``input``: for a TOOL span that *is* the invocation arguments
    (OpenInference ``input.value`` → ``input``, §5.3). It is a fallback, not
    an addition, so a span carrying both never gets a duplicate edge.
    """
    out: list[CausalEdge] = []
    for i, target in enumerate(obs):
        if target.type != "TOOL" and not target.tool_calls:
            continue
        candidates: list[tuple[str, _Body]] = []
        for tc in target.tool_calls:
            args = _Body((tc.arguments or "").strip())
            if len(args.raw) >= MIN_LEN:
                candidates.append((tc.name, args))
        if not candidates and target.type == "TOOL":
            fallback = ctx.input_of(target)
            if len(fallback.raw) >= MIN_LEN:
                candidates.append((target.name, fallback))
        linked: set[str] = set()  # sources already linked to this target
        for label, args in candidates:
            for prior in _lookback(obs, i):
                if prior.observation_id == target.observation_id:
                    continue
                if prior.observation_id in linked:
                    continue
                prior_output = ctx.output_of(prior)
                if len(prior_output.raw) < MIN_LEN:
                    continue
                if _shares_body(prior_output, args):
                    linked.add(prior.observation_id)
                    out.append(
                        ctx.edge(
                            source=prior.observation_id,
                            target=target.observation_id,
                            edge_type="TOOL_DEPENDENCY",
                            confidence=_CONF_TOOL_DEPENDENCY,
                            evidence=(
                                f"tool {label!r} arguments quote a "
                                f"≥{MIN_LEN}-char substring of an earlier "
                                f"observation's output"
                            ),
                        )
                    )
                    break  # one TOOL_DEPENDENCY edge per (source, target) pair
    return out


def _prompt_conditioning(obs: list[Observation], ctx: _Ctx) -> list[CausalEdge]:
    """``GENERATION``'s input quotes a prior sibling's output."""
    out: list[CausalEdge] = []
    for i, target in enumerate(obs):
        if target.type != "GENERATION":
            continue
        target_input = ctx.input_of(target)
        if len(target_input.raw) < MIN_LEN:
            continue
        for prior in _lookback(obs, i):
            if prior.parent_observation_id != target.parent_observation_id:
                continue
            if prior.observation_id == target.observation_id:
                continue
            prior_output = ctx.output_of(prior)
            if len(prior_output.raw) < MIN_LEN:
                continue
            if _shares_body(prior_output, target_input):
                out.append(
                    ctx.edge(
                        source=prior.observation_id,
                        target=target.observation_id,
                        edge_type="PROMPT_CONDITIONING",
                        confidence=_CONF_PROMPT_CONDITIONING,
                        evidence=(
                            "GENERATION input contains a sibling observation's "
                            "output verbatim"
                        ),
                    )
                )
                break
    return out


def _retrieval_to_generation(
    obs: list[Observation], ctx: _Ctx
) -> list[CausalEdge]:
    """Most recent ``RETRIEVAL`` whose output appears in the next ``GENERATION``."""
    out: list[CausalEdge] = []
    for i, target in enumerate(obs):
        if target.type != "GENERATION":
            continue
        target_input = ctx.input_of(target)
        if len(target_input.raw) < MIN_LEN:
            continue
        for prior in _lookback(obs, i):
            if prior.type != "RETRIEVAL":
                continue
            prior_output = ctx.output_of(prior)
            if len(prior_output.raw) < MIN_LEN:
                continue
            if _shares_body(prior_output, target_input):
                out.append(
                    ctx.edge(
                        source=prior.observation_id,
                        target=target.observation_id,
                        edge_type="DATAFLOW",
                        confidence=_CONF_RETRIEVAL_TO_GEN,
                        evidence=(
                            "RETRIEVAL output appears in the next GENERATION's "
                            "input — likely RAG conditioning"
                        ),
                    )
                )
                break  # take the most recent retrieval only
    return out


# --------------------------------------------------------------------------- #
# Substring matching
# --------------------------------------------------------------------------- #


def _lookback(obs: list[Observation], i: int) -> list[Observation]:
    """Return up to ``MAX_LOOKBACK_SPANS`` observations preceding index ``i``."""
    start = max(0, i - MAX_LOOKBACK_SPANS)
    return list(reversed(obs[start:i]))


def _json_string_leaves(value: object, out: list[str]) -> None:
    """Collect the string leaves (not dict keys) of a decoded JSON value."""
    if isinstance(value, str):
        out.append(value)
    elif isinstance(value, dict):
        for v in value.values():  # pyright: ignore[reportUnknownVariableType]  # decoded JSON
            _json_string_leaves(v, out)  # pyright: ignore[reportUnknownArgumentType]  # decoded JSON
    elif isinstance(value, list):
        for v in value:  # pyright: ignore[reportUnknownVariableType]  # decoded JSON
            _json_string_leaves(v, out)  # pyright: ignore[reportUnknownArgumentType]  # decoded JSON


def _match_views(text: str, min_len: int = MIN_LEN) -> list[str]:
    """The texts a body is matched as: the raw text plus, when it parses as
    JSON, each decoded string leaf of at least ``min_len`` chars.

    Tool arguments (and many bodies) are JSON, where non-ASCII characters,
    quotes and newlines are escaped; matching the decoded leaves lets a raw
    quote be found inside an escaped one. Leaves are separate views, so a
    match never spans two leaves. Decoding never lengthens a string, so the
    raw-length pre-checks stay valid.
    """
    leaves: list[str] = []
    if text[:1] in ("{", "[", '"'):
        try:
            _json_string_leaves(json.loads(text), leaves)
        except (ValueError, RecursionError):  # not JSON, or nested too deeply
            return [text]
    return list(dict.fromkeys([text, *(leaf for leaf in leaves if len(leaf) >= min_len)]))


def _block_len(min_len: int) -> int:
    return max(1, min_len // 2)


def _all_grams(views: Sequence[str], k: int) -> set[str]:
    return {v[j : j + k] for v in views for j in range(len(v) - k + 1)}


def _aligned_blocks(text: str, k: int) -> dict[str, list[int]]:
    blocks: dict[str, list[int]] = {}
    for p in range(0, len(text) - k + 1, k):
        blocks.setdefault(text[p : p + k], []).append(p)
    return blocks


class _Needle:
    """The texts that windows of ``min_len`` chars are looked up in."""

    # A search reads the whole text, an index costs about 500 searches. Most
    # needles need a few searches or none, and lists of the same ids in another
    # order need one for nearly every window.
    _SEARCHES = 64

    __slots__ = ("_min_len", "_searches", "_views", "_windows", "grams")

    def __init__(self, views: Sequence[str], min_len: int) -> None:
        self._views = views
        self._min_len = min_len
        self._searches = 0
        self._windows: set[str] | None = None
        self.grams = _all_grams(views, _block_len(min_len))

    def __contains__(self, window: str) -> bool:
        if self._windows is None:
            if self._searches < self._SEARCHES:
                self._searches += 1
                return any(window in v for v in self._views)
            self._windows = _all_grams(self._views, self._min_len)
        return window in self._windows


def _match_indexed(
    haystack: str,
    hay_blocks: dict[str, list[int]],
    needle: _Needle,
    min_len: int,
) -> bool:
    """Exact test: does ``haystack`` share a ``min_len``-char substring with
    any text of ``needle``?

    With ``k = min_len // 2`` any shared run of ``≥ min_len`` chars contains a
    whole haystack block aligned at a multiple of ``k``, and that block is a
    k-gram of the needle — so no match is missed by probing aligned blocks
    only. For each hit block at offset ``p`` the ``min_len`` haystack windows
    containing it (start in ``[p + k - min_len, p]``) are tested for
    membership in the needle, which rules out false positives. That test is
    kept for windows whose first and last ``k`` chars are k-grams of the needle
    too.
    """
    needle_grams = needle.grams
    k = _block_len(min_len)
    hits = hay_blocks.keys() & needle_grams
    if not hits:
        return False
    checked: set[str] = set()
    for block in hits:
        for p in hay_blocks[block]:
            lo = max(0, p + k - min_len)
            hi = min(p, len(haystack) - min_len)
            for s in range(lo, hi + 1):
                window = haystack[s : s + min_len]
                if window[:k] not in needle_grams or window[-k:] not in needle_grams:
                    continue
                if window in checked:
                    continue
                checked.add(window)
                if window in needle:
                    return True
    return False


class _Body:
    """A body text plus its lazily built match indexes.

    Cost: ``O(len(text))`` once per body to index it (all k-grams when used
    as a needle, aligned blocks when used as a haystack), then
    ``O(len(haystack) / k)`` set work per comparison, plus window checks only
    on block hits — instead of an ``O(len(needle) * len(haystack))`` scan.
    """

    __slots__ = ("_blocks", "_needle", "_views", "raw")

    def __init__(self, raw: str) -> None:
        self.raw = raw
        self._views: list[str] | None = None
        self._needle: _Needle | None = None
        self._blocks: list[tuple[str, dict[str, list[int]]]] | None = None

    @property
    def views(self) -> list[str]:
        if self._views is None:
            self._views = _match_views(self.raw)
        return self._views

    @property
    def needle(self) -> _Needle:
        if self._needle is None:
            self._needle = _Needle(self.views, MIN_LEN)
        return self._needle

    @property
    def blocks(self) -> list[tuple[str, dict[str, list[int]]]]:
        if self._blocks is None:
            k = _block_len(MIN_LEN)
            self._blocks = [(v, _aligned_blocks(v, k)) for v in self.views]
        return self._blocks


def _shares_body(haystack: _Body, needle: _Body) -> bool:
    """True iff any view of ``haystack`` shares a ``≥ MIN_LEN``-char
    substring with any view of ``needle``."""
    if len(haystack.raw) < MIN_LEN or len(needle.raw) < MIN_LEN:
        return False
    return any(
        _match_indexed(hv, hb, needle.needle, MIN_LEN)
        for hv, hb in haystack.blocks
    )


def shares_substring(haystack: str, needle: str, min_len: int) -> bool:
    """Return True iff ``haystack`` and ``needle`` share a substring of length
    ``≥ min_len`` (raw text, no JSON views).

    ``O(len(needle))`` to index the needle's k-grams plus
    ``O(len(haystack) / k)`` set work; see :func:`_match_indexed`.
    """
    if len(haystack) < min_len or len(needle) < min_len:
        return False
    k = _block_len(min_len)
    return _match_indexed(
        haystack,
        _aligned_blocks(haystack, k),
        _Needle([needle], min_len),
        min_len,
    )


# Expose tool_call helper for tests / Stage-2 wiring.
def extract_tool_call_inputs(o: Observation) -> list[ToolCall]:
    """Return ``o``'s tool calls in their declared order."""
    return list(o.tool_calls)


__all__ = [
    "MAX_LOOKBACK_SPANS",
    "MIN_LEN",
    "extract_tool_call_inputs",
    "stage1_static",
]
