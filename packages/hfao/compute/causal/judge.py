"""Stage 3 — LLM-judge causal attribution (SPEC §8.1).

Renders a compact view of the failing trace, asks the configured judge model
*"which agent and which step caused the failure, and why?"*, and returns
ranked :class:`CausalEdge` hypotheses with confidence.

**Critical UX rule (§8.1, Appendix C rule 2):** every edge emitted here
carries ``method = "LLM_JUDGE"`` and an explicit evidence string, so the UI
and MCP can label these as *hypotheses, not verdicts*. Per-edge
``replay_supported`` is set from the framework registry — Stage 3 never
fabricates replay support.

The judge backend is a :class:`Judge` protocol so:

  * **Production** uses ``AnthropicJudge`` → ``OpenAIJudge`` → ``HFJudge``
    based on ``HFAO_JUDGE_PROVIDER`` (Appendix A defaults: Q-1 resolution).
  * **AC tests** inject a ``DeterministicJudge`` so coverage doesn't require
    network or API keys.

Constructing a real provider's client is **lazy**: imports happen only on
first use, so installing one of the optional SDKs is not required for
non-judge code paths.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Protocol, cast

from hfao.compute.causal.replay_support import framework_of, is_replay_supported
from hfao.schema.causal import CausalEdge

if TYPE_CHECKING:
    from hfao.config import HFAOConfig
    from hfao.schema.events import Observation

# Default candidate set size (§8.1).
TOP_K = 5

JUDGE_SYSTEM_PROMPT = (
    "You are an HFAO causal-attribution judge. You are given a structured "
    "summary of a failing multi-agent trace. Identify which agent and which "
    "step most likely caused the failure, and explain why in one sentence. "
    "If the evidence is weak, say so by lowering the confidence. Reply ONLY "
    "with a JSON object of the form: "
    '{"hypotheses": [{"observation_id": "...", "confidence": 0.0..1.0, '
    '"reason": "..."}]} ranked by confidence descending, max 5 entries. '
    "These are hypotheses, not verdicts."
)


@dataclass(frozen=True)
class JudgeHypothesis:
    """One judge-attributed hypothesis before it becomes a ``CausalEdge``."""

    observation_id: str
    confidence: float
    reason: str


class Judge(Protocol):
    """Pluggable backend: render the trace + return ranked hypotheses."""

    model: str

    def attribute(
        self,
        observations: Sequence[Observation],
        candidates: Sequence[Observation],
    ) -> list[JudgeHypothesis]: ...


@dataclass
class DeterministicJudge:
    """Test/CI-friendly judge with no network.

    Picks the *latest error-status candidate* (falling back to the latest
    candidate) and assigns ``confidence = 0.6``. Reason quotes the
    observation's ``status_message`` when available. Deterministic given a
    fixed candidate list.
    """

    model: str = "deterministic-judge"

    def attribute(
        self,
        observations: Sequence[Observation],
        candidates: Sequence[Observation],
    ) -> list[JudgeHypothesis]:
        del observations
        if not candidates:
            return []
        ordered = sorted(candidates, key=lambda o: o.start_time, reverse=True)
        for o in ordered:
            if o.status == "error":
                return [
                    JudgeHypothesis(
                        observation_id=o.observation_id,
                        confidence=0.6,
                        reason=(
                            o.status_message
                            or f"latest error in {o.name!r} (no status_message)"
                        ),
                    )
                ]
        latest = ordered[0]
        return [
            JudgeHypothesis(
                observation_id=latest.observation_id,
                confidence=0.4,
                reason=f"no explicit error; latest activity at {latest.name!r}",
            )
        ]


# §8.1 / Q-1 default model per provider rung. HFAO_JUDGE_MODEL's
# Appendix A default names the Anthropic model; it is only passed to another
# provider when the user overrode it.
_DEFAULT_JUDGE_MODEL = "claude-haiku-4-5"
_PROVIDER_DEFAULT_MODEL = {"anthropic": "claude-haiku-4-5", "openai": "gpt-4o-mini"}


def select_judge(config: HFAOConfig) -> Judge:
    """Resolve the configured judge per §16 Q-1 fallback chain.

    Order: configured provider → Anthropic → OpenAI → HF Inference Provider.
    A rung is taken only when it is usable now: its SDK is importable and
    its credential is present (``ANTHROPIC_API_KEY`` / ``OPENAI_API_KEY`` /
    a Hugging Face token). SDK clients are still built lazily on first use.

    Each rung gets its own model: ``HFAO_JUDGE_MODEL`` for the configured
    provider only, otherwise the rung's §8.1 / Q-1 default
    (``claude-haiku-4-5`` for Anthropic, ``gpt-4o-mini`` for OpenAI). The HF rung has no
    specified default model (SPEC §16 Q-29), so it is used only when HF is
    the configured provider and ``HFAO_JUDGE_MODEL`` was set; no model id
    is invented.

    When no rung is usable, the configured provider's judge is returned
    unchanged; it fails on first use, so Stage 3 is skipped
    (``skipped_judge=True``) rather than shipping stub ``LLM_JUDGE`` edges.
    What should happen in that case is SPEC §16 Q-29 (pending).
    """
    chain: list[str] = [
        config.judge_provider,
        "anthropic",
        "openai",
        "hf",
    ]
    seen: set[str] = set()
    for provider in chain:
        if provider in seen:
            continue
        seen.add(provider)
        try:
            return _build_provider(provider, config)
        except (ImportError, RuntimeError):
            continue
    return _construct(config.judge_provider, _model_for(config.judge_provider, config))


def select_usable_judge(config: HFAOConfig) -> Judge | None:
    """Like :func:`select_judge`, but ``None`` when no rung is usable now.

    Callers that have a non-LLM fallback of their own (the §8.4 monitor
    NL→SQL keyword template) use this so they never hand work to a judge
    that is certain to fail on first use.
    """
    seen: set[str] = set()
    for provider in (config.judge_provider, "anthropic", "openai", "hf"):
        if provider in seen:
            continue
        seen.add(provider)
        try:
            return _build_provider(provider, config)
        except (ImportError, RuntimeError):
            continue
    return None


def _model_overridden(config: HFAOConfig) -> bool:
    return config.judge_model != _DEFAULT_JUDGE_MODEL


def _model_for(provider: str, config: HFAOConfig) -> str:
    """Model id for one rung of the chain.

    ``HFAO_JUDGE_MODEL`` names a model of the *configured* provider, so it
    is only ever handed to that provider; a fallback rung gets its own §8.1
    / Q-1 default (Anthropic never receives e.g. ``gpt-4o``).
    """
    if provider == config.judge_provider and (
        provider == "anthropic" or _model_overridden(config)
    ):
        return config.judge_model
    return _PROVIDER_DEFAULT_MODEL.get(provider, config.judge_model)


def _require_sdk(module: str) -> None:
    if importlib.util.find_spec(module) is None:
        raise ImportError(f"judge SDK {module!r} is not installed")


def _require_env(var: str) -> None:
    if not os.environ.get(var):
        raise RuntimeError(f"{var} is not set")


def _construct(provider: str, model: str) -> Judge:
    if provider == "anthropic":
        return AnthropicJudge(model=model)
    if provider == "openai":
        return OpenAIJudge(model=model)
    if provider == "hf":
        return HFJudge(model=model)
    raise RuntimeError(f"unknown judge provider: {provider!r}")


def _build_provider(provider: str, config: HFAOConfig) -> Judge:
    """Construct ``provider``'s judge, or raise if it is not usable now."""
    if provider == "anthropic":
        _require_sdk("anthropic")
        _require_env("ANTHROPIC_API_KEY")
    elif provider == "openai":
        _require_sdk("openai")
        _require_env("OPENAI_API_KEY")
    elif provider == "hf":
        if provider != config.judge_provider or not _model_overridden(config):
            raise RuntimeError("no HF Inference Provider judge model configured")
        from huggingface_hub import get_token

        if get_token() is None:
            raise RuntimeError("no Hugging Face token available")
    return _construct(provider, _model_for(provider, config))


@dataclass
class AnthropicJudge:
    model: str

    _client: Any = field(default=None, init=False, repr=False)

    def _ensure_client(self) -> Any:
        if self._client is None:
            import anthropic  # type: ignore[import-not-found]  # optional dep

            self._client = anthropic.Anthropic()  # pyright: ignore[reportUnknownMemberType]
        return self._client  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]

    def attribute(
        self,
        observations: Sequence[Observation],
        candidates: Sequence[Observation],
    ) -> list[JudgeHypothesis]:
        prompt = _render_trace(observations, candidates)
        return _parse_judge_json(self.complete(system=JUDGE_SYSTEM_PROMPT, user=prompt))

    def complete(self, *, system: str, user: str) -> str:
        """Plain-text completion (§8.4 monitor NL→SQL uses this)."""
        client = self._ensure_client()
        resp = client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return _extract_anthropic_text(resp)


@dataclass
class OpenAIJudge:
    model: str

    _client: Any = field(default=None, init=False, repr=False)

    def _ensure_client(self) -> Any:
        if self._client is None:
            import openai  # type: ignore[import-not-found]  # optional dep

            self._client = openai.OpenAI()  # pyright: ignore[reportUnknownMemberType]
        return self._client  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]

    def attribute(
        self,
        observations: Sequence[Observation],
        candidates: Sequence[Observation],
    ) -> list[JudgeHypothesis]:
        prompt = _render_trace(observations, candidates)
        return _parse_judge_json(self.complete(system=JUDGE_SYSTEM_PROMPT, user=prompt))

    def complete(self, *, system: str, user: str) -> str:
        """JSON-mode completion (§8.4 monitor NL→SQL uses this)."""
        client = self._ensure_client()
        resp = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            response_format={"type": "json_object"},
        )
        return resp.choices[0].message.content or "{}"


@dataclass
class HFJudge:
    """HF Inference Provider chat completion."""

    model: str

    _client: Any = field(default=None, init=False, repr=False)

    def _ensure_client(self) -> Any:
        if self._client is None:
            from huggingface_hub import InferenceClient

            self._client = InferenceClient()
        return self._client

    def attribute(
        self,
        observations: Sequence[Observation],
        candidates: Sequence[Observation],
    ) -> list[JudgeHypothesis]:
        prompt = _render_trace(observations, candidates)
        return _parse_judge_json(self.complete(system=JUDGE_SYSTEM_PROMPT, user=prompt))

    def complete(self, *, system: str, user: str) -> str:
        """Chat completion (§8.4 monitor NL→SQL uses this)."""
        client = self._ensure_client()
        resp = client.chat_completion(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=1024,
        )
        return resp.choices[0].message.content or "{}"


# --------------------------------------------------------------------------- #


def stage3_judge(
    observations: list[Observation],
    hint_edges: list[CausalEdge],
    *,
    judge: Judge,
    k: int = TOP_K,
) -> list[CausalEdge]:
    """Run the LLM judge and return up to ``k`` ranked ``LLM_JUDGE`` edges.

    Candidate selection: the targets of the highest-confidence ``hint_edges``
    (deduped). If there are none, fall back to all observations with
    ``status == "error"``; if still empty, the last ``k`` observations.

    Every emitted edge:
      - has ``method = "LLM_JUDGE"`` and ``edge_type = "DECISIVE_ERROR"``;
      - quotes the judge's reason in ``evidence``;
      - sets ``replay_supported`` from the per-observation framework registry
        (not the trace-wide flag — Stage 2 selects per node);
      - sets ``judge_model`` to ``judge.model``;
      - links the failure target to itself (source = target = the candidate)
        — Stage 3 attributes blame to *the* observation; HANDOFF lineage that
        led to it is already on the Stage 1 edges.

    Confidence is clamped to ``[0.0, 1.0]``; a hypothesis whose confidence
    is not a finite number (NaN, ±inf) is dropped — ``min(1.0, nan)`` would
    otherwise rank it above every real edge.
    """
    if not observations:
        return []
    candidates = _select_candidates(observations, hint_edges, k=k)
    if not candidates:
        return []
    # A judge may repeat an observation id; keep its highest-confidence
    # hypothesis so the persisted edge (keyed without confidence) is the
    # strongest one, then apply the k cap.
    best: dict[str, JudgeHypothesis] = {}
    for hyp in judge.attribute(observations, candidates):
        try:
            conf = float(hyp.confidence)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(conf):
            continue
        prev = best.get(hyp.observation_id)
        if prev is None or conf > float(prev.confidence):
            best[hyp.observation_id] = hyp
    hypotheses = sorted(best.values(), key=lambda h: float(h.confidence), reverse=True)
    by_id = {o.observation_id: o for o in observations}
    project_id = observations[0].project_id
    trace_id = observations[0].trace_id
    now = datetime.now(timezone.utc)
    out: list[CausalEdge] = []
    for hyp in hypotheses[:k]:
        target = by_id.get(hyp.observation_id)
        if target is None:
            # Judge hallucinated an observation id; skip silently — never
            # invent an edge.
            continue
        conf = float(hyp.confidence)
        if not math.isfinite(conf):
            continue
        # Per-observation replay support only — a trace-wide answer would
        # claim replay for e.g. a CrewAI span in a LangGraph-rooted trace.
        per_obs_replay = is_replay_supported(framework_of(target))
        out.append(
            CausalEdge(
                project_id=project_id,
                trace_id=trace_id,
                source_observation_id=target.observation_id,
                target_observation_id=target.observation_id,
                edge_type="DECISIVE_ERROR",
                confidence=max(0.0, min(1.0, conf)),
                method="LLM_JUDGE",
                evidence=hyp.reason,
                replay_supported=per_obs_replay,
                judge_model=judge.model,
                computed_at=now,
            )
        )
    out.sort(key=lambda e: e.confidence, reverse=True)
    return out


# --------------------------------------------------------------------------- #


def _select_candidates(
    observations: list[Observation],
    hint_edges: list[CausalEdge],
    *,
    k: int,
) -> list[Observation]:
    """Pick the top-k candidate observations for the judge to weigh."""
    by_id = {o.observation_id: o for o in observations}
    # Targets of hint edges, ranked by hint confidence.
    seen: set[str] = set()
    ranked: list[Observation] = []
    for edge in sorted(hint_edges, key=lambda e: e.confidence, reverse=True):
        oid = edge.target_observation_id
        if oid in seen:
            continue
        target = by_id.get(oid)
        if target is None:
            continue
        seen.add(oid)
        ranked.append(target)
        if len(ranked) >= k:
            return ranked
    # Pad with error observations not already in the list.
    for o in observations:
        if o.status == "error" and o.observation_id not in seen:
            seen.add(o.observation_id)
            ranked.append(o)
            if len(ranked) >= k:
                return ranked
    # Final fallback: the latest few observations by start_time.
    if not ranked:
        return sorted(observations, key=lambda o: o.start_time, reverse=True)[:k]
    return ranked


# Prompt budget (private, not tunables): per-field excerpt length and a hard
# cap on the rendered prompt so a 10k-span trace cannot overflow the judge's
# context window.
_EXCERPT_CHARS = 500
_MAX_PROMPT_CHARS = 60_000
_MIN_FIELD_CHARS = 64


def _excerpt(text: str | None, limit: int) -> str | None:
    if text is None:
        return None
    return text[:limit]


def _ancestry(
    candidate: Observation, by_id: dict[str, Observation]
) -> list[Observation]:
    """``[root, ..., candidate]`` via ``parent_observation_id``; stops at a
    missing parent and guards against cycles."""
    chain = [candidate]
    seen = {candidate.observation_id}
    parent_id = candidate.parent_observation_id
    while parent_id and parent_id not in seen:
        parent = by_id.get(parent_id)
        if parent is None:
            break
        chain.append(parent)
        seen.add(parent_id)
        parent_id = parent.parent_observation_id
    chain.reverse()
    return chain


def _render_observation(o: Observation, limit: int) -> dict[str, object]:
    """One trajectory step. ``limit`` bounds input/output/argument excerpts;
    at ``limit == 0`` bodies are dropped and labels cut to a short prefix."""
    label = max(limit, _MIN_FIELD_CHARS)
    return {
        "observation_id": o.observation_id,
        "parent": o.parent_observation_id,
        "agent": o.agent_id,
        "agent_role": o.agent_role,
        "type": o.type,
        "name": _excerpt(o.name, label),
        "status": o.status,
        "status_message": _excerpt(o.status_message, label),
        "model": o.model,
        "input": _excerpt(o.input, limit) if limit else None,
        "output": _excerpt(o.output, limit) if limit else None,
        "tool_calls": [
            {"name": _excerpt(t.name, label), "arguments": _excerpt(t.arguments, limit)}
            for t in o.tool_calls
        ],
        "duration_ms": o.duration_ms,
    }


def _render_trace(
    observations: Sequence[Observation], candidates: Sequence[Observation]
) -> str:
    """Compact JSON view of the top-k candidate trajectories (§8.1 Stage 3).

    One trajectory per candidate: its ancestor chain from the root down to
    the candidate, each step with truncated ``status_message`` / inline
    ``input`` / ``output`` / tool-call arguments (offloaded ``*_ref`` bodies
    are not dereferenced — compute does no storage I/O). The result is kept
    under ``_MAX_PROMPT_CHARS``: ancestors farthest from each candidate are
    elided first (counted in ``elided``), then excerpts shrink. The
    candidates themselves always survive.
    """
    by_id = {o.observation_id: o for o in observations}
    chains = [_ancestry(c, by_id) for c in candidates]
    keep = max((len(c) for c in chains), default=1)
    limit = _EXCERPT_CHARS
    while True:
        payload: dict[str, object] = {
            "candidates": sorted({c.observation_id for c in candidates}),
            "trajectories": [
                {
                    "candidate": chain[-1].observation_id,
                    "elided": max(0, len(chain) - keep),
                    "trajectory": [
                        _render_observation(o, limit) for o in chain[-keep:]
                    ],
                }
                for chain in chains
            ],
        }
        text = json.dumps(payload, default=str)
        if len(text) <= _MAX_PROMPT_CHARS:
            return text
        if keep > 1:
            keep //= 2
        elif limit > 0:
            limit //= 2
        else:
            return text


def _extract_anthropic_text(response: Any) -> str:
    """Concatenate text blocks from an Anthropic ``Messages.create`` response."""
    pieces: list[str] = []
    for block in getattr(response, "content", []) or []:
        text = getattr(block, "text", None)
        if text:
            pieces.append(text)
    return "".join(pieces) if pieces else "{}"


def _first_json_object(text: str) -> dict[str, object]:
    """Return the first JSON object embedded in ``text``.

    Tolerates code fences, a ``json`` marker, a prose preamble and trailing
    prose by scanning for each ``{`` and attempting a decode there. An object
    carrying a ``hypotheses`` key is preferred over an earlier object.
    Raises ``ValueError`` when the reply contains no JSON object at all, so a
    parse failure is distinguishable from a judge that blamed nothing.
    """
    decoder = json.JSONDecoder()
    first: dict[str, object] | None = None
    pos = 0
    while True:
        idx = text.find("{", pos)
        if idx < 0:
            break
        try:
            obj, end = decoder.raw_decode(text, idx)
        except json.JSONDecodeError:
            pos = idx + 1
            continue
        if isinstance(obj, dict):
            found = cast("dict[str, object]", obj)
            if "hypotheses" in found:
                return found
            if first is None:
                first = found
        pos = max(end, idx + 1)
    if first is None:
        raise ValueError("judge reply contained no JSON object")
    return first


def _parse_judge_json(raw: str) -> list[JudgeHypothesis]:
    """Parse the judge JSON envelope; tolerate code fences and stray prose.

    Raises ``ValueError`` when no JSON object can be found (the pipeline then
    reports ``skipped_judge=True``). Returns ``[]`` for a valid object with
    no usable hypotheses — the genuine "judge blamed nothing" case. Entries
    with a missing id, or a confidence that is a bool or not a finite number,
    are dropped — never invent an edge.
    """
    payload = _first_json_object(raw)
    raw_hypotheses = payload.get("hypotheses")
    if not isinstance(raw_hypotheses, list):
        return []
    out: list[JudgeHypothesis] = []
    for entry in cast("list[object]", raw_hypotheses):
        if not isinstance(entry, dict):
            continue
        item = cast("dict[str, object]", entry)
        oid = item.get("observation_id")
        conf = item.get("confidence")
        reason = item.get("reason") or ""
        if oid is None or isinstance(conf, bool):
            continue
        if not isinstance(conf, (int, float, str)):
            continue
        try:
            conf_f = float(conf)
        except ValueError:
            continue
        if not math.isfinite(conf_f):
            continue
        out.append(
            JudgeHypothesis(
                observation_id=str(oid),
                confidence=conf_f,
                reason=str(reason),
            )
        )
    return out


__all__ = [
    "AnthropicJudge",
    "DeterministicJudge",
    "HFJudge",
    "JUDGE_SYSTEM_PROMPT",
    "Judge",
    "JudgeHypothesis",
    "OpenAIJudge",
    "TOP_K",
    "select_judge",
    "select_usable_judge",
    "stage3_judge",
]
