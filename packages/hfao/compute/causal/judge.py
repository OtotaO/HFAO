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
first use, so installing one of the optional SDKs (extra ``hfao[judge]``)
is not required for non-judge code paths.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import math
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Protocol, cast

from hfao.compute.causal.replay_support import framework_of, is_replay_supported
from hfao.ingest.body_offload import ReadBackObservation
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
_PROVIDER_DEFAULT_MODEL = {"anthropic": "claude-haiku-4-5", "openai": "gpt-6-luna"}


def select_judge(config: HFAOConfig) -> Judge:
    """:func:`select_usable_judge`, or the configured provider's judge when
    no rung is usable; that one fails on first use, for callers that handle
    the failure themselves."""
    return select_usable_judge(config) or _construct(
        config.judge_provider, _model_for(config.judge_provider, config)
    )


def select_usable_judge(config: HFAOConfig) -> Judge | None:
    """Resolve the judge per the §16 Q-1 fallback chain, or ``None``.

    Order: configured provider → Anthropic → OpenAI → HF Inference Provider.
    A rung is taken only when it is usable now: its SDK is importable and
    its credential is present (``ANTHROPIC_API_KEY`` / ``OPENAI_API_KEY`` /
    a Hugging Face token). SDK clients are still built lazily on first use.

    ``HFAO_JUDGE_MODEL`` goes to the configured provider; an Anthropic or
    OpenAI fallback uses its §8.1 / Q-1 default. No default model is
    specified for HF, so that rung is skipped unless ``HFAO_JUDGE_MODEL``
    was set (§16 Q-29).
    """
    return _resolve(config)[0]


def why_no_judge(config: HFAOConfig) -> str:
    """For the log: what each rung of the chain lacks."""
    return "; ".join(_resolve(config)[1])


def _resolve(config: HFAOConfig) -> tuple[Judge | None, list[str]]:
    """The first usable rung's judge, and what the rungs before it lack."""
    seen: set[str] = set()
    lacking: list[str] = []
    for provider in (config.judge_provider, "anthropic", "openai", "hf"):
        if provider in seen:
            continue
        seen.add(provider)
        try:
            return _build_provider(provider, config), lacking
        except (ImportError, RuntimeError) as exc:
            lacking.append(str(exc))
    return None, lacking


def _model_overridden(config: HFAOConfig) -> bool:
    # The shipped compose files always pass HFAO_JUDGE_MODEL, so its presence
    # says nothing; a value other than the default is an explicit choice.
    return config.judge_model != _DEFAULT_JUDGE_MODEL


def _model_for(provider: str, config: HFAOConfig) -> str:
    """Model id for one rung of the chain.

    ``HFAO_JUDGE_MODEL`` names a model of the *configured* provider, so
    another rung gets its own §8.1 / Q-1 default (Anthropic never receives
    e.g. ``gpt-4o``). HF has no default and always gets the configured model.
    """
    if provider == config.judge_provider and (
        provider == "anthropic" or _model_overridden(config)
    ):
        return config.judge_model
    return _PROVIDER_DEFAULT_MODEL.get(provider, config.judge_model)


def _require_sdk(module: str) -> None:
    if importlib.util.find_spec(module) is None:
        raise ImportError(
            f"judge SDK {module!r} is not installed; run pip install 'hfao[judge]'"
        )


def load_judge_sdk(module: str) -> Any:
    """Import ``anthropic`` or ``openai``, both of the ``judge`` extra (§16 Q-51)."""
    _require_sdk(module)
    return importlib.import_module(module)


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
        if not _model_overridden(config):
            raise RuntimeError("no HF Inference Provider judge model configured")
        from huggingface_hub import get_token

        if get_token() is None:
            raise RuntimeError("no Hugging Face token available")
    return _construct(provider, _model_for(provider, config))


def _counted_transport(sdk: Any, on_request: Callable[[], None] | None) -> dict[str, Any]:
    """Client arguments that make ``sdk`` announce each HTTP request it sends.

    Both SDKs retry on their own, so one judge call can be several requests.
    An exception from ``on_request`` keeps that request from being sent.
    """
    if on_request is None:
        return {}

    def hook(_request: object) -> None:
        on_request()

    return {"http_client": sdk.DefaultHttpxClient(event_hooks={"request": [hook]})}


class _CountedJudge:
    """Any other judge, taken to send one request per call."""

    def __init__(self, judge: Judge, on_request: Callable[[], None]) -> None:
        self.model = judge.model
        self._judge = judge
        self._on_request = on_request

    def attribute(
        self,
        observations: Sequence[Observation],
        candidates: Sequence[Observation],
    ) -> list[JudgeHypothesis]:
        self._on_request()
        return self._judge.attribute(observations, candidates)


def count_requests(judge: Judge, on_request: Callable[[], None]) -> Judge:
    """``judge``, calling ``on_request`` before each request to its provider.

    Retries count as well. What ``on_request`` raises fails the call before
    the provider is reached (§16 Q-52). The judge must not have been used yet.
    """
    if isinstance(judge, (AnthropicJudge, OpenAIJudge, HFJudge)):
        judge.on_request = on_request
        return judge
    return _CountedJudge(judge, on_request)


@dataclass
class AnthropicJudge:
    model: str
    on_request: Callable[[], None] | None = field(default=None, repr=False)

    _client: Any = field(default=None, init=False, repr=False)

    def _ensure_client(self) -> Any:
        if self._client is None:
            sdk = load_judge_sdk("anthropic")
            self._client = sdk.Anthropic(**_counted_transport(sdk, self.on_request))
        return self._client

    def attribute(
        self,
        observations: Sequence[Observation],
        candidates: Sequence[Observation],
    ) -> list[JudgeHypothesis]:
        return _ask(self.complete, observations, candidates)

    def complete(self, *, system: str, user: str) -> str:
        """Plain-text completion (§8.4 monitor NL→SQL uses this)."""
        client = self._ensure_client()
        resp = client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        _assert_finished(resp, "stop_reason")
        return _extract_anthropic_text(resp)


@dataclass
class OpenAIJudge:
    model: str
    on_request: Callable[[], None] | None = field(default=None, repr=False)

    _client: Any = field(default=None, init=False, repr=False)

    def _ensure_client(self) -> Any:
        if self._client is None:
            sdk = load_judge_sdk("openai")
            self._client = sdk.OpenAI(**_counted_transport(sdk, self.on_request))
        return self._client

    def attribute(
        self,
        observations: Sequence[Observation],
        candidates: Sequence[Observation],
    ) -> list[JudgeHypothesis]:
        return _ask(self.complete, observations, candidates)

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
        _assert_finished(resp.choices[0], "finish_reason")
        return resp.choices[0].message.content or ""


@dataclass
class HFJudge:
    """HF Inference Provider chat completion."""

    model: str
    on_request: Callable[[], None] | None = field(default=None, repr=False)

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
        return _ask(self.complete, observations, candidates)

    def complete(self, *, system: str, user: str) -> str:
        """Chat completion (§8.4 monitor NL→SQL uses this)."""
        client = self._ensure_client()
        if self.on_request is not None:
            self.on_request()  # this SDK does not retry
        resp = client.chat_completion(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=1024,
        )
        _assert_finished(resp.choices[0], "finish_reason")
        return resp.choices[0].message.content or ""


# --------------------------------------------------------------------------- #


def stage3_judge(
    observations: list[Observation],
    hint_edges: list[CausalEdge],
    *,
    judge: Judge,
    k: int = TOP_K,
) -> list[CausalEdge]:
    """Run the LLM judge and return up to ``k`` ranked ``LLM_JUDGE`` edges.

    Candidate selection (§16 Q-65): observations with ``status == "error"``,
    those without a failed descendant first; then the targets of the
    highest-confidence ``hint_edges``. If there are neither, the last ``k``
    observations.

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

    Raises ``ValueError`` when the judge answered, but with nothing usable:
    that is not the same as blaming nothing (§16 Q-64).
    """
    if not observations:
        return []
    candidates = _select_candidates(observations, hint_edges, k=k)
    if not candidates:
        return []
    by_id = {o.observation_id: o for o in observations}
    # A judge may repeat an observation id; keep its highest-confidence
    # hypothesis so the persisted edge (keyed without confidence) is the
    # strongest one. An id that the judge made up never becomes an edge, nor
    # takes the place of a real one under the k cap.
    best: dict[str, JudgeHypothesis] = {}
    answer = judge.attribute(observations, candidates)
    for hyp in answer:
        try:
            conf = float(hyp.confidence)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(conf) or hyp.observation_id not in by_id:
            continue
        prev = best.get(hyp.observation_id)
        if prev is None or conf > float(prev.confidence):
            best[hyp.observation_id] = hyp
    if answer and not best:
        raise ValueError("the judge's answer contained no usable hypothesis")
    hypotheses = sorted(best.values(), key=lambda h: float(h.confidence), reverse=True)
    project_id = observations[0].project_id
    trace_id = observations[0].trace_id
    now = datetime.now(timezone.utc)
    out: list[CausalEdge] = []
    for hyp in hypotheses[:k]:
        target = by_id[hyp.observation_id]
        conf = float(hyp.confidence)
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
    """Pick the top-k candidate observations for the judge to weigh.

    What failed comes first (§16 Q-65): nearly every step is the target of
    some static edge, so ranked by those alone a failed step can be missing.
    """
    by_id = {o.observation_id: o for o in observations}
    ranked = {o.observation_id: o for o in _failed_first(observations, by_id)}
    # Then the targets of hint edges, ranked by hint confidence.
    for edge in sorted(hint_edges, key=lambda e: e.confidence, reverse=True):
        target = by_id.get(edge.target_observation_id)
        if target is not None:
            ranked.setdefault(target.observation_id, target)
    # Final fallback: the latest few observations by start_time.
    if not ranked:
        return sorted(observations, key=lambda o: o.start_time, reverse=True)[:k]
    return list(ranked.values())[:k]


def _failed_first(
    observations: list[Observation], by_id: dict[str, Observation]
) -> list[Observation]:
    """Failed observations, the earliest first, but those that contain another
    failed one last: a failure usually shows in every ancestor as well."""
    failed = [o for o in observations if o.status == "error"]
    ancestors: set[str] = set()
    for o in failed:
        parent = o.parent_observation_id
        while parent is not None and parent in by_id and parent not in ancestors:
            ancestors.add(parent)
            parent = by_id[parent].parent_observation_id
    return sorted(
        failed, key=lambda o: (o.observation_id in ancestors, o.start_time, o.observation_id)
    )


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
    notes: dict[str, object] = {}
    if isinstance(o, ReadBackObservation):
        notes = {
            k: v
            for k, v in (("input_note", o.input_note), ("output_note", o.output_note))
            if v is not None
        }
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
        **notes,
        "tool_calls": [
            {"name": _excerpt(t.name, label), "arguments": _excerpt(t.arguments, limit)}
            for t in o.tool_calls
        ],
        "duration_ms": o.duration_ms,
    }


def _ask(
    complete: Callable[..., str],
    observations: Sequence[Observation],
    candidates: Sequence[Observation],
) -> list[JudgeHypothesis]:
    """The model's hypotheses about the observations that it was shown.

    One about anything else is a guess and is dropped. ``ValueError`` when
    nothing is left of an answer that did blame something (§16 Q-64).
    """
    prompt = _render_trace(observations, candidates)
    shown = {
        step["observation_id"]
        for shown_candidate in json.loads(prompt)["trajectories"]
        for step in shown_candidate["trajectory"]
    }
    hypotheses = _parse_judge_json(complete(system=JUDGE_SYSTEM_PROMPT, user=prompt))
    known = [h for h in hypotheses if h.observation_id in shown]
    if hypotheses and not known:
        raise ValueError("the judge named only observations that it was not shown")
    return known


def _render_trace(
    observations: Sequence[Observation], candidates: Sequence[Observation]
) -> str:
    """Compact JSON view of the top-k candidate trajectories (§8.1 Stage 3).

    One trajectory per candidate: its ancestor chain from the root down to
    the candidate, each step with truncated ``status_message`` / ``input`` /
    ``output`` / tool-call arguments, and a note on each offloaded body that
    the pipeline could not read back whole (§16 Q-60). The result is kept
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


# Why a provider ended an answer before the model was done with it. Endpoints
# that only imitate a provider may give no reason, or another one.
_UNFINISHED = frozenset(
    {"length", "content_filter", "max_tokens", "model_context_window_exceeded", "refusal"}
)


def _assert_finished(answer: Any, field_name: str) -> None:
    """Raise ``ValueError`` for an answer that was cut off or refused.

    It says nothing about the trace, so it must not replace the hypotheses of
    an earlier run (§16 Q-31), however well its text happens to parse.
    """
    reason = getattr(answer, field_name, None)
    if isinstance(reason, str) and reason in _UNFINISHED:
        raise ValueError(f"the judge did not finish its answer: {reason}")


def _extract_anthropic_text(response: Any) -> str:
    """Concatenate text blocks from an Anthropic ``Messages.create`` response.

    Empty after a refusal, which is not the same as blaming nothing.
    """
    pieces: list[str] = []
    for block in getattr(response, "content", []) or []:
        text = getattr(block, "text", None)
        if text:
            pieces.append(text)
    return "".join(pieces)


def _first_json_object(text: str) -> dict[str, object]:
    """Return the first JSON object embedded in ``text``.

    Tolerates code fences, a ``json`` marker, a prose preamble and trailing
    prose by scanning for each ``{`` and attempting a decode there. An object
    carrying a ``hypotheses`` key is preferred over an earlier object.
    Raises ``ValueError`` when the reply contains no JSON object at all.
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

    Returns ``[]`` for an empty ``hypotheses`` list, the genuine "judge blamed
    nothing" case. Entries with a missing id, or a confidence that is a bool or
    not a finite number, are dropped — never invent an edge. Raises
    ``ValueError`` without a ``hypotheses`` list or when every entry was
    dropped; the pipeline then reports ``skipped_judge=True`` (§16 Q-64).
    """
    payload = _first_json_object(raw)
    raw_hypotheses = payload.get("hypotheses")
    if not isinstance(raw_hypotheses, list):
        raise ValueError("judge reply contained no list of hypotheses")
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
    if raw_hypotheses and not out:
        raise ValueError("judge reply contained no usable hypothesis")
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
    "count_requests",
    "load_judge_sdk",
    "select_judge",
    "select_usable_judge",
    "stage3_judge",
    "why_no_judge",
]
