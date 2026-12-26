"""OTLP → canonical HFAO Observation normalizer.

SPEC §5. Accepts OpenInference spans, OTel GenAI spans, and plain OTel spans
and returns HFAO ``Observation`` structs with attributes mapped per §5.2
(OTel GenAI) and §5.3 (OpenInference). ``normalize_scores`` extracts any
``gen_ai.evaluation.result`` span events into ``Score`` rows (§5.1).

Priority order when attributes disagree: OpenInference > OTel GenAI > HFAO
default (per §0 reader contract).
"""

from __future__ import annotations

import itertools
import json
import math
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Literal, cast

from hfao.ingest.prices import PriceTable, cost_of
from hfao.schema.events import (
    CostBreakdown,
    Observation,
    ObservationType,
    TokenUsage,
    ToolCall,
)
from hfao.schema.otlp import Span, SpanEvent
from hfao.schema.scores import Score

# ---- §7.4 event_version: per-process monotonic counter seeded at start ----
#
# Seeded with microseconds since the epoch (~1.8e15, fits BIGINT/UInt64) so
# versions also keep increasing across process restarts.
#
# Versions are multiples of EVENT_VERSION_STEP. The gap leaves room to rewrite a
# stored row (§16 Q-23) with a version above its own yet below that of any newer
# copy of the span, which may already be waiting in the ingest buffer.
EVENT_VERSION_STEP = 16
_EVENT_VERSION = itertools.count(
    time.time_ns() // 1_000 // EVENT_VERSION_STEP * EVENT_VERSION_STEP,
    EVENT_VERSION_STEP,
)
_EVENT_VERSION_LOCK = threading.Lock()


def _next_event_version() -> int:
    with _EVENT_VERSION_LOCK:
        return next(_EVENT_VERSION)


def rewrite_version(stored: int) -> int:
    """The version for a rewrite of the row stored at version ``stored``.

    Never reaches the next multiple of the step: once a row was rewritten that
    often, further rewrites replace it in place.
    """
    bumped = stored + 1
    return bumped if bumped % EVENT_VERSION_STEP else stored

_ScoreSource = Literal["ANNOTATION", "LLM_JUDGE", "HEURISTIC", "EXTERNAL"]
_SCORE_SOURCES: frozenset[str] = frozenset(
    ("ANNOTATION", "LLM_JUDGE", "HEURISTIC", "EXTERNAL")
)

# ---- OTel GenAI operation.name → HFAO observation type ----

_OTEL_OP_TO_TYPE: dict[str, ObservationType] = {
    "create_agent": "AGENT",
    "invoke_agent": "AGENT",
    "chat": "GENERATION",
    "text_completion": "GENERATION",
    "generate_content": "GENERATION",
    "embeddings": "EMBEDDING",
    "execute_tool": "TOOL",
}

# ---- OpenInference span.kind → HFAO observation type ----

_OI_KIND_TO_TYPE: dict[str, ObservationType] = {
    "LLM": "GENERATION",
    "CHAIN": "SPAN",
    "RETRIEVER": "RETRIEVAL",
    "EMBEDDING": "EMBEDDING",
    "AGENT": "AGENT",
    "TOOL": "TOOL",
    "RERANKER": "RETRIEVAL",
    "EVALUATOR": "EVAL",
    "GUARDRAIL": "GUARDRAIL",
}

# ---- OTel GenAI attribute → model_parameters key ----

_OTEL_MODEL_PARAM_KEYS = {
    "gen_ai.system": "system",
    # Renamed upstream; when both are present the newer name wins (last write).
    "gen_ai.provider.name": "system",
    "gen_ai.request.temperature": "temperature",
    "gen_ai.request.top_p": "top_p",
    "gen_ai.request.top_k": "top_k",
    "gen_ai.request.max_tokens": "max_tokens",
    "gen_ai.request.stop_sequences": "stop_sequences",
    "gen_ai.request.presence_penalty": "presence_penalty",
    "gen_ai.request.frequency_penalty": "frequency_penalty",
}


def normalize(
    span: Span,
    *,
    default_project_id: str = "default",
    prices: PriceTable | None = None,
) -> list[Observation]:
    """Produce 1+ canonical Observations from a flattened OTLP span.

    - 1:1 in the common case.
    - 1:N reserved for spans carrying multiple events that should split out
      (currently unused; all events stay attached to the parent observation).

    ``prices`` turns token counts into a cost when the span carries none (Q-43).
    """
    common = _build_common(span, default_project_id=default_project_id)

    if _has_prefix(span.attributes, "openinference."):
        return [_from_openinference(span, common, prices or {})]
    if _has_prefix(span.attributes, "gen_ai."):
        return [_from_otel_genai(span, common, prices or {})]
    return [_from_generic(span, common)]


def normalize_scores(span: Span, *, default_project_id: str = "default") -> list[Score]:
    """Pull ``gen_ai.evaluation.result`` events off the span into Scores.

    SPEC §5.1: logs with ``gen_ai.evaluation.result`` names are merged into
    the parent span's scores. Span events are treated the same way.
    """
    project_id, trace_id, observation_id = _ids(span, default_project_id=default_project_id)
    out: list[Score] = []
    for ev in span.events:
        if ev.name != "gen_ai.evaluation.result":
            continue
        ev_attrs = ev.attributes
        score_name = str(ev_attrs.get("gen_ai.evaluation.name", "evaluation"))
        # hfao.score() emits ``gen_ai.evaluation.score.value`` / ``.label``;
        # plain OTel emitters may use the bare ``gen_ai.evaluation.score``.
        raw_value = ev_attrs.get("gen_ai.evaluation.score.value")
        if raw_value is None:
            raw_value = ev_attrs.get("gen_ai.evaluation.score")
        value: float | None
        try:
            value = float(raw_value) if raw_value is not None else None
        except (TypeError, ValueError):
            value = None
        label = ev_attrs.get("gen_ai.evaluation.score.label")
        string_value = (
            _to_str_or_none(label)
            if label is not None
            else (None if value is not None else _to_str_or_none(raw_value))
        )
        source_raw = ev_attrs.get("hfao.score.source")
        source: _ScoreSource = (
            cast("_ScoreSource", source_raw)
            if isinstance(source_raw, str) and source_raw in _SCORE_SOURCES
            else "LLM_JUDGE"
        )
        judge_model = (
            ev_attrs.get("hfao.score.judge_model")
            or ev_attrs.get("gen_ai.response.model")
            or ev_attrs.get("gen_ai.request.model")
        )
        named = ev_attrs.get("hfao.trace_id")
        explanation = ev_attrs.get("gen_ai.evaluation.explanation")
        out.append(
            Score(
                project_id=project_id,
                # A score naming its own span's trace follows the span when
                # that was moved into the caller's trace (Q-40).
                trace_id=trace_id if named in (None, "", span.trace_id) else str(named),
                observation_id=str(
                    ev_attrs.get("hfao.observation_id") or observation_id
                ),
                name=score_name,
                value=value,
                string_value=string_value,
                source=source,
                comment=_to_str_or_none(explanation),
                judge_model=_to_str_or_none(judge_model),
                calibration_bias=0.0,
                timestamp=ev.timestamp,
                annotator_id=None,
                eval_run_id=None,
            )
        )
    return out


# ---- helpers ----


def _has_prefix(attrs: dict[str, Any], prefix: str) -> bool:
    return any(k.startswith(prefix) for k in attrs)


# Largest value every backend can store: DuckDB ``INTEGER`` and ClickHouse
# ``UInt32`` (§4.2, §4.3) both hold 0..2^31-1. One value outside the range
# fails the whole write batch, so it must not leave the normalizer.
_INT_MAX = 2**31 - 1


def _storable_int(v: int) -> int | None:
    return v if 0 <= v <= _INT_MAX else None


def _clean_text(s: str) -> str:
    """Replace lone surrogates (``json.loads`` can produce them; UTF-8 can't
    encode them, so the buffer would reject the whole request)."""
    return s if s.isascii() else s.encode("utf-8", "replace").decode("utf-8")


def _to_int(v: Any) -> int:
    """Coerce an OTLP token-count attribute to a non-negative int.

    Malformed values ('lots', NaN, a list, ...) become 0 instead of
    failing the whole export batch. Accepted inputs keep their previous
    value (floats truncate: 12.5 → 12). Values no backend can store become 0.
    """
    out: int
    if isinstance(v, bool | int):
        out = int(v)
    elif isinstance(v, float):
        out = int(v) if math.isfinite(v) else 0
    elif isinstance(v, str):
        txt = v.strip()
        try:
            out = int(txt)
        except ValueError:
            try:
                f = float(txt)
            except ValueError:
                return 0
            out = int(f) if math.isfinite(f) else 0
    else:
        return 0
    return _storable_int(out) or 0


def _to_str_or_none(v: Any) -> str | None:
    if v is None:
        return None
    return _clean_text(v) if isinstance(v, str) else json.dumps(v)


def _ids(span: Span, *, default_project_id: str) -> tuple[str, str, str]:
    project_id = (
        span.resource_attributes.get("hfao.project_id")
        or span.attributes.get("hfao.project_id")
        or default_project_id
    )
    remote = _mcp_remote_parent(span)
    trace_id = remote[0] if remote else span.trace_id
    observation_id = span.span_id or str(uuid.uuid4())
    return str(project_id), str(trace_id), str(observation_id)


# W3C Trace Context: later versions may append fields after the flags.
_TRACEPARENT_RE = re.compile(
    r"(?!ff)([0-9a-f]{2})-(?!0{32})([0-9a-f]{32})-(?!0{16})([0-9a-f]{16})-[0-9a-f]{2}(-.*)?"
)


def _mcp_remote_parent(span: Span) -> tuple[str, str] | None:
    """``(trace_id, parent_id)`` from MCP ``_meta``, for a span with no parent
    of its own (§5.4, Q-40). A malformed traceparent is ignored."""
    raw = span.attributes.get("mcp._meta.traceparent")
    if span.parent_span_id or not isinstance(raw, str):
        return None
    m = _TRACEPARENT_RE.fullmatch(raw)
    if m is None or (m[1] == "00" and m[4]):
        return None
    if m[3] == span.span_id:  # a client span recording what it injected
        return None
    return m[2], m[3]


def _build_common(span: Span, *, default_project_id: str) -> dict[str, Any]:
    project_id, trace_id, observation_id = _ids(span, default_project_id=default_project_id)
    env = (
        span.resource_attributes.get("deployment.environment")
        or span.attributes.get("deployment.environment")
        or span.resource_attributes.get("hfao.environment")
        or span.attributes.get("hfao.environment")
        or "production"
    )
    release = (
        span.resource_attributes.get("service.version")
        or span.attributes.get("service.version")
        or span.resource_attributes.get("hfao.release")
        or span.attributes.get("hfao.release")
    )
    remote = _mcp_remote_parent(span)
    start = span.start_time
    end = span.end_time
    # Unknown rather than wrong when the clock values make no storable duration
    # (end before start, or an unset start of 1970); both timestamps are kept.
    duration = (
        _storable_int(int((end - start).total_seconds() * 1000)) if end is not None else None
    )
    status: str = span.status
    status_message = span.status_message
    session_id = _resolve_session_id(span.attributes, span.resource_attributes)
    user_id = (
        span.attributes.get("user.id")
        or span.attributes.get("enduser.id")
        or span.resource_attributes.get("user.id")
    )
    tags_raw: Any = (
        span.attributes.get("tag.tags") or span.attributes.get("hfao.tags") or []
    )
    tags: list[str]
    if isinstance(tags_raw, str):
        tags = [tags_raw]
    elif isinstance(tags_raw, list | tuple):
        tags = [str(t) for t in cast("list[Any]", tags_raw)]
    else:
        tags = []
    metadata = _extract_metadata(span.attributes)
    _add_replay_metadata(metadata, span)
    prompt_name, prompt_version, prompt_label = _prompt_fields(span)
    return {
        "project_id": project_id,
        "trace_id": trace_id,
        "observation_id": observation_id,
        "parent_observation_id": remote[1] if remote else span.parent_span_id,
        "session_id": _to_str_or_none(session_id),
        "user_id": _to_str_or_none(user_id),
        "environment": str(env),
        "release": _to_str_or_none(release),
        "start_time": start,
        "end_time": end,
        "duration_ms": duration,
        "status": status if status in ("ok", "error", "unset") else "unset",
        "status_message": status_message,
        "tags": tags,
        "metadata": metadata,
        "prompt_name": prompt_name,
        "prompt_version": prompt_version,
        "prompt_label": prompt_label,
    }


def _prompt_fields(span: Span) -> tuple[str | None, int | None, str | None]:
    """Lift ``hfao.prompt.{name,version,label}`` (set by ``hfao.prompt()``)
    into the §4.1 ``prompt_name`` / ``prompt_version`` / ``prompt_label``."""

    def _get(key: str) -> Any:  # noqa: ANN401 — OTLP attribute boundary
        v = span.attributes.get(key)
        return v if v is not None else span.resource_attributes.get(key)

    raw_version = _get("hfao.prompt.version")
    version: int | None
    try:
        version = _storable_int(int(raw_version)) if raw_version is not None else None
    except (TypeError, ValueError, OverflowError):
        version = None
    return (
        _to_str_or_none(_get("hfao.prompt.name")),
        version,
        _to_str_or_none(_get("hfao.prompt.label")),
    )


def _resolve_session_id(
    attrs: dict[str, Any], resource_attrs: dict[str, Any]
) -> str | None:
    # §5.5: A2A contextId maps to session_id; also OpenInference session.id
    # and OTel gen_ai.conversation.id.
    for key in (
        "session.id",
        "gen_ai.conversation.id",
        "a2a.context_id",
        "hfao.session_id",
        "mcp._meta.hfao.session_id",  # §5.4: a peer's claim, so only a fallback
    ):
        v = attrs.get(key) or resource_attrs.get(key)
        if v:
            return str(v)
    return None


def _extract_metadata(attrs: dict[str, Any]) -> dict[str, str]:
    """Collect OpenInference ``metadata`` and a few explicit A2A / MCP keys.

    The project an MCP peer names is only recorded here: it never decides
    where the span is stored (Q-40).
    """
    md: dict[str, str] = {}
    # OpenInference `metadata` attribute can be JSON string or dict.
    raw = attrs.get("metadata")
    if isinstance(raw, str):
        try:
            parsed: Any = json.loads(raw)
            if isinstance(parsed, dict):
                for k, v in cast("dict[Any, Any]", parsed).items():
                    md[_clean_text(str(k))] = _to_str_or_none(v) or ""
        except (ValueError, RecursionError):  # also over-long integers
            md = {"metadata": raw}
    elif isinstance(raw, dict):
        for k, v in cast("dict[Any, Any]", raw).items():
            md[_clean_text(str(k))] = _to_str_or_none(v) or ""
    for k in ("a2a.task_id", "a2a.agent_card_url", "mcp._meta.hfao.project_id"):
        if k in attrs:
            md[k] = _to_str_or_none(attrs[k]) or ""
    return md


# What the Stage 2 replay drivers resume from (§8.1, Q-42). The framework
# extras emit each as a span attribute of the same name.
_RESUME_KEYS = (
    "langgraph.thread_id",
    "openai_agents.run_state",
    "claude_agent_sdk.session_id",
)
# Every key ``replay_support.framework_of`` reads.
_FRAMEWORK_KEYS = ("framework", "openinference.framework", "hfao.framework")
_OPENINFERENCE_SCOPE = "openinference.instrumentation."


def _add_replay_metadata(md: dict[str, str], span: Span) -> None:
    """Fill in the resume keys and ``framework`` (Q-42); explicit values win."""
    for key in _RESUME_KEYS:
        value = _to_str_or_none(span.attributes.get(key))
        if value:
            md.setdefault(key, value)
    if any(md.get(key) for key in _FRAMEWORK_KEYS):
        return
    scope = span.scope_name or ""
    if scope.startswith(_OPENINFERENCE_SCOPE):
        framework = _clean_text(scope[len(_OPENINFERENCE_SCOPE) :].partition(".")[0])
        # LangGraph has no scope of its own; its thread id tells it apart from
        # plain LangChain, which has nothing to resume.
        if framework == "langchain" and md.get("langgraph.thread_id"):
            framework = "langgraph"
    elif scope == "hfao.instrumentations.openai_agents":  # HFAOTracingProcessor
        framework = "openai_agents"
    else:
        return
    if framework:
        md["framework"] = framework


def _empty_usage() -> TokenUsage:
    return TokenUsage()


def _empty_cost() -> CostBreakdown:
    return CostBreakdown()


# ---- OTel GenAI mapping (§5.2) ----
#
# The GenAI conventions were renamed more than once and frameworks still emit
# older generations. Newest name first; the first one present wins. Without the
# older names those spans ingest "successfully" with zero tokens and no content.

_INPUT_TOKEN_KEYS = (
    "gen_ai.usage.input_tokens",
    "gen_ai.usage.prompt_tokens",
    "llm.usage.prompt_tokens",
)
_OUTPUT_TOKEN_KEYS = (
    "gen_ai.usage.output_tokens",
    "gen_ai.usage.completion_tokens",
    "llm.usage.completion_tokens",
)
_TOTAL_TOKEN_KEYS = ("gen_ai.usage.total_tokens", "llm.usage.total_tokens")
# OpenLLMetry names the operation here instead of in gen_ai.operation.name.
_OPERATION_KEYS = ("gen_ai.operation.name", "llm.request.type")
_OPERATION_ALIASES = {"completion": "text_completion", "embedding": "embeddings"}


def _first(attrs: dict[str, Any], keys: tuple[str, ...]) -> Any:  # noqa: ANN401
    return next((attrs[k] for k in keys if attrs.get(k) is not None), None)


def _indexed_messages(attrs: dict[str, Any], prefix: str) -> str | None:
    """Rebuild messages from OpenLLMetry's ``<prefix>.<i>.role/.content`` keys."""
    messages: list[dict[str, Any]] = []
    for i in _oi_indices(attrs, prefix):
        key = f"{prefix}.{i}"
        message: dict[str, Any] = {
            name: _to_str_or_none(attrs[f"{key}.{name}"])
            for name in ("role", "content")
            if attrs.get(f"{key}.{name}") is not None
        }
        calls = [
            {
                "id": _to_str_or_none(attrs.get(f"{key}.tool_calls.{n}.id")) or "",
                "function": {
                    "name": _to_str_or_none(attrs.get(f"{key}.tool_calls.{n}.name")) or "",
                    "arguments": _to_str_or_none(attrs.get(f"{key}.tool_calls.{n}.arguments"))
                    or "",
                },
            }
            for n in _oi_indices(attrs, f"{key}.tool_calls")
            if attrs.get(f"{key}.tool_calls.{n}.name")
        ]
        if calls:
            message["tool_calls"] = calls
        if message:
            messages.append(message)
    return json.dumps(messages) if messages else None


def _legacy_content(span: Span, kind: str) -> str | None:
    """Prompt/completion text from the pre-``*.messages`` generations.

    ``kind`` is ``"prompt"`` or ``"completion"``: a flat ``gen_ai.<kind>``
    attribute, indexed attributes, or a ``gen_ai.content.<kind>`` span event.
    """
    key = f"gen_ai.{kind}"
    if span.attributes.get(key) is not None:
        return _to_str_or_none(span.attributes[key])
    indexed = _indexed_messages(span.attributes, key)
    if indexed is not None:
        return indexed
    for ev in span.events:
        if ev.name == f"gen_ai.content.{kind}" and ev.attributes.get(key) is not None:
            return _to_str_or_none(ev.attributes[key])
    return None


def _from_otel_genai(
    span: Span, common: dict[str, Any], prices: PriceTable
) -> Observation:
    attrs = span.attributes
    op_name = _to_str_or_none(_first(attrs, _OPERATION_KEYS)) or span.name
    op_name = _OPERATION_ALIASES.get(op_name, op_name)
    obs_type: ObservationType = _OTEL_OP_TO_TYPE.get(op_name, "SPAN")
    model = _to_str_or_none(
        attrs.get("gen_ai.response.model") or attrs.get("gen_ai.request.model")
    )

    model_params: dict[str, str] = {}
    for otel_key, canonical_key in _OTEL_MODEL_PARAM_KEYS.items():
        if otel_key in attrs:
            model_params[canonical_key] = _to_str_or_none(attrs[otel_key]) or ""

    usage = TokenUsage(
        prompt_tokens=_to_int(_first(attrs, _INPUT_TOKEN_KEYS)),
        completion_tokens=_to_int(_first(attrs, _OUTPUT_TOKEN_KEYS)),
        cache_read_tokens=_to_int(attrs.get("gen_ai.usage.cache_read.input_tokens")),
        cache_creation_tokens=_to_int(attrs.get("gen_ai.usage.cache_creation.input_tokens")),
        total_tokens=_to_int(_first(attrs, _TOTAL_TOKEN_KEYS)),
    )
    if usage.total_tokens == 0 and (usage.prompt_tokens or usage.completion_tokens):
        usage = TokenUsage(
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            cache_read_tokens=usage.cache_read_tokens,
            cache_creation_tokens=usage.cache_creation_tokens,
            total_tokens=_to_int(usage.prompt_tokens + usage.completion_tokens),
        )

    input_json = _to_str_or_none(attrs.get("gen_ai.input.messages")) or _legacy_content(
        span, "prompt"
    )
    output_json = _to_str_or_none(attrs.get("gen_ai.output.messages")) or _legacy_content(
        span, "completion"
    )

    tool_calls = _collect_otel_tool_calls(attrs)
    tool_call_names = [tc.name for tc in tool_calls]

    agent_id = _to_str_or_none(attrs.get("gen_ai.agent.id"))
    agent_role = _to_str_or_none(attrs.get("gen_ai.agent.name"))

    return Observation(
        name=op_name,
        type=obs_type,
        input=input_json,
        output=output_json,
        model=model,
        model_parameters=model_params,
        usage=usage,
        cost=cost_of(attrs, obs_type=obs_type, model=model, usage=usage, prices=prices),
        tool_calls=tool_calls,
        tool_call_names=tool_call_names,
        agent_id=agent_id,
        agent_role=agent_role,
        handoff_target_agent_id=_to_str_or_none(
            attrs.get("gen_ai.handoff.target_agent.id")
        ),
        event_version=_next_event_version(),
        ingested_at=datetime.now(timezone.utc),
        **common,
    )


def _collect_otel_tool_calls(attrs: dict[str, Any]) -> list[ToolCall]:
    if "gen_ai.tool.name" in attrs:
        return [
            ToolCall(
                id=str(attrs.get("gen_ai.tool.call.id") or ""),
                name=str(attrs["gen_ai.tool.name"]),
                arguments=_to_str_or_none(attrs.get("gen_ai.tool.call.arguments"))
                or "",
                result=_to_str_or_none(attrs.get("gen_ai.tool.call.result")),
                error=_to_str_or_none(attrs.get("gen_ai.tool.call.error")),
            )
        ]
    return []


# ---- OpenInference mapping (§5.3) ----


def _from_openinference(
    span: Span, common: dict[str, Any], prices: PriceTable
) -> Observation:
    attrs = span.attributes
    kind_raw = _to_str_or_none(attrs.get("openinference.span.kind")) or ""
    obs_type: ObservationType = _OI_KIND_TO_TYPE.get(kind_raw.upper(), "SPAN")
    if kind_raw.upper() == "RERANKER":
        # §5.3 "with metadata flag" (Q-45): the type alone says RETRIEVAL.
        common["metadata"]["openinference.span.kind"] = "RERANKER"

    model = _to_str_or_none(attrs.get("llm.model_name"))
    model_params: dict[str, str] = {}
    invocation = attrs.get("llm.invocation_parameters")
    if isinstance(invocation, str):
        try:
            parsed_inv: Any = json.loads(invocation)
            if isinstance(parsed_inv, dict):
                model_params = {
                    _clean_text(str(k)): _to_str_or_none(v) or ""
                    for k, v in cast("dict[Any, Any]", parsed_inv).items()
                }
        except (ValueError, RecursionError):
            model_params = {"raw": invocation}
    elif isinstance(invocation, dict):
        model_params = {
            _clean_text(str(k)): _to_str_or_none(v) or ""
            for k, v in cast("dict[Any, Any]", invocation).items()
        }

    usage = TokenUsage(
        prompt_tokens=_to_int(attrs.get("llm.token_count.prompt")),
        completion_tokens=_to_int(attrs.get("llm.token_count.completion")),
        cache_read_tokens=_to_int(
            attrs.get("llm.token_count.prompt_details.cache_read")
            or attrs.get("llm.token_count.prompt_cache.read")
        ),
        cache_creation_tokens=_to_int(
            attrs.get("llm.token_count.prompt_details.cache_write")
            or attrs.get("llm.token_count.prompt_cache.write")
        ),
        total_tokens=_to_int(attrs.get("llm.token_count.total")),
    )
    if usage.total_tokens == 0 and (usage.prompt_tokens or usage.completion_tokens):
        usage = TokenUsage(
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            cache_read_tokens=usage.cache_read_tokens,
            cache_creation_tokens=usage.cache_creation_tokens,
            total_tokens=_to_int(usage.prompt_tokens + usage.completion_tokens),
        )

    input_val = _to_str_or_none(attrs.get("input.value"))
    output_val = _to_str_or_none(attrs.get("output.value"))
    if input_val is None:
        input_val = _reconstruct_oi_messages(attrs, prefix="llm.input_messages")
    if output_val is None:
        output_val = _reconstruct_oi_messages(attrs, prefix="llm.output_messages")

    tool_calls = _collect_openinference_tool_calls(attrs)
    tool_call_names = [tc.name for tc in tool_calls]

    agent_id = _to_str_or_none(attrs.get("agent.id") or attrs.get("gen_ai.agent.id"))
    agent_role = _to_str_or_none(
        attrs.get("agent.name") or attrs.get("gen_ai.agent.name")
    )

    return Observation(
        name=span.name,
        type=obs_type,
        input=input_val,
        output=output_val,
        model=model,
        model_parameters=model_params,
        usage=usage,
        cost=cost_of(attrs, obs_type=obs_type, model=model, usage=usage, prices=prices),
        tool_calls=tool_calls,
        tool_call_names=tool_call_names,
        agent_id=agent_id,
        agent_role=agent_role,
        handoff_target_agent_id=_to_str_or_none(attrs.get("openinference.handoff.target")),
        event_version=_next_event_version(),
        ingested_at=datetime.now(timezone.utc),
        **common,
    )


def _reconstruct_oi_messages(attrs: dict[str, Any], *, prefix: str) -> str | None:
    messages: list[dict[str, Any]] = []
    # Collect indexed message attrs like llm.input_messages.0.message.role
    for i in _oi_indices(attrs, prefix):
        msg_prefix = f"{prefix}.{i}.message"
        role = attrs.get(f"{msg_prefix}.role")
        content = _to_str_or_none(attrs.get(f"{msg_prefix}.content"))
        if content is None:
            content = _oi_text_parts(attrs, msg_prefix)
        message: dict[str, Any] = {
            "role": _to_str_or_none(role) or "",
            "content": content,
        }
        tool_calls = _oi_message_tool_calls(attrs, msg_prefix)
        if tool_calls:
            message["tool_calls"] = tool_calls
        messages.append(message)
    return json.dumps(messages) if messages else None


_INDEX_RE = re.compile(r"0|[1-9][0-9]{0,8}")


def _oi_indices(attrs: dict[str, Any], prefix: str) -> list[int]:
    """Sorted ``i`` of the flattened ``{prefix}.{i}.…`` attributes."""
    found: set[int] = set()
    for k in attrs:
        if k.startswith(prefix + "."):
            idx = k[len(prefix) + 1 :].partition(".")[0]
            if _INDEX_RE.fullmatch(idx):
                found.add(int(idx))
    return sorted(found)


def _oi_text_parts(attrs: dict[str, Any], msg_prefix: str) -> str:
    """Text of a multi-part message (OpenInference ``message.contents``)."""
    base = f"{msg_prefix}.contents"
    parts = (
        _to_str_or_none(attrs.get(f"{base}.{i}.message_content.text"))
        for i in _oi_indices(attrs, base)
    )
    return "\n".join(p for p in parts if p)


def _oi_message_tool_calls(
    attrs: dict[str, Any], msg_prefix: str
) -> list[dict[str, Any]]:
    """``message.tool_calls`` (§5.3), nested as OpenInference flattens them."""
    out: list[dict[str, Any]] = []
    base = f"{msg_prefix}.tool_calls"
    for i in _oi_indices(attrs, base):
        p = f"{base}.{i}.tool_call"
        name = _to_str_or_none(attrs.get(f"{p}.function.name"))
        if not name:
            continue
        out.append(
            {
                "id": _to_str_or_none(attrs.get(f"{p}.id")) or "",
                "function": {
                    "name": name,
                    "arguments": _to_str_or_none(attrs.get(f"{p}.function.arguments")) or "",
                },
            }
        )
    return out


def _collect_openinference_tool_calls(attrs: dict[str, Any]) -> list[ToolCall]:
    out: list[ToolCall] = []
    if "tool.name" in attrs:
        out.append(
            ToolCall(
                id=str(attrs.get("tool.call.id") or ""),
                name=str(attrs["tool.name"]),
                arguments=_to_str_or_none(attrs.get("tool.parameters")) or "",
                result=_to_str_or_none(attrs.get("tool.result")),
                error=_to_str_or_none(attrs.get("tool.error")),
            )
        )
    # Also collect indexed llm.output_messages.*.tool_calls.*
    indices: set[tuple[int, int]] = set()
    for k in attrs:
        if k.startswith("llm.output_messages."):
            parts = k.split(".")
            if (
                len(parts) >= 6
                and parts[3:5] == ["message", "tool_calls"]
                and _INDEX_RE.fullmatch(parts[2])
                and _INDEX_RE.fullmatch(parts[5])
            ):
                indices.add((int(parts[2]), int(parts[5])))
    for msg_i, tc_i in sorted(indices):
        p = f"llm.output_messages.{msg_i}.message.tool_calls.{tc_i}.tool_call"
        name = attrs.get(f"{p}.function.name")
        if not name:
            continue
        out.append(
            ToolCall(
                id=str(attrs.get(f"{p}.id") or ""),
                name=str(name),
                arguments=_to_str_or_none(attrs.get(f"{p}.function.arguments")) or "",
            )
        )
    return out


# ---- Generic / unknown span (§5.7) ----


def _from_generic(span: Span, common: dict[str, Any]) -> Observation:
    return Observation(
        name=span.name,
        type="SPAN",
        usage=_empty_usage(),
        cost=_empty_cost(),
        event_version=_next_event_version(),
        ingested_at=datetime.now(timezone.utc),
        **common,
    )


__all__ = ["normalize", "normalize_scores", "rewrite_version", "Span", "SpanEvent"]
