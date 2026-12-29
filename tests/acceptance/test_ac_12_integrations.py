"""AC §12 — framework integration acceptance tests.

SPEC §12.4, narrowed to Q-12's Tier 1 scope (LangGraph, OpenAI Agents
SDK, Claude Agent SDK, smolagents) plus auto-OpenInference coverage
for raw LLM SDKs. Tier 2 frameworks (crewai, litellm, mcp-as-
instrumentation, pydantic ai, adk, strands, dspy, llamaindex,
haystack, autogen) are deferred to the Week 8 shared harness per
Q-12 and are intentionally not parametrized here.

Per §12.4 the five baseline tests are:

- test_framework_quickstart_produces_canonical_trace
- test_hfao_init_idempotent
- test_hfao_session_propagates_to_session_id
- test_hfao_prompt_decorates_generation_span
- test_replay_supported_flag_correct_per_framework

These exercise the SDK end-to-end without requiring the real framework
packages to be installed; each fixture simulates the framework's span
emission shape so the HFAO extras (baggage propagation, handoff/
guardrail mapping, hook callbacks, code-action spans) are validated
against a deterministic input.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import hfao
import pytest
from hfao.compute.causal import (
    DeterministicJudge,
    replay_supported_for_observations,
    stage3_judge,
)
from hfao.compute.causal.replay_support import framework_of, is_replay_supported
from hfao.config import HFAOConfig
from hfao.ingest.buffer import MemoryBuffer
from hfao.ingest.server import create_app
from hfao.instrumentations import (
    claude_agent_extra,
    langgraph_extra,
    openai_agents_extra,
    transformers_agents_extra,
)
from hfao.schema.events import Observation
from hfao.schema.scores import Score
from hfao.storage.duckdb_backend import DuckDBBackend
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from starlette.testclient import TestClient

# Tier 1 frameworks under v1.0.0 AC per Q-12.
TIER1_FRAMEWORKS = ("langgraph", "openai_agents", "claude_agent_sdk", "smolagents")
# Auto-OpenInference LLM SDKs covered by hfao.init() per §12.2.
AUTO_LLM_SDKS = (
    "openai",
    "anthropic",
    "mistral",
    "groq",
    "bedrock",
    "vertex",
    "google_genai",
)


# ---------- fixtures -------------------------------------------------------
#
# OpenTelemetry enforces one global TracerProvider per process. We install
# it once at module scope and only reset the HFAO singleton + exporter
# between tests so every test still starts with a clean slate.


_PROVIDER = TracerProvider()
_EXPORTER = InMemorySpanExporter()
_PROVIDER.add_span_processor(SimpleSpanProcessor(_EXPORTER))


@pytest.fixture
def exporter() -> Iterator[InMemorySpanExporter]:
    hfao.reset_for_testing()
    _EXPORTER.clear()
    hfao.init(
        project="ac12",
        tracer_provider=_PROVIDER,
        auto_instrument=False,
        patch_mcp=False,
    )
    yield _EXPORTER
    hfao.reset_for_testing()
    _EXPORTER.clear()


def _finished(exporter: InMemorySpanExporter) -> list[ReadableSpan]:
    return list(exporter.get_finished_spans())


def _attrs(span: ReadableSpan) -> dict[str, Any]:
    return dict(span.attributes or {})


# ---------- core SDK tests -------------------------------------------------


def test_hfao_init_idempotent(exporter: InMemorySpanExporter) -> None:
    first = hfao.current_context()
    second = hfao.init(project="other", auto_instrument=False)
    assert first is second, "hfao.init() must return the installed HFAOContext on re-entry"


def test_hfao_session_propagates_to_session_id(exporter: InMemorySpanExporter) -> None:
    with hfao.session(session_id="sess-7", user_id="alice"):
        tracer = hfao.current_context().tracer_provider.get_tracer("test")
        with tracer.start_as_current_span("child.llm"):
            pass

    finished = _finished(exporter)
    # Both the `hfao.session` root and the `child.llm` descendant must
    # carry session.id / user.id so the normalizer lifts session_id on
    # every observation, not just the root.
    names = {s.name for s in finished}
    assert {"hfao.session", "child.llm"}.issubset(names)
    for span in finished:
        attrs = _attrs(span)
        assert attrs.get("session.id") == "sess-7"
        assert attrs.get("user.id") == "alice"
        assert attrs.get("gen_ai.conversation.id") == "sess-7"


def test_hfao_prompt_decorates_generation_span(exporter: InMemorySpanExporter) -> None:
    tracer = hfao.current_context().tracer_provider.get_tracer("test")
    with tracer.start_as_current_span("llm.generate"):
        hfao.prompt("summarise", version=3, label="production")

    span = _finished(exporter)[0]
    attrs = _attrs(span)
    assert attrs["hfao.prompt.name"] == "summarise"
    assert attrs["hfao.prompt.version"] == 3
    assert attrs["hfao.prompt.label"] == "production"


def test_observe_decorator_sync_and_async(exporter: InMemorySpanExporter) -> None:
    @hfao.observe(type="TOOL")
    def lookup(x: int) -> int:
        return x + 1

    @hfao.observe(name="async_tool", type="TOOL")
    async def async_lookup(x: int) -> int:
        return x * 2

    assert lookup(3) == 4
    assert asyncio.run(async_lookup(3)) == 6

    finished = _finished(exporter)
    names = {s.name for s in finished}
    assert any(name.endswith("lookup") for name in names)
    assert "async_tool" in names
    for span in finished:
        attrs = _attrs(span)
        assert attrs["openinference.span.kind"] == "TOOL"
        assert "input.value" in attrs
        assert "output.value" in attrs


def test_score_emits_genai_evaluation_event(exporter: InMemorySpanExporter) -> None:
    tracer = hfao.current_context().tracer_provider.get_tracer("test")
    with tracer.start_as_current_span("llm.generate"):
        hfao.score("quality", value=0.82, source="LLM_JUDGE", judge_model="haiku-4-5")

    span = _finished(exporter)[0]
    [event] = span.events
    assert event.name == "gen_ai.evaluation.result"
    attrs = dict(event.attributes or {})
    assert attrs["gen_ai.evaluation.name"] == "quality"
    assert attrs["gen_ai.evaluation.score.value"] == pytest.approx(0.82)
    assert attrs["hfao.score.source"] == "LLM_JUDGE"
    assert attrs["hfao.score.judge_model"] == "haiku-4-5"


# ---------- per-framework tests --------------------------------------------


@pytest.mark.parametrize("framework", TIER1_FRAMEWORKS)
def test_framework_quickstart_produces_canonical_trace(
    exporter: InMemorySpanExporter, framework: str
) -> None:
    """Each Tier 1 framework's extra produces canonical HFAO attributes."""
    provider = hfao.current_context().tracer_provider
    if framework == "langgraph":
        langgraph_extra.install(provider)
        with langgraph_extra.using_thread("thread-123"):
            tracer = provider.get_tracer("test")
            with tracer.start_as_current_span("langchain.chain"):
                pass
        attrs = _attrs(_finished(exporter)[0])
        assert attrs["session.id"] == "thread-123"
        assert attrs["gen_ai.conversation.id"] == "thread-123"

    elif framework == "openai_agents":
        processor = openai_agents_extra.HFAOTracingProcessor()
        handoff = _FakeHandoffSpan()
        processor.on_span_start(handoff)
        processor.on_span_end(handoff)
        attrs = _attrs(_finished(exporter)[0])
        assert attrs["openinference.span.kind"] == "AGENT"
        # The target is emitted under the key the §5.3 OpenInference
        # mapper reads (``handoff.target_agent_id`` was read by nothing).
        assert attrs["openinference.handoff.target"] == "billing-agent"

    elif framework == "claude_agent_sdk":
        hooks = claude_agent_extra.build_hooks()
        assert set(hooks) >= {"PreToolUse", "PostToolUse", "SessionStart"}
        # The pre-tool-use hook records an event on the active span.
        tracer = provider.get_tracer("test")
        with tracer.start_as_current_span("claude.turn"):
            pre_cb = _unwrap_hook(hooks["PreToolUse"][0])
            asyncio.run(
                pre_cb(
                    {"tool_name": "Bash", "tool_input": {"command": "ls"}},
                    "tool_123",
                    None,
                )
            )
        [event] = _finished(exporter)[0].events
        assert event.name == "claude_agent.pre_tool_use"
        event_attrs = dict(event.attributes or {})
        assert event_attrs["tool.name"] == "Bash"
        assert event_attrs["tool.call_id"] == "tool_123"
        with tracer.start_as_current_span("claude.turn"):
            post_cb = _unwrap_hook(hooks["PostToolUse"][0])
            asyncio.run(
                post_cb({"tool_name": "Bash", "tool_response": "ok"}, "tool_123", None)
            )
            start_cb = _unwrap_hook(hooks["SessionStart"][0])
            asyncio.run(start_cb({"source": "resume"}, None, None))
        turn = _finished(exporter)[1]
        assert [e.name for e in turn.events] == ["claude_agent.post_tool_use"]
        assert _attrs(turn)["claude_agent.session.source"] == "resume"

    elif framework == "smolagents":
        with transformers_agents_extra.using_code_action("1 + 1", agent_name="code-agent"):
            pass
        attrs = _attrs(_finished(exporter)[0])
        assert attrs["openinference.span.kind"] == "TOOL"
        assert attrs["tool.name"] == "python_interpreter"
        assert attrs["input.value"] == "1 + 1"
        assert attrs["hfao.replay_supported"] is False


def test_replay_supported_flag_correct_per_framework(
    exporter: InMemorySpanExporter,
) -> None:
    """§8.1 Stage 2 / §12.2: LangGraph, OpenAI Agents SDK and Claude Agent SDK
    support replay in v1; smolagents, CrewAI and AutoGen do not.

    The flag is carried on spans produced by the extras. smolagents is the
    one Tier 1 framework explicitly marked replay-unsupported; on ingested
    data its ``smolagents.`` span-name prefix resolves the framework (see
    test_smolagents_ingested_observation_is_replay_unsupported).
    """
    for framework in ("langgraph", "openai_agents", "claude_agent_sdk"):
        assert is_replay_supported(framework), framework
    for framework in ("smolagents", "crewai", "autogen"):
        assert not is_replay_supported(framework), framework

    with transformers_agents_extra.using_code_action("print('hi')"):
        pass
    attrs = _attrs(_finished(exporter)[0])
    assert attrs["hfao.replay_supported"] is False

    # mark_replay_unsupported must also work when called on a user span.
    tracer = hfao.current_context().tracer_provider.get_tracer("test")
    with tracer.start_as_current_span("user.span"):
        transformers_agents_extra.mark_replay_unsupported()
    user_attrs = _attrs(_finished(exporter)[-1])
    assert user_attrs["hfao.replay_supported"] is False


# ---------- SDK output through the real ingest path ----------------------
#
# The tests above stop at raw OTel attributes. These push the same spans
# through OTLP/HTTP protobuf -> POST /v1/traces -> normalizer -> buffer and
# assert the canonical §4 Observation / Score, so an SDK/normalizer key
# mismatch cannot hide behind a green attribute check.


def _ingest(
    spans: list[ReadableSpan], tmp_path: Path
) -> tuple[list[Observation], list[Score]]:
    body = encode_spans(spans).SerializeToString()
    backend = DuckDBBackend(":memory:")
    backend.init_schema()
    buf = MemoryBuffer()
    cfg = HFAOConfig(project="ac12", bodies_path=str(tmp_path / "bodies"))
    app = create_app(backend=backend, buffer=buf, config=cfg)
    with TestClient(app) as client:
        r = client.post(
            "/v1/traces",
            content=body,
            headers={"content-type": "application/x-protobuf"},
        )
    assert r.status_code == 200
    obs: list[Observation] = []
    scores: list[Score] = []
    while True:
        o, sc = buf.drain(timeout=0.05)
        if not o and not sc:
            return obs, scores
        obs.extend(o)
        scores.extend(sc)


def test_sdk_score_ingests_as_canonical_score(
    exporter: InMemorySpanExporter, tmp_path: Path
) -> None:
    tracer = hfao.current_context().tracer_provider.get_tracer("test")
    with tracer.start_as_current_span("llm.generate"):
        hfao.score("quality", value=0.82, source="HEURISTIC", judge_model="haiku-4-5")
    obs, scores = _ingest(_finished(exporter), tmp_path)
    [score] = [s for s in scores if s.name == "quality"]
    assert score.value == pytest.approx(0.82)
    assert score.source == "HEURISTIC"
    assert score.judge_model == "haiku-4-5"
    assert score.trace_id == obs[0].trace_id
    assert score.observation_id == obs[0].observation_id


def test_sdk_prompt_ingests_into_observation_prompt_fields(
    exporter: InMemorySpanExporter, tmp_path: Path
) -> None:
    tracer = hfao.current_context().tracer_provider.get_tracer("test")
    with tracer.start_as_current_span("llm.generate"):
        hfao.prompt("summarise", version=3, label="production")
    [obs], _ = _ingest(_finished(exporter), tmp_path)
    assert obs.prompt_name == "summarise"
    assert obs.prompt_version == 3
    assert obs.prompt_label == "production"


def test_sdk_session_ingests_into_session_and_user(
    exporter: InMemorySpanExporter, tmp_path: Path
) -> None:
    with hfao.session(session_id="sess-7", user_id="alice"):
        tracer = hfao.current_context().tracer_provider.get_tracer("test")
        with tracer.start_as_current_span("child.llm"):
            pass
    obs, _ = _ingest(_finished(exporter), tmp_path)
    assert len(obs) == 2
    assert {(o.session_id, o.user_id) for o in obs} == {("sess-7", "alice")}


def test_openai_agents_handoff_ingests_with_target(
    exporter: InMemorySpanExporter, tmp_path: Path
) -> None:
    """§12.2 OpenAI Agents HandoffSpan -> handoff_target_agent_id, which the
    Stage 1 static HANDOFF matcher reads (§8.1)."""
    processor = openai_agents_extra.HFAOTracingProcessor()
    handoff = _FakeHandoffSpan()
    processor.on_span_start(handoff)
    processor.on_span_end(handoff)
    [obs], _ = _ingest(_finished(exporter), tmp_path)
    assert obs.type == "AGENT"
    assert obs.handoff_target_agent_id == "billing-agent"


def test_smolagents_ingested_observation_is_replay_unsupported(
    exporter: InMemorySpanExporter, tmp_path: Path
) -> None:
    """§12.2: smolagents is replay-unsupported on *ingested* data too."""
    with transformers_agents_extra.using_code_action("1 + 1", agent_name="code-agent"):
        pass
    [obs], _ = _ingest(_finished(exporter), tmp_path)
    assert obs.type == "TOOL"
    assert framework_of(obs) == "smolagents"
    assert replay_supported_for_observations([obs]) is False
    edges = stage3_judge([obs], [], judge=DeterministicJudge())
    assert edges and all(e.replay_supported is False for e in edges)


@pytest.mark.parametrize("sdk", AUTO_LLM_SDKS)
def test_auto_openinference_llm_sdks_registered(sdk: str) -> None:
    """Auto-instrument table covers every LLM SDK named in §12.2.

    We don't install the OpenInference packages in test; we just assert
    the module-lookup table (`_AUTO_INSTRUMENT_MODULES`) carries the
    expected ``(module_path, class_name)`` entry so ``hfao.init()`` will
    pick the SDK up the moment its instrumentor is installed.
    """
    from hfao.sdk.init import _AUTO_INSTRUMENT_MODULES

    expected_module = {
        "openai": "openinference.instrumentation.openai",
        "anthropic": "openinference.instrumentation.anthropic",
        "mistral": "openinference.instrumentation.mistralai",
        "groq": "openinference.instrumentation.groq",
        "bedrock": "openinference.instrumentation.bedrock",
        "vertex": "openinference.instrumentation.vertexai",
        "google_genai": "openinference.instrumentation.google_genai",
    }[sdk]
    assert any(entry[0] == expected_module for entry in _AUTO_INSTRUMENT_MODULES), (
        f"{sdk!r} missing from hfao.sdk.init._AUTO_INSTRUMENT_MODULES"
    )


# ---------- helpers --------------------------------------------------------


@dataclass
class _HandoffSpanData:
    name: str = "handoff"
    target_agent: str = "billing-agent"


@dataclass
class _FakeHandoffSpan:
    """Mimics the GA ``agents.tracing.HandoffSpan`` shape."""

    span_id: str = "1"
    span_data: _HandoffSpanData = None  # type: ignore[assignment]
    error: object = None

    def __post_init__(self) -> None:
        if self.span_data is None:
            self.span_data = _HandoffSpanData()


# Override the class name so our _SPAN_KIND_BY_CLASS lookup hits "HandoffSpan".
_FakeHandoffSpan.__name__ = "HandoffSpan"


def _unwrap_hook(entry: Any) -> Any:  # noqa: ANN401 — SDK duck type
    """Extract the callable from either a bare callback or a HookMatcher."""
    hooks = getattr(entry, "hooks", None)
    if hooks is None:
        return entry
    return hooks[0]
