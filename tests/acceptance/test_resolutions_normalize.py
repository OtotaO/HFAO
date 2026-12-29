"""Accepted §16 resolutions of the normalizer, redaction and SDK extras.

Q-40 (MCP ``_meta``), Q-42 (replay metadata), Q-43 (cost), Q-45 (reranker
flag), Q-46 (redaction profiles) and Q-48 (OpenAI Agents agent id).
"""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import subprocess
import sys
import uuid
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

import hfao
import pytest
from hfao.cli import app as cli_app
from hfao.compute.causal.counterfactual import clear_drivers, stage2_counterfactual
from hfao.compute.causal.replay_support import framework_of
from hfao.compute.causal.static import stage1_static
from hfao.config import HFAOConfig
from hfao.ingest.buffer import MemoryBuffer
from hfao.ingest.normalize import normalize, normalize_scores
from hfao.ingest.prices import load_prices
from hfao.ingest.server import create_app, serve
from hfao.instrumentations import claude_agent_extra, langgraph_extra, openai_agents_extra
from hfao.schema.events import Observation
from hfao.schema.otlp import Span, SpanEvent
from hfao.sdk.init import reset_for_testing
from hfao.storage import StorageBackend
from hfao.storage.clickhouse_backend import ClickHouseBackend
from hfao.storage.duckdb_backend import DuckDBBackend
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode, Tracer
from starlette.testclient import TestClient
from typer.testing import CliRunner

_NOW = datetime(2026, 4, 20, tzinfo=timezone.utc)


def _span(attributes: dict[str, Any], **over: Any) -> Span:
    fields: dict[str, Any] = {
        "trace_id": "a" * 32,
        "span_id": "b" * 16,
        "name": "op",
        "start_time": _NOW,
        "end_time": _NOW,
        "attributes": attributes,
    }
    return Span(**{**fields, **over})


# ---- Q-45: reranker flag ---------------------------------------------------


def test_reranker_is_told_apart_from_retriever() -> None:
    [rerank] = normalize(_span({"openinference.span.kind": "RERANKER", "metadata": '{"k":"v"}'}))
    [retrieve] = normalize(_span({"openinference.span.kind": "RETRIEVER"}))
    assert rerank.type == retrieve.type == "RETRIEVAL"
    assert rerank.metadata == {"k": "v", "openinference.span.kind": "RERANKER"}
    assert retrieve.metadata == {}


# ---- SDK spans through the real ingest path --------------------------------


@pytest.fixture()
def exporter() -> Iterator[InMemorySpanExporter]:
    exp = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exp))
    reset_for_testing()
    hfao.init(tracer_provider=provider, auto_instrument=False)
    yield exp
    reset_for_testing()


def _tracer(scope: str) -> Tracer:
    ctx = hfao.current_context()
    assert ctx is not None
    return ctx.tracer_provider.get_tracer(scope)


def _ingest(
    exporter: InMemorySpanExporter, tmp_path: Path, **config: Any
) -> list[Observation]:
    """Finished spans -> OTLP protobuf -> POST /v1/traces -> buffer."""
    buf = MemoryBuffer()
    app = create_app(
        backend=DuckDBBackend(":memory:"),
        buffer=buf,
        config=HFAOConfig(bodies_path=str(tmp_path / "bodies"), **config),
    )
    with TestClient(app) as client:
        r = client.post(
            "/v1/traces",
            content=encode_spans(exporter.get_finished_spans()).SerializeToString(),
            headers={"content-type": "application/x-protobuf"},
        )
    assert r.status_code == 200
    obs, _ = buf.drain(timeout=0.05)
    return sorted(obs, key=lambda o: o.start_time)


class AgentSpanData:
    def __init__(self, name: str) -> None:
        self.name = name


class HandoffSpanData:
    def __init__(self, from_agent: str, to_agent: str | None = None) -> None:
        self.from_agent = from_agent
        self.to_agent = to_agent


class _AgentsSpan:
    """Shape of ``agents.tracing.Span`` as the processor reads it."""

    def __init__(self, span_id: str, data: object, error: object = None) -> None:
        self.span_id = span_id
        self.parent_id = None
        self.span_data = data
        self.error = error


# ---- Q-48: agent id --------------------------------------------------------


def test_openai_agents_handoff_yields_edge_to_the_target_agent(
    exporter: InMemorySpanExporter, tmp_path: Path
) -> None:
    proc = openai_agents_extra.HFAOTracingProcessor()
    with _tracer("app").start_as_current_span("workflow"):
        triage = _AgentsSpan("s1", AgentSpanData("Triage"))
        handoff = _AgentsSpan("s2", HandoffSpanData("Triage"))
        proc.on_span_start(triage)
        proc.on_span_start(handoff)
        handoff.span_data.to_agent = "Billing"  # the SDK fills it in later
        proc.on_span_end(handoff)
        proc.on_span_end(triage)
        billing = _AgentsSpan("s3", AgentSpanData("Billing"))
        proc.on_span_start(billing)
        proc.on_span_end(billing)

    _, first, hand, second = _ingest(exporter, tmp_path)
    assert (first.agent_id, first.agent_role) == ("Triage", "Triage")
    assert (hand.agent_id, hand.handoff_target_agent_id) == ("Triage", "Billing")
    assert second.agent_id == "Billing"
    edges = [e for e in stage1_static([first, hand, second]) if e.edge_type == "HANDOFF"]
    assert [(e.source_observation_id, e.target_observation_id) for e in edges] == [
        (hand.observation_id, second.observation_id)
    ]


# ---- Q-46: redaction profiles ----------------------------------------------


def _ingest_pii(tmp_path: Path, profile: str) -> Observation:
    """One PII-laden span posted to a server started with ``profile``."""
    exp = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exp))
    with provider.get_tracer("app").start_as_current_span("llm") as span:
        span.set_attributes(
            {
                "openinference.span.kind": "LLM",
                "input.value": "bob@example.com from 10.1.2.3",
                "user.id": "bob@example.com",
                "tag.tags": ["prod", "owner:bob@example.com", "10.1.2.3"],
            }
        )
    [obs] = _ingest(exp, tmp_path, redaction_profile=profile)
    return obs


def test_redaction_profile_off_stores_everything_as_sent(tmp_path: Path) -> None:
    obs = _ingest_pii(tmp_path, "off")
    assert obs.input == "bob@example.com from 10.1.2.3"
    assert obs.user_id == "bob@example.com"
    assert obs.tags == ["prod", "owner:bob@example.com", "10.1.2.3"]


def test_redaction_profile_standard_redacts_tags_but_keeps_user_id(tmp_path: Path) -> None:
    obs = _ingest_pii(tmp_path, "standard")
    assert obs.input == "[REDACTED:email] from 10.1.2.3"
    assert obs.user_id == "bob@example.com"
    assert obs.tags == ["prod", "owner:[REDACTED:email]", "10.1.2.3"]


def test_redaction_profile_strict_adds_ip_and_hashes_user_id(tmp_path: Path) -> None:
    obs = _ingest_pii(tmp_path, "strict")
    assert obs.input == "[REDACTED:email] from [REDACTED:ip]"
    assert obs.tags == ["prod", "owner:[REDACTED:email]", "[REDACTED:ip]"]
    assert obs.user_id is not None and obs.user_id.startswith("sha256:")
    assert "bob" not in obs.user_id
    # Grouping by user still works: the same id always gives the same digest.
    assert _ingest_pii(tmp_path, "strict").user_id == obs.user_id


def test_unknown_redaction_profile_fails_at_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HFAO_REDACTION_PROFILE", "paranoid")
    with pytest.raises(ValueError, match="HFAO_REDACTION_PROFILE"):
        HFAOConfig.from_env()


def test_cli_ingest_applies_the_redaction_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "hfao.duckdb"
    monkeypatch.setenv("HFAO_DUCKDB_PATH", str(db))
    monkeypatch.setenv("HFAO_BODIES_PATH", str(tmp_path / "bodies"))
    monkeypatch.setenv("HFAO_REDACTION_PROFILE", "strict")
    assert CliRunner().invoke(cli_app, ["ingest", "send"]).exit_code == 0
    backend = DuckDBBackend(str(db))
    rows = backend.execute_readonly_sql("default", "SELECT user_id FROM events")
    backend.close()
    assert [str(r["user_id"])[:7] for r in rows] == ["sha256:"]


# ---- Q-43: cost ------------------------------------------------------------

_PRICES = {
    "cached": {
        "input_per_mtok": 3.0,
        "output_per_mtok": 15.0,
        "cache_read_per_mtok": 0.3,
        "cache_write_per_mtok": 3.75,
    },
    "plain": {"input_per_mtok": 3.0, "output_per_mtok": 15.0},
}


@pytest.fixture()
def prices_path(tmp_path: Path) -> str:
    path = tmp_path / "prices.json"
    path.write_text(json.dumps(_PRICES))
    return str(path)


def _oi_llm(model: str, **tokens: int) -> dict[str, Any]:
    names = {
        "prompt": "llm.token_count.prompt",
        "completion": "llm.token_count.completion",
        "read": "llm.token_count.prompt_details.cache_read",
        "write": "llm.token_count.prompt_details.cache_write",
    }
    return {
        "openinference.span.kind": "LLM",
        "llm.model_name": model,
        **{names[k]: v for k, v in tokens.items()},
    }


def _genai(model: str, operation: str = "chat", **tokens: int) -> dict[str, Any]:
    names = {
        "prompt": "gen_ai.usage.input_tokens",
        "completion": "gen_ai.usage.output_tokens",
        "read": "gen_ai.usage.cache_read.input_tokens",
        "write": "gen_ai.usage.cache_creation.input_tokens",
    }
    return {
        "gen_ai.operation.name": operation,
        "gen_ai.request.model": model,
        **{names[k]: v for k, v in tokens.items()},
    }


def _post_one(
    attributes: dict[str, Any], tmp_path: Path, prices_path: str | None
) -> Observation:
    exp = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exp))
    provider.get_tracer("app").start_span("llm", attributes=attributes).end()
    [obs] = _ingest(exp, tmp_path, prices_path=prices_path)
    return obs


@pytest.mark.parametrize("convention", [_oi_llm, _genai])
def test_cost_is_computed_without_charging_cached_tokens_twice(
    convention: Callable[..., dict[str, Any]], tmp_path: Path, prices_path: str
) -> None:
    """Both conventions count cached tokens inside the prompt count."""
    tokens = {"prompt": 1_000_000, "completion": 100_000, "read": 600_000, "write": 200_000}
    cost = _post_one(convention("cached", **tokens), tmp_path, prices_path).cost
    assert cost.input_cost_usd == pytest.approx(0.2 * 3.0 + 0.6 * 0.3 + 0.2 * 3.75)
    assert cost.output_cost_usd == pytest.approx(1.5)
    assert cost.total_cost_usd == pytest.approx(cost.input_cost_usd + 1.5)
    # No cache rate in the price file: those tokens cost the input rate, once.
    plain = _post_one(convention("plain", **tokens), tmp_path, prices_path).cost
    assert plain.input_cost_usd == pytest.approx(3.0)


def test_cached_tokens_reported_outside_the_prompt_count_are_still_charged(
    tmp_path: Path, prices_path: str
) -> None:
    attrs = _oi_llm("cached", prompt=1_000, completion=0, read=1_000_000)
    cost = _post_one(attrs, tmp_path, prices_path).cost
    assert cost.input_cost_usd == pytest.approx(0.003 + 0.3)


def test_cost_attributes_win_over_the_price_file(tmp_path: Path, prices_path: str) -> None:
    attrs = _oi_llm("plain", prompt=1_000_000, completion=1_000_000)
    sent = {"llm.cost.prompt": 0.25, "llm.cost.completion": 0.5}
    cost = _post_one({**attrs, **sent, "llm.cost.total": 0.8}, tmp_path, prices_path).cost
    assert (cost.input_cost_usd, cost.output_cost_usd, cost.total_cost_usd) == (0.25, 0.5, 0.8)
    assert _post_one({**attrs, **sent}, tmp_path, None).cost.total_cost_usd == 0.75


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf"), "lots", True])
def test_unusable_cost_attributes_are_ignored(
    bad: object, tmp_path: Path, prices_path: str
) -> None:
    attrs = {**_oi_llm("plain", prompt=1_000_000, completion=0), "llm.cost.total": bad}
    assert _post_one(attrs, tmp_path, prices_path).cost.total_cost_usd == pytest.approx(3.0)
    assert _post_one(attrs, tmp_path, None).cost.total_cost_usd == 0.0


def test_only_model_calls_with_a_price_are_charged(tmp_path: Path, prices_path: str) -> None:
    unknown = _genai("no-such-model", prompt=1_000_000, completion=1)
    assert _post_one(unknown, tmp_path, prices_path).cost.total_cost_usd == 0.0
    # An agent span repeats the token totals of the calls below it.
    agent = _genai("plain", "invoke_agent", prompt=1_000_000, completion=1)
    assert _post_one(agent, tmp_path, prices_path).cost.total_cost_usd == 0.0


@pytest.mark.parametrize(
    "content",
    [
        None,
        "not json",
        "[]",
        '{"m": {"input_per_mtok": 1}}',
        '{"m": {"input_per_mtok": -1, "output_per_mtok": 1}}',
        '{"m": {"input_per_mtok": NaN, "output_per_mtok": 1}}',
        '{"m": {"input_per_mtok": 1e999, "output_per_mtok": 1}}',
        '{"m": {"input_per_mtok": 1, "output_per_mtok": 1, "cache_raed_per_mtok": 1}}',
    ],
)
def test_bad_price_file_stops_the_server_at_startup(content: str | None, tmp_path: Path) -> None:
    path = tmp_path / "prices.json"
    if content is not None:
        path.write_text(content)
    with pytest.raises(ValueError, match="HFAO_PRICES_PATH.*prices.json"):
        serve(HFAOConfig(prices_path=str(path)))


@pytest.fixture(params=["duckdb", "clickhouse"])
def backend(request: pytest.FixtureRequest) -> Iterator[StorageBackend]:
    if request.param == "duckdb":
        store: StorageBackend = DuckDBBackend(":memory:")
    else:
        dsn = os.environ.get("HFAO_TEST_CLICKHOUSE_DSN")
        if not dsn:
            pytest.skip("HFAO_TEST_CLICKHOUSE_DSN not set")
        store = ClickHouseBackend(dsn)
    store.init_schema()
    yield store
    store.close()


def test_unpriced_calls_are_counted(backend: StorageBackend, prices_path: str) -> None:
    prices = load_prices(prices_path)
    project = f"unpriced-{uuid.uuid4().hex}"
    day = timedelta(days=1)

    def _obs(i: int, attributes: dict[str, Any], **over: Any) -> Observation:
        span = _span(attributes, span_id=f"{i:016x}", **over)
        [obs] = normalize(span, default_project_id=project, prices=prices)
        return obs

    old = _NOW - 30 * day
    unpriced = _obs(1, _genai("unknown", prompt=10, completion=1))
    backend.write_events(
        [
            unpriced,
            _obs(2, _genai("unknown", "embeddings", prompt=10)),
            _obs(3, _genai("plain", prompt=10, completion=1)),
            _obs(4, _genai("unknown")),  # failed before any token was used
            _obs(5, _genai("unknown", "invoke_agent", prompt=10)),
            _obs(6, _genai("unknown", prompt=10), start_time=old, end_time=old),
        ]
    )
    backend.write_events([unpriced])  # an exporter retry is not a second call
    window = {"date_from": _NOW - 7 * day, "date_to": _NOW}
    assert backend.unpriced_calls(project, **window) == 2
    assert backend.unpriced_calls("someone-else", **window) == 0


def test_costs_tab_says_how_many_calls_are_unpriced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "hfao.duckdb"
    monkeypatch.setenv("HFAO_BACKEND", "duckdb")
    monkeypatch.setenv("HFAO_DUCKDB_PATH", str(db))
    now = datetime.now(timezone.utc)
    store = DuckDBBackend(str(db))
    store.init_schema()
    for i, project in enumerate(["p", "p", "priced"]):
        cost = {"llm.cost.total": 0.1} if project == "priced" else {}
        attrs = {**_oi_llm("m", prompt=10), **cost}
        span = _span(attrs, span_id=f"{i:016x}", start_time=now, end_time=now)
        store.write_events(normalize(span, default_project_id=project))
    store.refresh_cost_rollup()
    store.close()

    # The cockpit reads its settings at import; leave no such import behind.
    sys.modules.pop("apps.cockpit.cockpit", None)
    cockpit = importlib.import_module("apps.cockpit.cockpit")
    sys.modules.pop("apps.cockpit.cockpit")
    [fn, *_] = [f.fn for f in cockpit.demo.fns.values() if f.api_name == "cockpit.read.costs"]
    assert "2 model calls are unpriced" in fn("p", "model", "7d")[1]
    assert "unpriced" not in fn("priced", "model", "7d")[1]


# ---- Q-42: replay metadata -------------------------------------------------


@pytest.fixture()
def no_drivers() -> Iterator[None]:
    clear_drivers()
    yield
    clear_drivers()


def _assert_stage2_replays(trace: list[Observation]) -> None:
    """Stage 1 marks the failing child replayable and Stage 2 replays it."""
    failing = trace[-1]
    [hint] = [
        e for e in stage1_static(trace) if e.target_observation_id == failing.observation_id
    ]
    assert hint.replay_supported is True
    result = stage2_counterfactual(trace, [hint])
    assert result.candidates_evaluated == 1 and result.driver_errors == []
    assert [e.target_observation_id for e in result.edges] == [failing.observation_id]


def _langchain_run(thread_id: str | None) -> None:
    tracer = _tracer("openinference.instrumentation.langchain")
    kind = {"openinference.span.kind": "CHAIN"}
    thread = langgraph_extra.using_thread(thread_id) if thread_id else nullcontext()
    with (
        thread,
        tracer.start_as_current_span("LangGraph", attributes=kind),
        tracer.start_as_current_span("node", attributes=kind) as node,
    ):
        node.set_status(StatusCode.ERROR)


def test_langgraph_thread_is_replayable_after_ingest(
    exporter: InMemorySpanExporter, tmp_path: Path, no_drivers: None
) -> None:
    langgraph_extra.install()
    _langchain_run("thread-42")
    trace = _ingest(exporter, tmp_path)
    for obs in trace:
        assert obs.metadata["framework"] == "langgraph"
        assert obs.metadata["langgraph.thread_id"] == obs.session_id == "thread-42"

    seen: list[Any] = []

    class _Graph:
        def invoke(self, state: Any, *, config: Any) -> dict[str, Any]:
            seen.append(config["configurable"]["thread_id"])
            return {"ok": True}

    langgraph_extra.install_replay_driver(graph_factory=_Graph)
    _assert_stage2_replays(trace)
    assert seen == ["thread-42"]


def test_plain_langchain_is_not_langgraph(
    exporter: InMemorySpanExporter, tmp_path: Path
) -> None:
    langgraph_extra.install()
    _langchain_run(None)
    trace = _ingest(exporter, tmp_path)
    assert {o.metadata["framework"] for o in trace} == {"langchain"}
    assert not any(e.replay_supported for e in stage1_static(trace))


def test_redacted_thread_id_is_not_offered_for_replay(
    exporter: InMemorySpanExporter, tmp_path: Path
) -> None:
    """Resuming "[REDACTED:phone]" would start a new thread and look like a fix."""
    langgraph_extra.install()
    _langchain_run("+15551234567")
    for obs in _ingest(exporter, tmp_path):
        assert "langgraph.thread_id" not in obs.metadata
        assert langgraph_extra.LangGraphReplayDriver().can_replay(obs) is False


def _agents_run(proc: openai_agents_extra.HFAOTracingProcessor) -> None:
    agent = _AgentsSpan("s1", AgentSpanData("Triage"))
    handoff = _AgentsSpan("s2", HandoffSpanData("Triage", "Triage"), error="boom")
    for span in (agent, handoff):
        proc.on_span_start(span)
    for span in (handoff, agent):
        proc.on_span_end(span)


def test_openai_agents_run_state_is_opt_in(
    exporter: InMemorySpanExporter, tmp_path: Path, no_drivers: None
) -> None:
    proc = openai_agents_extra.HFAOTracingProcessor()
    _agents_run(proc)
    with openai_agents_extra.using_run_state('{"turn": 3}'):
        _agents_run(proc)
    _agents_run(proc)
    obs = _ingest(exporter, tmp_path)
    assert {o.metadata["framework"] for o in obs} == {"openai_agents"}
    states = [o.metadata.get("openai_agents.run_state") for o in obs]
    assert states == [None, None, '{"turn": 3}', '{"turn": 3}', None, None]

    resumed: list[str] = []

    def _resume(state: str, _perturb: dict[str, Any]) -> dict[str, str]:
        resumed.append(state)
        return {"final_output": "done"}

    openai_agents_extra.install_replay_driver(resume=_resume)
    _assert_stage2_replays(obs[2:4])
    assert resumed == ['{"turn": 3}']


@pytest.mark.parametrize("event", ["PreToolUse", "PostToolUse", "SessionStart"])
def test_claude_agent_hooks_make_the_span_replayable(
    event: str, exporter: InMemorySpanExporter, tmp_path: Path, no_drivers: None
) -> None:
    [matcher] = claude_agent_extra.build_hooks()[event]
    hook = matcher.hooks[0] if hasattr(matcher, "hooks") else matcher
    tracer = _tracer("openinference.instrumentation.claude_agent_sdk")
    with (
        tracer.start_as_current_span("query"),
        tracer.start_as_current_span("tool") as span,
    ):
        asyncio.run(hook({"session_id": "claude-7", "tool_name": "Bash"}, "t1", None))
        span.set_status(StatusCode.ERROR)
    trace = _ingest(exporter, tmp_path)
    assert trace[-1].metadata == {
        "framework": "claude_agent_sdk",
        "claude_agent_sdk.session_id": "claude-7",
    }
    resumed: list[str] = []

    def _resume(session_id: str) -> dict[str, str]:
        resumed.append(session_id)
        return {"status": "ok"}

    claude_agent_extra.install_replay_driver(resume_from=_resume)
    _assert_stage2_replays(trace)
    assert resumed == ["claude-7"]


@pytest.mark.parametrize("key", ["framework", "openinference.framework", "hfao.framework"])
def test_explicit_replay_metadata_wins(key: str) -> None:
    explicit = {key: "crewai", "langgraph.thread_id": "mine"}
    [obs] = normalize(
        _span(
            {"metadata": json.dumps(explicit), "langgraph.thread_id": "t"},
            scope_name="openinference.instrumentation.langchain",
        )
    )
    assert obs.metadata == explicit
    assert framework_of(obs) == "crewai"


@pytest.mark.parametrize("scope", [None, "", "my.app", "hfao.sdk", "openinference."])
def test_other_scopes_name_no_framework(scope: str | None) -> None:
    [obs] = normalize(_span({"openinference.span.kind": "CHAIN"}, scope_name=scope))
    assert "framework" not in obs.metadata


def test_framework_extras_import_without_their_sdks() -> None:
    code = (
        "import sys\n"
        "sys.modules['agents'] = sys.modules['claude_agent_sdk'] = None\n"
        "from hfao.instrumentations import claude_agent_extra, openai_agents_extra\n"
        "assert openai_agents_extra.install() is False\n"
        "assert claude_agent_extra.build_hooks()\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# ---- Q-40: MCP _meta -------------------------------------------------------

_REMOTE = f"00-{'1' * 32}-{'2' * 16}-01"


def test_mcp_meta_never_overrides_the_spans_own_context() -> None:
    attrs = {
        "mcp._meta.traceparent": _REMOTE,
        "mcp._meta.hfao.session_id": "theirs",
        "mcp._meta.hfao.project_id": "theirs",
    }
    for own in ("session.id", "hfao.session_id", "a2a.context_id"):
        [obs] = normalize(
            _span({**attrs, own: "ours"}, parent_span_id="c" * 16), default_project_id="ours"
        )
        assert (obs.trace_id, obs.parent_observation_id) == ("a" * 32, "c" * 16)
        assert (obs.session_id, obs.project_id) == ("ours", "ours")
        assert obs.metadata == {"mcp._meta.hfao.project_id": "theirs"}


@pytest.mark.parametrize(
    "traceparent",
    [
        "00-deadbeef-cafebabe-01",
        f"00-{'0' * 32}-{'2' * 16}-01",
        f"00-{'1' * 32}-{'0' * 16}-01",
        f"ff-{'1' * 32}-{'2' * 16}-01",
        f"00-{'A' * 32}-{'2' * 16}-01",
        f"{_REMOTE}-extra",
        f"{_REMOTE}\n",
        f"00-{'1' * 32}-{'b' * 16}-01",  # the span itself
        "",
        7,
    ],
)
def test_malformed_mcp_traceparent_is_ignored(traceparent: object) -> None:
    [obs] = normalize(_span({"mcp._meta.traceparent": traceparent}))
    assert (obs.trace_id, obs.parent_observation_id) == ("a" * 32, None)


def test_scores_follow_a_span_into_the_mcp_callers_trace() -> None:
    def _score(**attributes: str) -> SpanEvent:
        attrs = {"gen_ai.evaluation.name": "q", "gen_ai.evaluation.score": 1.0, **attributes}
        return SpanEvent(name="gen_ai.evaluation.result", timestamp=_NOW, attributes=attrs)

    span = _span(
        {"mcp._meta.traceparent": _REMOTE},
        events=[
            _score(),
            _score(**{"hfao.trace_id": "a" * 32}),
            _score(**{"hfao.trace_id": "9" * 32}),
        ],
    )
    traces = [s.trace_id for s in normalize_scores(span)]
    assert traces == ["1" * 32, "1" * 32, "9" * 32]


def _lowlevel_server() -> Any:
    from mcp import types
    from mcp.server.lowlevel import Server

    server: Any = Server("tools")

    @server.list_tools()
    async def _list() -> list[types.Tool]:
        return [types.Tool(name="work", inputSchema={"type": "object"})]

    @server.call_tool()
    async def _call(name: str, _arguments: dict[str, Any]) -> list[types.TextContent]:
        return [types.TextContent(type="text", text=_work())]

    return server


def _fastmcp_server() -> Any:
    from fastmcp import FastMCP

    server = FastMCP("tools")
    server.tool(_work, name="work")
    return server._mcp_server  # pyright: ignore[reportPrivateUsage]  # what it serves


def _work() -> str:
    with _tracer("server").start_as_current_span("server-side"):
        return "ok"


def _call_tool(server: Any, *metas: dict[str, Any] | None) -> None:
    """Call the tool once per ``_meta``, over a connection opened beforehand,
    so the caller's context can reach the server only through ``_meta``."""
    from mcp.shared.memory import create_connected_server_and_client_session

    async def _main() -> None:
        async with create_connected_server_and_client_session(server) as client:
            for meta in metas:
                with (
                    hfao.session(session_id="caller-session", user_id="alice"),
                    _tracer("client").start_as_current_span("client-side"),
                ):
                    result = await client.call_tool("work", {}, meta=meta)
                    assert result.content[0].text == "ok"  # type: ignore[union-attr]  # text tool

    asyncio.run(_main())


@pytest.mark.parametrize("make_server", [_lowlevel_server, _fastmcp_server])
def test_mcp_tool_spans_join_the_callers_trace(
    make_server: Callable[[], Any], exporter: InMemorySpanExporter, tmp_path: Path
) -> None:
    ctx = hfao.current_context()
    assert ctx is not None and ctx.mcp_patched is True
    _call_tool(make_server(), None)
    obs = {o.name: o for o in _ingest(exporter, tmp_path)}
    caller, served = obs["client-side"], obs["server-side"]
    assert served.trace_id == caller.trace_id
    if make_server is _lowlevel_server:  # FastMCP may add a span of its own
        assert served.parent_observation_id == caller.observation_id
    assert served.session_id == "caller-session"
    assert served.user_id is None  # the user id never leaves the process
    assert served.metadata["mcp._meta.hfao.project_id"] == "default"


def test_mcp_meta_given_by_the_caller_wins_and_garbage_is_harmless(
    exporter: InMemorySpanExporter,
) -> None:
    _call_tool(
        _lowlevel_server(),
        {"traceparent": _REMOTE, "hfao.session_id": "explicit"},
        {"traceparent": "garbage", "hfao.session_id": 7},
    )
    explicit, garbage = [
        s for s in exporter.get_finished_spans() if s.name == "server-side"
    ]
    assert explicit.parent is not None and explicit.parent.span_id == int("2" * 16, 16)
    assert (explicit.attributes or {})["mcp._meta.hfao.session_id"] == "explicit"
    assert garbage.parent is None
    assert "mcp._meta.hfao.session_id" not in (garbage.attributes or {})


def test_mcp_patch_defers_to_openinference_and_is_undone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mcp.client.session import ClientSession
    from mcp.server.lowlevel import Server

    originals = (ClientSession.call_tool, Server.call_tool)
    reset_for_testing()
    assert hfao.init(tracer_provider=TracerProvider(), auto_instrument=False).mcp_patched
    assert ClientSession.call_tool is not originals[0]
    reset_for_testing()
    assert (ClientSession.call_tool, Server.call_tool) == originals

    monkeypatch.setitem(
        sys.modules, "openinference.instrumentation.mcp", ModuleType("installed")
    )
    ctx = hfao.init(tracer_provider=TracerProvider(), auto_instrument=False)
    assert ctx.mcp_patched is False
    assert (ClientSession.call_tool, Server.call_tool) == originals
    reset_for_testing()
