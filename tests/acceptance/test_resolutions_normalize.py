"""Accepted §16 resolutions of the normalizer, redaction and SDK extras.

Q-40 (MCP ``_meta``), Q-42 (replay metadata), Q-43 (cost), Q-45 (reranker
flag), Q-46 (redaction profiles) and Q-48 (OpenAI Agents agent id).
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import uuid
from collections.abc import Callable, Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import hfao
import pytest
from hfao.cli import app as cli_app
from hfao.compute.causal.static import stage1_static
from hfao.config import HFAOConfig
from hfao.ingest.buffer import MemoryBuffer
from hfao.ingest.normalize import normalize
from hfao.ingest.prices import load_prices
from hfao.ingest.server import create_app, serve
from hfao.instrumentations import openai_agents_extra
from hfao.schema.events import Observation
from hfao.schema.otlp import Span
from hfao.sdk.init import reset_for_testing
from hfao.storage import StorageBackend
from hfao.storage.clickhouse_backend import ClickHouseBackend
from hfao.storage.duckdb_backend import DuckDBBackend
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Tracer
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
