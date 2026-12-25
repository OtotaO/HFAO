"""Accepted §16 resolutions of the normalizer, redaction and SDK extras.

Q-40 (MCP ``_meta``), Q-42 (replay metadata), Q-43 (cost), Q-45 (reranker
flag), Q-46 (redaction profiles) and Q-48 (OpenAI Agents agent id).
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import hfao
import pytest
from hfao.cli import app as cli_app
from hfao.compute.causal.static import stage1_static
from hfao.config import HFAOConfig
from hfao.ingest.buffer import MemoryBuffer
from hfao.ingest.normalize import normalize
from hfao.ingest.server import create_app
from hfao.instrumentations import openai_agents_extra
from hfao.schema.events import Observation
from hfao.schema.otlp import Span
from hfao.sdk.init import reset_for_testing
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
