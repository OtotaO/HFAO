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
