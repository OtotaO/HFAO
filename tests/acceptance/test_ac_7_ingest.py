"""AC §7 — ingest server acceptance tests.

Covers §7.5:

- test_429_when_buffer_full
- test_dlq_on_persistent_storage_failure
- test_batch_flush_at_size
- test_batch_flush_at_age
- test_event_version_monotonic

The ``hfao_ingest_backpressure_total`` counter (§7.3) is pinned as a
strict xfail until §16 Q-24 is resolved.

The sustained 500 rps perf gate (§7.5) lives under ``tests/perf/`` and
is exercised separately; it is not part of the CI acceptance gate.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Collection, Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import msgspec
import pytest
from hfao.config import HFAOConfig
from hfao.ingest.buffer import MemoryBuffer
from hfao.ingest.server import IngestWriter, create_app
from hfao.schema.causal import CausalEdge, Method
from hfao.schema.events import Observation
from hfao.schema.scores import Score
from hfao.storage import StorageBackend
from hfao.storage.duckdb_backend import DuckDBBackend
from opentelemetry.proto.collector.trace.v1 import trace_service_pb2
from opentelemetry.proto.trace.v1 import trace_pb2
from starlette.testclient import TestClient


def _otlp_request(span_id_hex: str, model: str = "gpt-4o") -> bytes:
    req = trace_service_pb2.ExportTraceServiceRequest()
    rs = req.resource_spans.add()
    kv = rs.resource.attributes.add()
    kv.key = "hfao.project_id"
    kv.value.string_value = "ingest-test"
    ss = rs.scope_spans.add()
    sp = ss.spans.add()
    sp.trace_id = bytes.fromhex("aa" * 16)
    sp.span_id = bytes.fromhex(span_id_hex)
    sp.name = "chat"
    sp.start_time_unix_nano = 1700000000_000_000_000
    sp.end_time_unix_nano = 1700000000_100_000_000
    sp.status.code = trace_pb2.Status.STATUS_CODE_OK
    for key, val in [
        ("gen_ai.operation.name", "chat"),
        ("gen_ai.request.model", model),
    ]:
        a = sp.attributes.add()
        a.key = key
        a.value.string_value = val
    return req.SerializeToString()


def _obs_n(n: int, *, prefix: str = "o", trace_id: str = "t1") -> list[Observation]:
    now = datetime.now(timezone.utc)
    return [
        Observation(
            project_id="p1",
            trace_id=trace_id,
            observation_id=f"{prefix}{i}",
            name="x",
            type="GENERATION",
            start_time=now,
            ingested_at=now,
        )
        for i in range(n)
    ]


def _post(client: TestClient, span_id_hex: str) -> Any:  # noqa: ANN401 — httpx Response
    return client.post(
        "/v1/traces",
        content=_otlp_request(span_id_hex),
        headers={"content-type": "application/x-protobuf"},
    )


def test_429_when_buffer_full(tmp_path: Path) -> None:
    """§7.3: HTTP 429 + ``Retry-After: 1`` once the buffer is >= 80% full.

    Uses a real ``MemoryBuffer`` so the threshold computation itself is
    exercised (queued observations + scores vs. capacity), not a stub.
    """
    backend = DuckDBBackend(":memory:")
    backend.init_schema()
    buf = MemoryBuffer(capacity=100)
    # Use a per-test tempdir for the body store so the fixture works on
    # GitHub-hosted runners where the Docker default ``/data/bodies`` is
    # not writable.
    cfg = HFAOConfig(project="ingest-test", bodies_path=str(tmp_path / "bodies"))
    app = create_app(backend=backend, buffer=buf, config=cfg)
    with TestClient(app) as client:
        # 78 queued items (78%) is below the threshold: accepted.
        buf.put(_obs_n(78), [])
        assert not buf.near_full()
        ok = _post(client, "0011223344556677")
        assert ok.status_code == 200
        # The accepted span itself was queued: 79 items, still below 80%.
        assert not buf.near_full()
        ok2 = _post(client, "0011223344556678")
        assert ok2.status_code == 200
        # 80 items == 80% of capacity: backpressure engages.
        assert buf.near_full()
        r = _post(client, "0011223344556679")
    assert r.status_code == 429
    assert r.headers.get("Retry-After") == "1"
    # The rejected request must not have been enqueued.
    obs, _ = buf.drain(timeout=0.1)
    assert len(obs) == 80
    assert "0011223344556679" not in {o.observation_id for o in obs}
    # Draining relieves backpressure.
    assert not buf.near_full()


@pytest.mark.xfail(
    strict=True,
    reason=(
        "SPEC §16 Q-24 (pending): §7.3 names hfao_ingest_backpressure_total"
        "{project_id} but no library, /metrics route or label rule is decided."
    ),
)
def test_backpressure_counter_incremented(tmp_path: Path) -> None:
    """§7.3: every 429 increments ``hfao_ingest_backpressure_total``."""
    backend = DuckDBBackend(":memory:")
    backend.init_schema()
    buf = MemoryBuffer(capacity=1)
    buf.put(_obs_n(1), [])
    cfg = HFAOConfig(project="ingest-test", bodies_path=str(tmp_path / "bodies"))
    app = create_app(backend=backend, buffer=buf, config=cfg)
    with TestClient(app) as client:
        assert _post(client, "0011223344556677").status_code == 429
        metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert "hfao_ingest_backpressure_total" in metrics.text


def test_dlq_on_persistent_storage_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _FailingBackend:
        """StorageBackend stub that fails every write_events."""

        def init_schema(self) -> None: ...

        def write_events(self, events: Iterable[Observation]) -> int:
            raise RuntimeError("storage down")

        def write_scores(self, scores: Iterable[Score]) -> int:
            return len(list(scores))

        def write_causal_edges(self, edges: Iterable[CausalEdge]) -> int:
            return len(list(edges))

        def replace_causal_edges(
            self,
            project_id: str,
            trace_id: str,
            edges: Iterable[CausalEdge],
            methods: Collection[Method],
        ) -> int:
            return len(list(edges))

        def get_trace(self, project_id: str, trace_id: str) -> list[Observation]:
            return []

        def list_traces(
            self,
            project_id: str,
            *,
            where_sql: str = "1=1",
            limit: int = 50,
            offset: int = 0,
        ) -> list[dict[str, Any]]:
            return []

        def search_traces_text(
            self, project_id: str, query: str, limit: int = 50
        ) -> list[dict[str, Any]]:
            return []

        def get_causal_edges(
            self, project_id: str, trace_id: str
        ) -> list[CausalEdge]:
            return []

        def get_scores(self, project_id: str, trace_id: str) -> list[Score]:
            return []

        def cost_rollup(
            self,
            project_id: str,
            *,
            date_from: datetime,
            date_to: datetime,
            group_by: list[str],
        ) -> list[dict[str, Any]]:
            return []

        def execute_readonly_sql(
            self, project_id: str, sql: str
        ) -> list[dict[str, Any]]:
            return []

    calls: list[int] = []
    real_write = _FailingBackend.write_events

    def _counting_write(self: _FailingBackend, events: Iterable[Observation]) -> int:
        calls.append(1)
        return real_write(self, events)

    _FailingBackend.write_events = _counting_write  # type: ignore[method-assign] — count retries
    backend: StorageBackend = _FailingBackend()
    dlq_dir = tmp_path / "dead-letter"
    buf = MemoryBuffer(dlq_dir=dlq_dir)
    writer = IngestWriter(backend=backend, buffer=buf)

    now = datetime.now(timezone.utc)
    obs = Observation(
        project_id="p1",
        trace_id="t1",
        observation_id="o1",
        name="x",
        type="GENERATION",
        start_time=now,
        ingested_at=now,
        input="payload",
    )
    buf.put([obs], [])

    # Invoke the flush path directly, recording (not sleeping) the
    # 100ms/500ms/2s back-off delays.
    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", sleeps.append)
    writer._flush([obs], [])  # pyright: ignore[reportPrivateUsage]

    # §7.2: one initial attempt + 3 retries with 100ms / 500ms / 2s back-off.
    assert len(calls) == 4
    assert sleeps == [pytest.approx(0.1), pytest.approx(0.5), pytest.approx(2.0)]
    assert buf.dlq_size == 1
    # §7.2 single-binary: the batch lands in the ``dead-letter/`` directory
    # (survives a restart), and decodes back to the original observation.
    files = sorted(dlq_dir.glob("*.msgpack"))
    assert len(files) == 1
    decoded = msgspec.msgpack.decode(files[0].read_bytes())
    assert decoded["observations"][0]["observation_id"] == "o1"
    assert decoded["observations"][0]["input"] == "payload"
    assert decoded["scores"] == []


def test_batch_flush_at_size() -> None:
    """§7.2: a drained batch holds at most 10,000 observations."""
    buf = MemoryBuffer(capacity=1_000_000)
    buf.put(_obs_n(5), [])
    obs, _ = buf.drain(timeout=0.1)
    assert [o.observation_id for o in obs] == [f"o{i}" for i in range(5)]

    # One oversized put is split across drains at the 10k cap, in order.
    buf.put(_obs_n(15_000), [])
    first, _ = buf.drain(timeout=0.1)
    second, _ = buf.drain(timeout=0.1)
    assert len(first) == 10_000
    assert len(second) == 5_000
    assert first[0].observation_id == "o0"
    assert second[0].observation_id == "o10000"

    # Two puts that together exceed the cap never merge into one batch.
    buf.put(_obs_n(9_999, prefix="a"), [])
    buf.put(_obs_n(9_999, prefix="b"), [])
    a, _ = buf.drain(timeout=0.1)
    b, _ = buf.drain(timeout=0.1)
    assert len(a) <= 10_000 and len(b) <= 10_000
    assert len(a) + len(b) == 19_998


def test_batch_flush_at_age(tmp_path: Path) -> None:
    """§7.2: a partial batch is flushed to storage within 2 s.

    An empty drain blocks for ``timeout`` and returns nothing; a single
    queued observation (far below the size cap) is persisted by the
    writer within the 2 s age cap.
    """
    buf = MemoryBuffer()
    started = time.monotonic()
    obs, scs = buf.drain(timeout=0.2)
    elapsed = time.monotonic() - started
    assert obs == [] and scs == []
    assert 0.15 <= elapsed <= 1.0

    backend = DuckDBBackend(str(tmp_path / "age.duckdb"))
    backend.init_schema()
    writer = IngestWriter(backend=backend, buffer=buf)
    writer.start()
    try:
        # Let the writer enter its idle drain wait first.
        time.sleep(0.3)
        put_at = time.monotonic()
        buf.put(_obs_n(1), [])
        found_at: float | None = None
        while time.monotonic() - put_at < 5.0:
            if backend.get_trace("p1", "t1"):
                found_at = time.monotonic()
                break
            time.sleep(0.02)
    finally:
        writer.stop(timeout=5.0)
    assert found_at is not None, "partial batch never flushed"
    assert found_at - put_at <= 2.5


def test_event_version_monotonic() -> None:
    """§7.4: higher event_version overwrites lower per (trace, observation)."""
    backend = DuckDBBackend(":memory:")
    backend.init_schema()
    buf = MemoryBuffer()
    writer = IngestWriter(backend=backend, buffer=buf)
    writer.start()

    now = datetime.now(timezone.utc)
    obs_v1 = Observation(
        project_id="p1",
        trace_id="t1",
        observation_id="o1",
        name="x",
        type="GENERATION",
        start_time=now,
        ingested_at=now,
        status="ok",
        event_version=1,
    )
    obs_v2 = Observation(
        project_id="p1",
        trace_id="t1",
        observation_id="o1",
        name="x",
        type="GENERATION",
        start_time=now,
        ingested_at=now,
        status="error",
        event_version=2,
    )
    buf.put([obs_v1], [])
    buf.put([obs_v2], [])
    # Let the writer drain.
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        got = backend.get_trace("p1", "t1")
        if got and got[0].event_version == 2:
            break
        time.sleep(0.05)
    writer.stop(timeout=2.0)
    got = backend.get_trace("p1", "t1")
    assert len(got) == 1
    assert got[0].status == "error"
    assert got[0].event_version == 2


def test_event_version_monotonic_through_ingest(tmp_path: Path) -> None:
    """§7.4: the ingest path assigns a monotonic ``event_version``.

    The same OTLP span posted twice must get a strictly higher version the
    second time, so the re-ingested row wins on both DuckDB and
    ClickHouse ReplacingMergeTree (equal versions have no ordering).
    """
    backend = DuckDBBackend(":memory:")
    backend.init_schema()
    buf = MemoryBuffer()
    cfg = HFAOConfig(project="ingest-test", bodies_path=str(tmp_path / "bodies"))
    app = create_app(backend=backend, buffer=buf, config=cfg)
    with TestClient(app) as client:
        assert _post(client, "0011223344556677").status_code == 200
        first, _ = buf.drain(timeout=0.5)
        assert client.post(
            "/v1/traces",
            content=_otlp_request("0011223344556677", model="gpt-4o-mini"),
            headers={"content-type": "application/x-protobuf"},
        ).status_code == 200
        second, _ = buf.drain(timeout=0.5)
    [v1] = first
    [v2] = second
    assert v1.observation_id == v2.observation_id
    assert v2.event_version > v1.event_version
    # Write newest first: the stored row must still be the higher version.
    backend.write_events([v2])
    backend.write_events([v1])
    [stored] = backend.get_trace(v1.project_id, v1.trace_id)
    assert stored.event_version == v2.event_version
    assert stored.model == "gpt-4o-mini"


def test_writer_protocol_safety() -> None:
    """Smoke: writer stops cleanly even with no batches."""
    backend = DuckDBBackend(":memory:")
    backend.init_schema()
    buf = MemoryBuffer()
    writer = IngestWriter(backend=backend, buffer=buf)
    writer.start()
    writer.stop(timeout=2.0)
    # Thread should be gone.
    _ = threading  # retained for potential thread-count assertions


@pytest.mark.perf
def test_otlp_http_under_load_500_rps() -> None:
    """§7.5 perf gate — marker-only; real runner lives under tests/perf/.

    Skipped in acceptance runs; exercised by the perf CI job.
    """
    pytest.skip("perf gate handled by tests/perf runner")
