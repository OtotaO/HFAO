"""Regression tests for ingest-plane defects (SPEC §5.1, §6.5, §7).

These are additions beyond the §14 minimum; each one pins a bug that was
reproduced against the shipped code and fails without its fix.
"""

from __future__ import annotations

import asyncio
import gzip
import json
import logging
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterable, Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal, cast

import hfao.ingest.normalize as normalize_mod
import msgspec
import pytest
from hfao.config import HFAOConfig
from hfao.ingest.buffer import MemoryBuffer, RedisBuffer, _Batch, make_buffer
from hfao.ingest.normalize import normalize, normalize_scores
from hfao.ingest.otlp_http import parse_logs
from hfao.ingest.redact import RedactionConfig, Redactor
from hfao.ingest.server import IngestWriter, create_app
from hfao.schema.events import Observation, ToolCall
from hfao.schema.otlp import Span, SpanEvent
from hfao.schema.scores import Score
from hfao.storage import StorageBackend
from hfao.storage.duckdb_backend import DuckDBBackend
from opentelemetry.proto.collector.logs.v1 import logs_service_pb2
from opentelemetry.proto.collector.trace.v1 import trace_service_pb2
from opentelemetry.proto.trace.v1 import trace_pb2
from starlette.testclient import TestClient

_TRACE_HEX = "5b8efff798038103d269b633813fc60c"
_SPAN_HEX = "eee19b7ec3c1b174"
_PARENT_HEX = "eee19b7ec3c1b173"


def _trace_request(
    *, project: str = "regress", span_hex: str = _SPAN_HEX
) -> trace_service_pb2.ExportTraceServiceRequest:
    req = trace_service_pb2.ExportTraceServiceRequest()
    rs = req.resource_spans.add()
    kv = rs.resource.attributes.add()
    kv.key = "hfao.project_id"
    kv.value.string_value = project
    sp = rs.scope_spans.add().spans.add()
    sp.trace_id = bytes.fromhex(_TRACE_HEX)
    sp.span_id = bytes.fromhex(span_hex)
    sp.parent_span_id = bytes.fromhex(_PARENT_HEX)
    sp.name = "chat"
    sp.start_time_unix_nano = 1700000000_000_000_000
    sp.end_time_unix_nano = 1700000000_100_000_000
    sp.status.code = trace_pb2.Status.STATUS_CODE_OK
    a = sp.attributes.add()
    a.key = "gen_ai.operation.name"
    a.value.string_value = "chat"
    return req


# ---------------------------------------------------------------------------
# §7.1 — production entrypoint actually serves and persists
# ---------------------------------------------------------------------------


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _children(pid: int) -> set[int]:
    out: set[int] = set()
    task_dir = Path(f"/proc/{pid}/task")
    if not task_dir.exists():
        return out
    for t in task_dir.iterdir():
        try:
            out.update(int(x) for x in (t / "children").read_text().split())
        except OSError:
            continue
    return out


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    stat = Path(f"/proc/{pid}/stat")
    # A zombie still answers kill(0); treat it as gone.
    return not (stat.exists() and stat.read_text().split(")")[-1].split()[0] == "Z")


@pytest.mark.skipif(not Path("/proc").exists(), reason="needs /proc to track workers")
def test_serve_entrypoint_serves_and_persists(tmp_path: Path) -> None:
    port = _free_port()
    db = tmp_path / "hfao.duckdb"
    env = {
        **os.environ,
        "HFAO_BACKEND": "duckdb",
        "HFAO_DUCKDB_PATH": str(db),
        "HFAO_BODIES_PATH": str(tmp_path / "bodies"),
        "HFAO_CONTROL_PLANE_DSN": f"sqlite:///{tmp_path / 'control.db'}",
        "HFAO_INGEST_HOST": "127.0.0.1",
        "HFAO_INGEST_PORT": str(port),
    }
    env.pop("HFAO_REDIS_URL", None)
    proc = subprocess.Popen(
        [sys.executable, "-m", "hfao.ingest.server"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    base = f"http://127.0.0.1:{port}"
    workers: set[int] = set()
    try:
        deadline = time.monotonic() + 30
        healthy = False
        while time.monotonic() < deadline and proc.poll() is None:
            try:
                with urllib.request.urlopen(f"{base}/health", timeout=1) as r:
                    healthy = r.status == 200
                    break
            except (urllib.error.URLError, ConnectionError, OSError):
                time.sleep(0.2)
        assert healthy, "ingest server never became healthy"

        req = urllib.request.Request(
            f"{base}/v1/traces",
            data=_trace_request().SerializeToString(),
            headers={"content-type": "application/x-protobuf"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            assert r.status == 200
        workers = _children(proc.pid)
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            pytest.fail("ingest server did not exit on SIGINT")
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and any(_alive(w) for w in workers):
        time.sleep(0.1)
    assert not any(_alive(w) for w in workers), "granian worker outlived parent"

    backend = DuckDBBackend(str(db))
    try:
        rows = backend.get_trace("regress", _TRACE_HEX)
    finally:
        backend.close()
    assert [o.observation_id for o in rows] == [_SPAN_HEX]


# ---------------------------------------------------------------------------
# §7.2 — writer survives buffer errors, drains on stop, DLQ to dead-letter/
# ---------------------------------------------------------------------------


class _RecordingBackend:
    def __init__(self, delay: float = 0.0, fail: bool = False) -> None:
        self.delay = delay
        self.fail = fail
        self.written: list[Observation] = []
        self.write_started = threading.Event()

    def write_events(self, events: list[Observation]) -> None:
        self.write_started.set()
        if self.delay:
            time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("storage down")
        self.written.extend(events)

    def get_observations(self, keys: Any, *, started: Any = None) -> list[Observation]:
        return []

    def write_scores(self, scores: list[Score]) -> None:
        if self.fail:
            raise RuntimeError("storage down")


def _obs(i: int | str) -> Observation:
    now = datetime.now(timezone.utc)
    return Observation(
        project_id="p1",
        trace_id="t1",
        observation_id=f"o{i}",
        name="x",
        type="GENERATION",
        start_time=now,
        ingested_at=now,
    )


def test_writer_survives_buffer_drain_error() -> None:
    class _FlakyBuffer(MemoryBuffer):
        calls = 0

        def drain(self, timeout: float) -> tuple[list[Observation], list[Score]]:
            type(self).calls += 1
            if type(self).calls == 1:
                raise ConnectionError("redis blip")
            return super().drain(timeout)

    backend = _RecordingBackend()
    buf = _FlakyBuffer()
    writer = IngestWriter(backend=cast(StorageBackend, backend), buffer=buf)
    writer.start()
    try:
        buf.put([_obs(1)], [])
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not backend.written:
            time.sleep(0.02)
        assert [o.observation_id for o in backend.written] == ["o1"]
        assert writer._thread.is_alive()  # pyright: ignore[reportPrivateUsage]
    finally:
        writer.stop()


def test_writer_drains_queue_on_stop() -> None:
    backend = _RecordingBackend(delay=0.3)
    buf = MemoryBuffer(capacity=100_000)
    writer = IngestWriter(backend=cast(StorageBackend, backend), buffer=buf)
    writer.start()
    buf.put([_obs(0)], [])
    assert backend.write_started.wait(5)
    for i in range(1, 50):
        buf.put([_obs(i)], [])
    writer.stop()
    assert len(backend.written) == 50
    assert buf.drain(timeout=0.01) == ([], [])


def test_dlq_written_to_dead_letter_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hfao.ingest.server as server_mod

    monkeypatch.setattr(server_mod.time, "sleep", lambda _s: None)
    dlq_dir = tmp_path / "dead-letter"
    buf = MemoryBuffer(dlq_dir=dlq_dir)
    writer = IngestWriter(
        backend=cast(StorageBackend, _RecordingBackend(fail=True)), buffer=buf
    )
    writer._flush([_obs(1)], [])  # pyright: ignore[reportPrivateUsage]

    files = list(dlq_dir.iterdir())
    assert len(files) == 1
    batch = msgspec.msgpack.Decoder(_Batch).decode(files[0].read_bytes())
    assert batch.observations[0].observation_id == "o1"
    assert buf.dlq_size == 1
    # Survives a restart: a fresh buffer process finds the file on disk.
    MemoryBuffer(dlq_dir=dlq_dir)
    assert list(dlq_dir.iterdir()) == files

    other = tmp_path / "other"
    mb = make_buffer(None, dlq_dir=other)
    assert isinstance(mb, MemoryBuffer)
    mb.put_dlq([_obs(2)], [])
    assert len(list(other.iterdir())) == 1


# ---------------------------------------------------------------------------
# §7.3 — Redis buffer backpressure tracks the backlog, never evicts
# ---------------------------------------------------------------------------


@pytest.fixture
def redis_url(tmp_path: Path) -> Iterator[str]:
    server = shutil.which("redis-server")
    if server is None:
        pytest.skip("redis-server not installed")
    port = _free_port()
    proc = subprocess.Popen(
        [server, "--port", str(port), "--bind", "127.0.0.1", "--save", "",
         "--appendonly", "no", "--dir", str(tmp_path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                break
            except OSError:
                time.sleep(0.05)
        yield f"redis://127.0.0.1:{port}/0"
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def test_redis_buffer_backpressure_tracks_backlog_not_history(
    redis_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hfao.ingest.buffer as buffer_mod

    monkeypatch.setattr(buffer_mod, "_SPANS_MAX_BYTES", 50_000)  # §16 Q-61
    monkeypatch.setattr(buffer_mod, "_MEASURE_INTERVAL_S", 0.0)
    buf = RedisBuffer(redis_url)
    for i in range(95):
        buf.put([_obs(i)], [])
        obs, _ = buf.drain(timeout=0.05)
        buf.commit()
        assert [o.observation_id for o in obs] == [f"o{i}"]
    assert buf.near_full() is False
    assert int(buf._client.xlen(buf._stream)) == 0  # pyright: ignore[reportPrivateUsage]

    for i in range(80):
        buf.put([_obs(i)], [])
    assert buf.near_full() is True
    drained = 0
    while True:
        obs, _ = buf.drain(timeout=0.05)
        buf.commit()
        if not obs:
            break
        drained += len(obs)
    assert drained == 80
    assert buf.near_full() is False


def test_redis_buffer_put_never_evicts_unconsumed(redis_url: str) -> None:
    buf = RedisBuffer(redis_url)
    for i in range(250):
        buf.put([_obs(i)], [])
    seen: list[str] = []
    while True:
        obs, _ = buf.drain(timeout=0.05)
        buf.commit()
        if not obs:
            break
        seen.extend(o.observation_id for o in obs)
    assert seen == [f"o{i}" for i in range(250)]


# ---------------------------------------------------------------------------
# §6.5 — redaction is linear-time and covers every free-text field
# ---------------------------------------------------------------------------

_ALL_KINDS = {"email", "phone", "cc", "ssn", "aws_key", "anthropic_key", "openai_key", "ip"}


@pytest.mark.parametrize("unit", ["a.", "a@", "1-"])
def test_redaction_regex_linear_time(unit: str) -> None:
    r = Redactor(RedactionConfig(builtin_kinds=set(_ALL_KINDS)))
    text = unit * (1 << 19)  # 1 MiB
    started = time.monotonic()
    r.redact_text(text)
    assert time.monotonic() - started < 2.0


def test_redaction_email_still_matches() -> None:
    r = Redactor()
    assert (
        r.redact_text("mail bob@example.com, a.b+c@x.co.uk.")
        == "mail [REDACTED:email], [REDACTED:email]."
    )


def _pii_observation() -> Observation:
    now = datetime.now(timezone.utc)
    return Observation(
        project_id="p1",
        trace_id="t1",
        observation_id="o1",
        name="execute_tool",
        type="TOOL",
        start_time=now,
        ingested_at=now,
        tool_calls=[
            ToolCall(
                id="c1",
                name="lookup",
                arguments='{"email":"bob@example.com","key":"AKIAABCDEFGHIJKLMNOP"}',
                result="SSN 123-45-6789",
                error="mail bob@example.com",
            )
        ],
        metadata={"contact": "bob@example.com"},
        model_parameters={"stop_sequences": "bob@example.com"},
        tool_definitions={"lookup": "call bob@example.com"},
    )


def test_redaction_covers_tool_calls_and_metadata() -> None:
    out = Redactor().redact_observation(_pii_observation())
    blob = msgspec.json.encode(out).decode()
    for raw in ("bob@example.com", "AKIAABCDEFGHIJKLMNOP", "123-45-6789"):
        assert raw not in blob
    for marker in ("[REDACTED:email]", "[REDACTED:aws_key]", "[REDACTED:ssn]"):
        assert marker in blob
    [tc] = out.tool_calls
    assert (tc.id, tc.name) == ("c1", "lookup")
    assert set(out.metadata) == {"contact"}
    assert set(out.model_parameters) == {"stop_sequences"}


def test_redaction_disabled_is_identity() -> None:
    r = Redactor(RedactionConfig(enabled=False))
    obs = _pii_observation()
    assert r.redact_observation(obs) is obs
    now = datetime.now(timezone.utc)
    s = Score(
        project_id="p",
        trace_id="t",
        observation_id="o",
        name="n",
        comment="bob@example.com",
        source="LLM_JUDGE",
        timestamp=now,
    )
    assert r.redact_score(s) is s


def _eval_event_attrs(pb_attrs: Any) -> None:
    for key, val in [
        ("gen_ai.evaluation.name", "helpfulness"),
        ("gen_ai.evaluation.explanation", "user bob@example.com SSN 123-45-6789"),
        ("gen_ai.evaluation.score", "bob@example.com"),
    ]:
        a = pb_attrs.add()
        a.key = key
        a.value.string_value = val


@pytest.fixture
def ingest_client(tmp_path: Path) -> Iterator[tuple[TestClient, MemoryBuffer]]:
    backend = DuckDBBackend(":memory:")
    backend.init_schema()
    buffer = MemoryBuffer()
    cfg = HFAOConfig(project="acme", bodies_path=str(tmp_path / "bodies"))
    app = create_app(backend=backend, buffer=buffer, config=cfg)
    with TestClient(app) as c:
        yield c, buffer


def _drain_all(buffer: MemoryBuffer) -> tuple[list[Observation], list[Score]]:
    obs: list[Observation] = []
    scores: list[Score] = []
    while True:
        o, s = buffer.drain(timeout=0.05)
        if not o and not s:
            return obs, scores
        obs.extend(o)
        scores.extend(s)


def test_redaction_covers_score_comment(
    ingest_client: tuple[TestClient, MemoryBuffer],
) -> None:
    client, buffer = ingest_client
    treq = _trace_request()
    ev = treq.resource_spans[0].scope_spans[0].spans[0].events.add()
    ev.name = "gen_ai.evaluation.result"
    ev.time_unix_nano = 1700000000_000_000_000
    _eval_event_attrs(ev.attributes)
    r = client.post(
        "/v1/traces",
        content=treq.SerializeToString(),
        headers={"content-type": "application/x-protobuf"},
    )
    assert r.status_code == 200

    lreq = logs_service_pb2.ExportLogsServiceRequest()
    lr = lreq.resource_logs.add().scope_logs.add().log_records.add()
    lr.time_unix_nano = 1700000000_000_000_000
    lr.trace_id = bytes.fromhex(_TRACE_HEX)
    lr.span_id = bytes.fromhex(_SPAN_HEX)
    lr.event_name = "gen_ai.evaluation.result"
    _eval_event_attrs(lr.attributes)
    r = client.post(
        "/v1/logs",
        content=lreq.SerializeToString(),
        headers={"content-type": "application/x-protobuf"},
    )
    assert r.status_code == 200

    _, scores = _drain_all(buffer)
    assert len(scores) == 2
    for s in scores:
        blob = f"{s.comment} {s.string_value}"
        assert "bob@example.com" not in blob
        assert "123-45-6789" not in blob
        assert "[REDACTED:email]" in blob


# ---------------------------------------------------------------------------
# §5.1 — OTLP/JSON hex ids, unknown fields
# ---------------------------------------------------------------------------


def _otlp_json_body(*, extra_field: bool = False) -> bytes:
    span: dict[str, Any] = {
        "traceId": _TRACE_HEX,
        "spanId": _SPAN_HEX,
        "parentSpanId": _PARENT_HEX,
        "name": "chat",
        "kind": 1,
        "startTimeUnixNano": "1700000000000000000",
        "endTimeUnixNano": "1700000000100000000",
        "attributes": [
            {"key": "gen_ai.operation.name", "value": {"stringValue": "chat"}}
        ],
        "links": [{"traceId": _TRACE_HEX, "spanId": _PARENT_HEX}],
    }
    if extra_field:
        span["futureField"] = {"x": 1}
    body = {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [
                        {"key": "hfao.project_id", "value": {"stringValue": "regress"}}
                    ]
                },
                "scopeSpans": [{"scope": {"name": "s"}, "spans": [span]}],
            }
        ]
    }
    return json.dumps(body).encode()


def test_otlp_http_json_hex_ids(ingest_client: tuple[TestClient, MemoryBuffer]) -> None:
    client, buffer = ingest_client
    r = client.post(
        "/v1/traces", content=_otlp_json_body(), headers={"content-type": "application/json"}
    )
    assert r.status_code == 200
    [o_json], _ = _drain_all(buffer)
    assert (o_json.trace_id, o_json.observation_id, o_json.parent_observation_id) == (
        _TRACE_HEX,
        _SPAN_HEX,
        _PARENT_HEX,
    )

    r = client.post(
        "/v1/traces",
        content=_trace_request().SerializeToString(),
        headers={"content-type": "application/x-protobuf"},
    )
    assert r.status_code == 200
    [o_pb], _ = _drain_all(buffer)
    assert (o_pb.trace_id, o_pb.observation_id, o_pb.parent_observation_id) == (
        o_json.trace_id,
        o_json.observation_id,
        o_json.parent_observation_id,
    )


def test_otlp_http_json_ignores_unknown_fields(
    ingest_client: tuple[TestClient, MemoryBuffer],
) -> None:
    client, buffer = ingest_client
    r = client.post(
        "/v1/traces",
        content=_otlp_json_body(extra_field=True),
        headers={"content-type": "application/json"},
    )
    assert r.status_code == 200
    obs, _ = _drain_all(buffer)
    assert len(obs) == 1


def test_otlp_logs_json_hex_span_id() -> None:
    body = {
        "resourceLogs": [
            {
                "scopeLogs": [
                    {
                        "logRecords": [
                            {
                                "timeUnixNano": "1700000000000000000",
                                "eventName": "gen_ai.user.message",
                                "traceId": _TRACE_HEX,
                                "spanId": _SPAN_HEX,
                                "body": {"stringValue": "hi"},
                            }
                        ]
                    }
                ]
            }
        ]
    }
    [(span_id, ev)] = parse_logs(json.dumps(body).encode(), "application/json")
    assert span_id == _SPAN_HEX
    assert ev.name == "gen_ai.user.message"


# ---------------------------------------------------------------------------
# §7.1 — streamed 4 MiB body limit, gzip Content-Encoding
# ---------------------------------------------------------------------------

_LIMIT = 4 * 1024 * 1024


def _asgi_post(
    app: Any,
    path: str,
    chunks: list[bytes],
    headers: dict[str, str],
) -> tuple[int, int]:
    """POST ``chunks`` to the ASGI app; return (status, body chunks consumed)."""
    consumed = 0
    status: list[int] = []

    async def receive() -> dict[str, Any]:
        nonlocal consumed
        if consumed < len(chunks):
            consumed += 1
            return {
                "type": "http.request",
                "body": chunks[consumed - 1],
                "more_body": consumed < len(chunks),
            }
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        if message["type"] == "http.response.start":
            status.append(int(message["status"]))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
        "client": ("127.0.0.1", 1),
        "server": ("127.0.0.1", 4318),
    }
    asyncio.run(app(scope, receive, send))
    return status[0], consumed


@pytest.fixture
def wire_app(tmp_path: Path) -> tuple[Any, MemoryBuffer]:
    backend = DuckDBBackend(":memory:")
    backend.init_schema()
    buffer = MemoryBuffer()
    cfg = HFAOConfig(project="acme", bodies_path=str(tmp_path / "bodies"))
    return create_app(backend=backend, buffer=buffer, config=cfg), buffer


def test_oversize_content_length_rejected_before_reading(
    wire_app: tuple[Any, MemoryBuffer],
) -> None:
    app, _ = wire_app
    status, consumed = _asgi_post(
        app,
        "/v1/traces",
        [b"x" * 1024],
        {"content-type": "application/x-protobuf", "content-length": str(_LIMIT + 1)},
    )
    assert status == 413
    assert consumed == 0


def test_chunked_body_cut_off_at_limit(wire_app: tuple[Any, MemoryBuffer]) -> None:
    app, _ = wire_app
    chunk = b"x" * (1024 * 1024)
    chunks = [chunk] * 64  # 64 MiB offered, no Content-Length
    status, consumed = _asgi_post(
        app, "/v1/traces", chunks, {"content-type": "application/x-protobuf"}
    )
    assert status == 413
    assert consumed <= _LIMIT // len(chunk) + 1


def _gzip(data: bytes) -> bytes:
    return gzip.compress(data)


def test_gzip_traces_and_logs_accepted(
    ingest_client: tuple[TestClient, MemoryBuffer],
) -> None:
    client, buffer = ingest_client
    r = client.post(
        "/v1/traces",
        content=_gzip(_trace_request().SerializeToString()),
        headers={"content-type": "application/x-protobuf", "content-encoding": "gzip"},
    )
    assert r.status_code == 200
    obs, _ = _drain_all(buffer)
    assert len(obs) == 1

    lreq = logs_service_pb2.ExportLogsServiceRequest()
    lr = lreq.resource_logs.add().scope_logs.add().log_records.add()
    lr.time_unix_nano = 1700000000_000_000_000
    lr.trace_id = bytes.fromhex(_TRACE_HEX)
    lr.span_id = bytes.fromhex(_SPAN_HEX)
    lr.event_name = "gen_ai.evaluation.result"
    a = lr.attributes.add()
    a.key = "gen_ai.evaluation.score"
    a.value.double_value = 0.5
    r = client.post(
        "/v1/logs",
        content=_gzip(lreq.SerializeToString()),
        headers={"content-type": "application/x-protobuf", "content-encoding": "gzip"},
    )
    assert r.status_code == 200
    _, scores = _drain_all(buffer)
    assert len(scores) == 1


def test_gzip_bomb_and_bad_encodings(
    ingest_client: tuple[TestClient, MemoryBuffer],
) -> None:
    client, _ = ingest_client
    pb = {"content-type": "application/x-protobuf"}
    bomb = _gzip(b"\0" * (_LIMIT + 1))
    assert len(bomb) < _LIMIT
    r = client.post("/v1/traces", content=bomb, headers={**pb, "content-encoding": "gzip"})
    assert r.status_code == 413
    r = client.post("/v1/traces", content=b"abc", headers={**pb, "content-encoding": "br"})
    assert r.status_code == 415
    r = client.post(
        "/v1/traces", content=b"not gzip at all", headers={**pb, "content-encoding": "gzip"}
    )
    assert r.status_code == 400


def test_body_exactly_at_limit_is_read(
    ingest_client: tuple[TestClient, MemoryBuffer],
) -> None:
    client, _ = ingest_client
    # Exactly at the limit passes the size gate (then fails to parse: 400).
    r = client.post(
        "/v1/traces", content=b"\xff" * _LIMIT, headers={"content-type": "application/x-protobuf"}
    )
    assert r.status_code == 400
    r = client.post(
        "/v1/traces",
        content=b"\xff" * (_LIMIT + 1),
        headers={"content-type": "application/x-protobuf"},
    )
    assert r.status_code == 413


# ---------------------------------------------------------------------------
# §5.2/§5.3 — one malformed span never fails the whole export batch
# ---------------------------------------------------------------------------


def _set_attr(pb_attrs: Any, key: str, val: object) -> None:
    a = pb_attrs.add()
    a.key = key
    if isinstance(val, bool):
        a.value.bool_value = val
    elif isinstance(val, int):
        a.value.int_value = val
    elif isinstance(val, float):
        a.value.double_value = val
    else:
        a.value.string_value = str(val)


@pytest.mark.parametrize(
    ("bad", "prompt_tokens"),
    [
        ({"gen_ai.operation.name": "chat", "gen_ai.usage.input_tokens": "lots"}, 0),
        ({"gen_ai.operation.name": "chat", "gen_ai.usage.input_tokens": "12.5"}, 12),
        ({"gen_ai.operation.name": "chat", "gen_ai.usage.input_tokens": float("nan")}, 0),
        ({"openinference.span.kind": "LLM", "llm.token_count.prompt": "n/a"}, 0),
        ({"tag.tags": 5}, 0),
    ],
)
def test_malformed_attribute_does_not_drop_batch(
    ingest_client: tuple[TestClient, MemoryBuffer],
    bad: dict[str, object],
    prompt_tokens: int,
) -> None:
    client, buffer = ingest_client
    req = _trace_request(span_hex="0000000000000001")
    sp = req.resource_spans[0].scope_spans[0].spans.add()
    sp.trace_id = bytes.fromhex(_TRACE_HEX)
    sp.span_id = bytes.fromhex("0000000000000002")
    sp.name = "bad"
    sp.start_time_unix_nano = 1700000000_000_000_000
    sp.end_time_unix_nano = 1700000000_100_000_000
    for k, v in bad.items():
        _set_attr(sp.attributes, k, v)
    r = client.post(
        "/v1/traces",
        content=req.SerializeToString(),
        headers={"content-type": "application/x-protobuf"},
    )
    assert r.status_code == 200
    # The hardened normalizer accepts the span, so nothing is rejected.
    resp = trace_service_pb2.ExportTraceServiceResponse.FromString(r.content)
    assert not resp.HasField("partial_success")
    obs, _ = _drain_all(buffer)
    by_id = {o.observation_id: o for o in obs}
    assert set(by_id) == {"0000000000000001", "0000000000000002"}
    bad_obs = by_id["0000000000000002"]
    assert bad_obs.usage.prompt_tokens == prompt_tokens
    assert bad_obs.tags == []


@pytest.mark.parametrize("bad_project", ["a" * 300, "nul\0byte"], ids=["long", "nul"])
def test_offload_failure_isolated_to_span(
    ingest_client: tuple[TestClient, MemoryBuffer], bad_project: str
) -> None:
    client, buffer = ingest_client
    req = _trace_request(project=bad_project, span_hex="0000000000000003")
    sp = req.resource_spans[0].scope_spans[0].spans[0]
    _set_attr(sp.attributes, "gen_ai.input.messages", "x" * (70 * 1024))
    good = _trace_request(project="regress", span_hex="0000000000000004")
    req.resource_spans.append(good.resource_spans[0])
    r = client.post(
        "/v1/traces",
        content=req.SerializeToString(),
        headers={"content-type": "application/x-protobuf"},
    )
    assert r.status_code == 200
    resp = trace_service_pb2.ExportTraceServiceResponse.FromString(r.content)
    assert resp.partial_success.rejected_spans == 1
    assert "rejected" in resp.partial_success.error_message
    obs, _ = _drain_all(buffer)
    ids = {o.observation_id for o in obs}
    assert "0000000000000004" in ids
    assert "0000000000000003" not in ids


@pytest.mark.parametrize("json_body", [False, True], ids=["protobuf", "json"])
def test_rejected_spans_reported_in_partial_success(
    ingest_client: tuple[TestClient, MemoryBuffer],
    monkeypatch: pytest.MonkeyPatch,
    json_body: bool,
) -> None:
    """OTLP/HTTP partial success: dropped spans are counted, not hidden."""
    import hfao.ingest.server as server_mod

    real = server_mod.normalize

    def flaky(sp: Span, **kwargs: Any) -> list[Observation]:
        if sp.name == "poison":
            raise RuntimeError("boom")
        return real(sp, **kwargs)

    monkeypatch.setattr(server_mod, "normalize", flaky)
    client, buffer = ingest_client
    req = _trace_request(span_hex="0000000000000005")
    spans = req.resource_spans[0].scope_spans[0].spans
    for hex_id in ("0000000000000006", "0000000000000007"):
        sp = spans.add()
        sp.trace_id = bytes.fromhex(_TRACE_HEX)
        sp.span_id = bytes.fromhex(hex_id)
        sp.name = "poison"
        sp.start_time_unix_nano = 1700000000_000_000_000
        sp.end_time_unix_nano = 1700000000_100_000_000
    if json_body:
        from google.protobuf.json_format import MessageToJson, Parse

        body = MessageToJson(req).encode()
        ctype = "application/json"
    else:
        body = req.SerializeToString()
        ctype = "application/x-protobuf"
    r = client.post("/v1/traces", content=body, headers={"content-type": ctype})
    assert r.status_code == 200
    if json_body:
        resp = Parse(r.text, trace_service_pb2.ExportTraceServiceResponse())
    else:
        resp = trace_service_pb2.ExportTraceServiceResponse.FromString(r.content)
    assert resp.partial_success.rejected_spans == 2
    assert resp.partial_success.error_message
    obs, _ = _drain_all(buffer)
    assert {o.observation_id for o in obs} == {"0000000000000005"}


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (7, 7),
        (True, 1),
        (12.5, 12),
        ("12", 12),
        (" 7 ", 7),
        ("12.5", 12),
        ("lots", 0),
        (float("nan"), 0),
        (float("inf"), 0),
        (-3, 0),
        (None, 0),
        ([], 0),
        ({}, 0),
    ],
)
def test_to_int_coercion(value: object, expected: int) -> None:
    assert normalize_mod._to_int(value) == expected  # pyright: ignore[reportPrivateUsage]


# ---------------------------------------------------------------------------
# §5.1 — evaluation-event scores: server default project, semconv keys
# ---------------------------------------------------------------------------


def _eval_span(attrs: dict[str, Any], *, project: str | None = None) -> Span:
    now = datetime(2026, 4, 20, tzinfo=timezone.utc)
    span_attrs: dict[str, Any] = {"gen_ai.operation.name": "invoke_agent"}
    if project is not None:
        span_attrs["hfao.project_id"] = project
    return Span(
        trace_id=_TRACE_HEX,
        span_id=_SPAN_HEX,
        name="invoke_agent",
        start_time=now,
        end_time=now,
        attributes=span_attrs,
        events=[SpanEvent(name="gen_ai.evaluation.result", timestamp=now, attributes=attrs)],
    )


def test_scores_use_default_project() -> None:
    span = _eval_span({"gen_ai.evaluation.score": 0.5})
    [o] = normalize(span, default_project_id="acme")
    [s] = normalize_scores(span, default_project_id="acme")
    assert o.project_id == s.project_id == "acme"


def test_trace_scores_land_in_server_project(
    ingest_client: tuple[TestClient, MemoryBuffer],
) -> None:
    client, buffer = ingest_client
    req = trace_service_pb2.ExportTraceServiceRequest()
    sp = req.resource_spans.add().scope_spans.add().spans.add()
    sp.trace_id = bytes.fromhex(_TRACE_HEX)
    sp.span_id = bytes.fromhex(_SPAN_HEX)
    sp.name = "chat"
    sp.start_time_unix_nano = 1700000000_000_000_000
    ev = sp.events.add()
    ev.name = "gen_ai.evaluation.result"
    _set_attr(ev.attributes, "gen_ai.evaluation.score", 0.5)
    r = client.post(
        "/v1/traces",
        content=req.SerializeToString(),
        headers={"content-type": "application/x-protobuf"},
    )
    assert r.status_code == 200
    [o], [s] = _drain_all(buffer)
    assert o.project_id == s.project_id == "acme"


def test_semconv_score_value_and_label() -> None:
    span = _eval_span(
        {"gen_ai.evaluation.score.value": 0.9, "gen_ai.evaluation.score.label": "pass"},
        project="p1",
    )
    [s] = normalize_scores(span)
    assert s.value == pytest.approx(0.9)
    assert s.string_value == "pass"


def test_legacy_score_key_still_supported() -> None:
    [s] = normalize_scores(_eval_span({"gen_ai.evaluation.score": 0.95}, project="p1"))
    assert s.value == pytest.approx(0.95)
    assert s.string_value is None


# ---------------------------------------------------------------------------
# §7.4 — normalizer assigns monotonic event_version
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "attrs",
    [
        {"gen_ai.operation.name": "chat"},
        {"openinference.span.kind": "LLM"},
        {"http.method": "GET"},
    ],
)
def test_normalizer_event_version_monotonic(attrs: dict[str, Any]) -> None:
    now = datetime(2026, 4, 20, tzinfo=timezone.utc)

    def span(status: Literal["ok", "error"]) -> Span:
        return Span(
            trace_id=_TRACE_HEX,
            span_id=_SPAN_HEX,
            name="op",
            start_time=now,
            end_time=now,
            status=status,
            attributes={**attrs, "hfao.project_id": "p1"},
        )

    [first] = normalize(span("ok"))
    [second] = normalize(span("error"))
    assert second.event_version > first.event_version

    backend = DuckDBBackend(":memory:")
    backend.init_schema()
    backend.write_events([first])
    backend.write_events([second])
    [got] = backend.get_trace("p1", _TRACE_HEX)
    assert got.status == "error"
    assert got.event_version == second.event_version


# ---------------------------------------------------------------------------
# §5.1 — /v1/logs scores keep their trace id and resolve the project like
# /v1/traces (resource → record → server default)
# ---------------------------------------------------------------------------


def _logs_request(
    *,
    trace_hex: str | None = _TRACE_HEX,
    resource_project: str | None = None,
    record_project: str | None = None,
    event_name: str = "gen_ai.evaluation.result",
) -> logs_service_pb2.ExportLogsServiceRequest:
    lreq = logs_service_pb2.ExportLogsServiceRequest()
    rl = lreq.resource_logs.add()
    if resource_project is not None:
        a = rl.resource.attributes.add()
        a.key = "hfao.project_id"
        a.value.string_value = resource_project
    lr = rl.scope_logs.add().log_records.add()
    lr.time_unix_nano = 1700000000_000_000_000
    if trace_hex is not None:
        lr.trace_id = bytes.fromhex(trace_hex)
    lr.span_id = bytes.fromhex(_SPAN_HEX)
    lr.event_name = event_name
    if record_project is not None:
        a = lr.attributes.add()
        a.key = "hfao.project_id"
        a.value.string_value = record_project
    a = lr.attributes.add()
    a.key = "gen_ai.evaluation.score"
    a.value.double_value = 0.25
    return lreq


def _post_logs(client: TestClient, lreq: logs_service_pb2.ExportLogsServiceRequest) -> Any:
    return client.post(
        "/v1/logs",
        content=lreq.SerializeToString(),
        headers={"content-type": "application/x-protobuf"},
    )


def test_log_score_keeps_trace_id_and_resource_project(
    ingest_client: tuple[TestClient, MemoryBuffer],
) -> None:
    client, buffer = ingest_client
    r = _post_logs(client, _logs_request(resource_project="proj-from-resource"))
    assert r.status_code == 200
    _, scores = _drain_all(buffer)
    [s] = scores
    assert s.trace_id == _TRACE_HEX
    assert s.observation_id == _SPAN_HEX
    assert s.project_id == "proj-from-resource"


def test_log_score_record_project_then_server_default(
    ingest_client: tuple[TestClient, MemoryBuffer],
) -> None:
    client, buffer = ingest_client
    assert _post_logs(client, _logs_request(record_project="proj-rec")).status_code == 200
    assert _post_logs(client, _logs_request()).status_code == 200
    _, scores = _drain_all(buffer)
    assert [s.project_id for s in scores] == ["proj-rec", "acme"]


def test_log_score_without_trace_id_rejected(
    ingest_client: tuple[TestClient, MemoryBuffer],
) -> None:
    client, buffer = ingest_client
    r = _post_logs(client, _logs_request(trace_hex=None))
    assert r.status_code == 200
    resp = logs_service_pb2.ExportLogsServiceResponse()
    resp.ParseFromString(r.content)
    assert resp.partial_success.rejected_log_records == 1
    _, scores = _drain_all(buffer)
    assert scores == []


def test_log_record_outside_q23_is_logged(
    ingest_client: tuple[TestClient, MemoryBuffer],
    caplog: pytest.LogCaptureFixture,
) -> None:
    client, buffer = ingest_client
    with caplog.at_level(logging.WARNING, logger="hfao.ingest.server"):
        r = _post_logs(client, _logs_request(event_name="gen_ai.other.message"))
    assert r.status_code == 200
    assert "not merged" in caplog.text
    _, scores = _drain_all(buffer)
    assert scores == []


# ---------------------------------------------------------------------------
# §7.2 / §7.3 — drained batches respect 10,000 items and 32 MiB; the 429
# gate counts queued items, not queued payloads
# ---------------------------------------------------------------------------


def _obs_many(prefix: str, n: int, *, body: str | None = None) -> list[Observation]:
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return [
        Observation(
            project_id="p1",
            trace_id="t1",
            observation_id=f"{prefix}{i}",
            name="x",
            type="SPAN",
            start_time=now,
            ingested_at=now,
            input=body,
        )
        for i in range(n)
    ]


IngestBufferLike = MemoryBuffer | RedisBuffer


def _drain_batches(buf: IngestBufferLike) -> list[list[Observation]]:
    batches: list[list[Observation]] = []
    while True:
        o, _ = buf.drain(timeout=0.05)
        buf.commit()
        if not o:
            return batches
        batches.append(o)


def test_memory_buffer_batch_never_exceeds_count_cap() -> None:
    buf = MemoryBuffer(capacity=1_000_000)
    buf.put(_obs_many("a", 25_000), [])
    buf.put(_obs_many("b", 25_000), [])
    batches = _drain_batches(buf)
    assert all(len(b) <= 10_000 for b in batches)
    got = [o.observation_id for b in batches for o in b]
    assert got == [f"a{i}" for i in range(25_000)] + [f"b{i}" for i in range(25_000)]


def test_memory_buffer_batch_never_exceeds_byte_cap() -> None:
    buf = MemoryBuffer(capacity=1_000_000)
    body = "x" * 39_000
    for j in range(12):
        buf.put(_obs_many(f"p{j}-", 100, body=body), [])
    batches = _drain_batches(buf)
    assert len(batches) > 1
    for b in batches:
        size = len(msgspec.msgpack.encode(_Batch(observations=b, scores=[])))
        assert size <= 32 * 1024 * 1024
    assert sum(len(b) for b in batches) == 1200


def test_memory_buffer_near_full_counts_items() -> None:
    big = MemoryBuffer(capacity=100_000)
    for j in range(4):
        big.put(_obs_many(f"b{j}-", 30_000), [])
    assert big.near_full() is True

    small = MemoryBuffer(capacity=100_000)
    for i in range(625):
        small.put([_obs(i)], [])
    assert small.near_full() is False
    _drain_batches(big)
    assert big.near_full() is False


def test_redis_buffer_batch_caps_and_pending_carry(redis_url: str) -> None:
    buf = RedisBuffer(redis_url)
    buf.put(_obs_many("a", 6_000), [])
    buf.put(_obs_many("b", 6_000), [])
    buf.put(_obs_many("c", 25_000), [])
    batches = _drain_batches(buf)
    assert all(len(b) <= 10_000 for b in batches)
    got = [o.observation_id for b in batches for o in b]
    assert got == (
        [f"a{i}" for i in range(6_000)]
        + [f"b{i}" for i in range(6_000)]
        + [f"c{i}" for i in range(25_000)]
    )
    assert int(buf._client.xlen(buf._stream)) == 0  # pyright: ignore[reportPrivateUsage]


# ---------------------------------------------------------------------------
# §7.1-§7.2 — Redis consumers never share a pending list; poison entries DLQ
# ---------------------------------------------------------------------------


def test_redis_replicas_do_not_redeliver_each_others_pending(redis_url: str) -> None:
    # Two ingest replicas / Granian workers built the production way.
    a = make_buffer(redis_url)
    b = make_buffer(redis_url)
    assert isinstance(a, RedisBuffer) and isinstance(b, RedisBuffer)
    assert a._consumer != b._consumer  # pyright: ignore[reportPrivateUsage]

    a.put([_obs(i) for i in range(3)], [])
    # A has read the entry but not yet acked it (in flight).
    got = a._read_one(">", None)  # pyright: ignore[reportPrivateUsage]
    assert got is not None
    obs, _ = b.drain(timeout=0.05)
    b.commit()
    assert obs == []

    # A's over-cap leftover stays with A, not B.
    a.put(_obs_many("x", 6_000), [])
    a.put(_obs_many("y", 6_000), [])
    first, _ = a.drain(timeout=0.05)
    a.commit()
    ids = {o.observation_id for o in first}
    assert {"o0", "o1", "o2"} <= ids and "y0" not in ids
    obs, _ = b.drain(timeout=0.05)
    b.commit()
    assert obs == []
    rest, _ = a.drain(timeout=0.05)
    a.commit()
    assert [o.observation_id for o in rest] == [f"y{i}" for i in range(6_000)]


def test_redis_dead_consumer_pending_is_reclaimed(
    redis_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hfao.ingest.buffer as buffer_mod

    dead = RedisBuffer(redis_url)
    dead.put([_obs("orphan")], [])
    assert dead._read_one(">", None) is not None  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(buffer_mod, "_CLAIM_MIN_IDLE_MS", 0)
    live = RedisBuffer(redis_url)
    obs, _ = live.drain(timeout=0.05)
    live.commit()
    assert [o.observation_id for o in obs] == ["oorphan"]


def test_redis_undecodable_entry_is_dead_lettered_not_retried(redis_url: str) -> None:
    buf = RedisBuffer(redis_url)
    buf._client.xadd(buf._stream, {"payload": b"\xc1not-msgpack"})  # pyright: ignore[reportPrivateUsage]
    buf.put([_obs(1)], [])
    obs, _ = buf.drain(timeout=0.05)
    buf.commit()
    assert [o.observation_id for o in obs] == ["o1"]
    assert buf.dlq_size == 1
    buf.put([_obs(2)], [])
    obs, _ = buf.drain(timeout=0.05)
    buf.commit()
    assert [o.observation_id for o in obs] == ["o2"]
    assert int(buf._client.xlen(buf._stream)) == 0  # pyright: ignore[reportPrivateUsage]


# ---------------------------------------------------------------------------
# §7.2 — a drained Redis batch stays pending until the writer has persisted
# it, so a writer that dies mid-flush does not lose accepted spans
# ---------------------------------------------------------------------------


def test_redis_buffer_crash_before_flush_is_reclaimed(
    redis_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hfao.ingest.buffer as buffer_mod

    a = RedisBuffer(redis_url, consumer="crashy")
    a.put([_obs(i) for i in range(5)], [])
    obs, _ = a.drain(timeout=0.1)
    assert len(obs) == 5
    # The writer dies here: no flush, no commit.
    monkeypatch.setattr(buffer_mod, "_CLAIM_MIN_IDLE_MS", 0)
    b = RedisBuffer(redis_url, consumer="survivor")
    rec, _ = b.drain(timeout=0.1)
    assert sorted(o.observation_id for o in rec) == [f"o{i}" for i in range(5)]
    b.commit()
    assert int(b._client.xlen(b._stream)) == 0  # pyright: ignore[reportPrivateUsage]
    c, _ = b.drain(timeout=0.05)
    assert c == []


def test_writer_commits_redis_batch_only_after_flush(
    redis_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hfao.ingest.server as server_mod

    class _FailingDlqBuffer(RedisBuffer):
        def put_dlq(
            self, observations: Iterable[Observation], scores: Iterable[Score]
        ) -> None:
            raise ConnectionError("dlq down")

    monkeypatch.setattr(server_mod.time, "sleep", lambda _s: None)
    buf = _FailingDlqBuffer(redis_url, consumer="w")
    buf.put([_obs(1)], [])
    writer = IngestWriter(
        backend=cast(StorageBackend, _RecordingBackend(fail=True)), buffer=buf
    )
    obs, scs = buf.drain(timeout=0.1)
    with pytest.raises(ConnectionError):
        writer._flush(obs, scs)  # pyright: ignore[reportPrivateUsage]
    # Neither persisted nor dead-lettered: the entry must still be pending
    # and is redelivered by the next drain (at-least-once).
    again, _ = buf.drain(timeout=0.1)
    assert [o.observation_id for o in again] == ["o1"]


def test_writer_loop_commits_after_successful_flush(redis_url: str) -> None:
    backend = _RecordingBackend()
    buf = RedisBuffer(redis_url, consumer="loop")
    writer = IngestWriter(backend=cast(StorageBackend, backend), buffer=buf)
    writer.start()
    try:
        buf.put([_obs(i) for i in range(3)], [])
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and len(backend.written) < 3:
            time.sleep(0.02)
    finally:
        writer.stop()
    assert len(backend.written) == 3
    assert int(buf._client.xlen(buf._stream)) == 0  # pyright: ignore[reportPrivateUsage]
    pending: Any = buf._client.xpending(buf._stream, buf._group)  # pyright: ignore[reportPrivateUsage]
    assert int(pending["pending"]) == 0


# ---- values no backend column can hold (§4.2, §7.2) -------------------------


@pytest.mark.parametrize(
    ("attributes", "start_offset_s"),
    [
        ({"gen_ai.usage.input_tokens": 2**31}, 0),
        ({"gen_ai.usage.input_tokens": "1" + "0" * 30}, 0),
        ({"gen_ai.usage.input_tokens": 2**31 - 1, "gen_ai.usage.output_tokens": 9}, 0),
        ({"hfao.prompt.version": 2**40}, 0),
        ({"hfao.prompt.version": "9" * 30}, 0),
        ({}, 40 * 86_400),
        ({}, -5),
        ({"metadata": '{"k\\ud800": "\\ud800"}'}, 0),
        ({"openinference.span.kind": "LLM", "llm.invocation_parameters": '{"a": "\\ud800"}'}, 0),
    ],
)
def test_unstorable_values_do_not_sink_the_batch(
    attributes: dict[str, object], start_offset_s: int
) -> None:
    """One odd span used to 500 the request, or dead-letter every span with it."""
    end = datetime(2026, 1, 15, tzinfo=timezone.utc)
    odd = Span(
        trace_id="t",
        span_id="odd",
        name="chat",
        start_time=end - timedelta(seconds=start_offset_s),
        end_time=end,
        attributes={"gen_ai.operation.name": "chat", **attributes},
    )
    good = Span(trace_id="t", span_id="good", name="x", start_time=end, end_time=end)
    buffer = MemoryBuffer()
    buffer.put([*normalize_mod.normalize(odd), *normalize_mod.normalize(good)], [])
    observations, _ = buffer.drain(timeout=0.1)
    backend = DuckDBBackend(":memory:")
    backend.init_schema()
    try:
        backend.write_events(observations)
        stored = {o.observation_id: o for o in backend.get_trace("default", "t")}
    finally:
        backend.close()
    assert set(stored) == {"odd", "good"}
    if start_offset_s:
        assert stored["odd"].duration_ms is None


def test_openinference_messages_keep_tool_calls_and_text_parts() -> None:
    """§5.3: ``message.{role,content,tool_calls}`` is reconstructed."""
    call = "message.tool_calls.0.tool_call"
    now = datetime(2026, 1, 15, tzinfo=timezone.utc)
    attributes: dict[str, Any] = {
        "openinference.span.kind": "LLM",
        "llm.input_messages.0.message.role": "assistant",
        f"llm.input_messages.0.{call}.id": "c1",
        f"llm.input_messages.0.{call}.function.name": "weather",
        f"llm.input_messages.0.{call}.function.arguments": '{"to": "bob@example.com"}',
        "llm.input_messages.1.message.role": "user",
        "llm.input_messages.1.message.contents.0.message_content.text": "look",
        "llm.input_messages.1.message.contents.1.message_content.type": "image",
        "llm.input_messages.1.message.contents.2.message_content.text": "here",
        "llm.output_messages.0.message.role": "assistant",
        f"llm.output_messages.0.{call}.function.name": "search",
    }
    span = Span(trace_id="t", span_id="s", name="llm", start_time=now, attributes=attributes)
    obs = Redactor().redact_observation(normalize(span)[0])
    assert json.loads(obs.input or "") == [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "function": {"name": "weather", "arguments": '{"to": "[REDACTED:email]"}'},
                }
            ],
        },
        {"role": "user", "content": "look\nhere"},
    ]
    assert json.loads(obs.output or "")[0]["tool_calls"][0]["function"]["name"] == "search"
    assert obs.tool_call_names == ["search"]  # calls made by this span only


def test_redaction_prefilter_never_changes_the_result() -> None:
    """The literal precheck is an optimisation: same output as scanning always."""
    import hfao.ingest.redact as redact_mod

    pieces = [
        "sk-ant-api03-" + "a" * 95, "sk-proj-" + "b" * 24, "AKIA" + "A1" * 8,
        "bob@example.com", "123-45-6789", "4111 1111 1111 1111", "4111111111111111",
        "+14155551212", "10.0.0.12", "plain text", "a-b", "x@y", "1.2", "+", "",
    ]  # fmt: skip
    texts = [*pieces, *(f"{a} {b}" for a in pieces for b in pieces)]
    kinds = {k for k, _ in redact_mod._PATTERNS}  # pyright: ignore[reportPrivateUsage]
    for hash_only in (False, True):
        redactor = Redactor(RedactionConfig(builtin_kinds=kinds, hash_only=hash_only))
        fast = [redactor.redact_text(t) for t in texts]
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(redact_mod, "_REQUIRED_LITERAL", {})
            assert [redactor.redact_text(t) for t in texts] == fast


@pytest.mark.parametrize(
    "secret", ["123-45-6789", "4111 1111 1111 1111", "AKIA" + "A1" * 8, "bob@example.com"]
)
def test_redaction_reads_json_bodies_through_their_escapes(secret: str) -> None:
    """§6.5 is always on: a newline before a secret became ``\\n`` in the JSON
    body, which hid the word boundary, or cost an e-mail half of the escape."""
    msg = "llm.output_messages.0.message"
    now = datetime(2026, 1, 15, tzinfo=timezone.utc)
    client_json = json.dumps({"q": f"é\n{secret}", "args": json.dumps({"to": f"\t{secret}"})})
    attributes: dict[str, Any] = {
        "openinference.span.kind": "LLM",
        "input.value": client_json,
        f"{msg}.contents.0.message_content.text": "see:",
        f"{msg}.contents.1.message_content.text": secret,
        f"{msg}.tool_calls.0.tool_call.function.name": "note",
        f"{msg}.tool_calls.0.tool_call.function.arguments": f"note:\n{secret}",
    }
    span = Span(trace_id="t", span_id="s", name="llm", start_time=now, attributes=attributes)
    obs = Redactor().redact_observation(normalize(span)[0])
    for body in (obs.input, obs.output):
        assert body is not None and secret not in body
        assert "[REDACTED:" in body
    assert json.loads(obs.output or "")[0]["content"].startswith("see:\n[REDACTED:")
    given = json.loads(obs.input or "")
    assert given["q"].startswith("é\n[REDACTED:")
    assert json.loads(given["args"])["to"].startswith("\t[REDACTED:")


def test_json_redaction_edge_cases() -> None:
    r = Redactor()
    untouched = '{ "a": 1.0,  "b": "line\\nbreak", "c": NaN }'
    assert r.redact_text(untouched) == untouched  # formatting survives
    assert json.loads(r.redact_text('{"card": 4111111111111111}')) == {"card": "[REDACTED:cc]"}
    # A repeated key hides its first value from the parsed document.
    assert "bob@" not in r.redact_text('{"a": "\\nbob@example.com", "a": "\\nx"}')
    # Not JSON after all, too deep, or an over-long integer: raw sweep.
    for text in (
        '{"a": bob@example.com',
        "[" * 100_000 + "bob@example.com",
        '["bob@example.com", ' + "9" * 5000 + "]",
    ):
        assert "bob@" not in r.redact_text(text)
    # An escaped lone surrogate must stay encodable.
    r.redact_text('["\\ud800", "\\nbob@example.com"]').encode()


@pytest.mark.parametrize(
    "extra",
    [
        {"llm.input_messages.².message.role": "user"},
        {"llm.input_messages.0.message.contents.².message_content.text": "x"},
        {"llm.output_messages.².message.tool_calls.².tool_call.function.name": "x"},
        {"llm.input_messages." + "9" * 5000 + ".message.role": "user"},
        {"metadata": '{"a": ' + "9" * 5000 + "}"},
        {"llm.invocation_parameters": '{"a": ' + "9" * 5000 + "}"},
        {"metadata": "[" * 100_000},
    ],
)
def test_malformed_openinference_attribute_does_not_cost_the_span(extra: dict[str, Any]) -> None:
    now = datetime(2026, 1, 15, tzinfo=timezone.utc)
    attrs = {"openinference.span.kind": "LLM", "input.value": "hi", **extra}
    span = Span(trace_id="t", span_id="s", name="llm", start_time=now, attributes=attrs)
    assert normalize(span)[0].input == "hi"


def test_malformed_score_source_falls_back() -> None:
    now = datetime(2026, 1, 15, tzinfo=timezone.utc)
    event = SpanEvent(
        name="gen_ai.evaluation.result",
        timestamp=now,
        attributes={
            "gen_ai.evaluation.name": "q",
            "gen_ai.evaluation.score.value": 1.0,
            "hfao.score.source": ["HUMAN"],
        },
    )
    span = Span(trace_id="t", span_id="s", name="e", start_time=now, events=[event])
    assert [s.source for s in normalize_scores(span)] == ["LLM_JUDGE"]


def test_every_member_of_a_gzip_body_is_read() -> None:
    """RFC 1952: a gzip body is a series of members. Later ones were dropped
    and acknowledged with 200."""

    from hfao.ingest.server import _read_body  # pyright: ignore[reportPrivateUsage]
    from starlette.requests import Request

    def _read(body: bytes, limit: int = 100) -> Any:
        async def receive() -> dict[str, Any]:
            return {"type": "http.request", "body": body, "more_body": False}

        scope = {"type": "http", "headers": [(b"content-encoding", b"gzip")]}
        return asyncio.run(_read_body(Request(scope, receive), limit))

    two = gzip.compress(b"one") + gzip.compress(b"two")
    assert _read(two) == b"onetwo"
    assert _read(two, limit=5).status_code == 413  # the limit spans members
    assert _read(gzip.compress(b"one") + b"junk").status_code == 400
    assert _read(two[:-3]).status_code == 400


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("LLM", "GENERATION"),
        ("CHAIN", "SPAN"),
        ("RETRIEVER", "RETRIEVAL"),
        ("RERANKER", "RETRIEVAL"),
        ("EMBEDDING", "EMBEDDING"),
        ("AGENT", "AGENT"),
        ("TOOL", "TOOL"),
        ("GUARDRAIL", "GUARDRAIL"),
        ("EVALUATOR", "EVAL"),
    ],
)
def test_openinference_span_kinds(kind: str, expected: str) -> None:
    """The whole §5.3 span-kind table."""
    now = datetime(2026, 1, 15, tzinfo=timezone.utc)
    attrs = {"openinference.span.kind": kind}
    span = Span(trace_id="t", span_id="s", name="x", start_time=now, attributes=attrs)
    assert normalize(span)[0].type == expected
