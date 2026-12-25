"""Defects found reviewing the merged §16 ingest resolutions (Q-23, Q-44, Q-46)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from typing import Any

import hfao.ingest.buffer as buffer_mod
import hfao.ingest.messages as messages_mod
import hfao.ingest.server as server_mod
import msgspec
import pytest
from hfao.config import HFAOConfig
from hfao.ingest.body_offload import BodyOffloader, LocalBodyStore
from hfao.ingest.buffer import (
    IngestBuffer,
    MemoryBuffer,
    RedisBuffer,
    file_dead_letters,
    replay_dead_letter,
)
from hfao.ingest.flush import is_connection_error
from hfao.ingest.messages import MessageEvent, MessageMerger
from hfao.ingest.redact import Redactor
from hfao.ingest.server import IngestWriter, create_app, store_batch
from hfao.schema.events import Observation
from hfao.storage import StorageBackend
from hfao.storage.duckdb_backend import DuckDBBackend
from opentelemetry.proto.collector.logs.v1 import logs_service_pb2
from opentelemetry.proto.collector.trace.v1 import trace_service_pb2
from starlette.testclient import TestClient

_TWO_THREADS = """
import random, string, sys, threading
from hfao.ingest.body_offload import LocalBodyStore

store = LocalBodyStore(sys.argv[1])
bodies = ["".join(random.choices(string.ascii_letters, k=200_000)) for _ in range(4)]
wrong = []

def work(n):
    for i in range(150):
        body = bodies[(n + i) % 4]
        uri = store.put(
            project_id="p", trace_id="t", observation_id=f"{n}-{i}", field="input", body=body
        )
        if store.get(uri) != body:
            wrong.append(uri)

threads = [threading.Thread(target=work, args=(n,)) for n in range(2)]
[t.start() for t in threads]
[t.join() for t in threads]
print("wrong", len(wrong))
"""

_T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _obs(i: int | str, *, project: str = "p", **fields: Any) -> Observation:
    defaults: dict[str, Any] = {
        "trace_id": "t1",
        "name": "chat",
        "type": "GENERATION",
        "start_time": _T0,
        "ingested_at": _T0,
    }
    return Observation(project_id=project, observation_id=f"o{i}", **{**defaults, **fields})


# --------------------------------------------------------------------------
# §6.6 — the body store under concurrency
# --------------------------------------------------------------------------


def test_two_threads_can_share_one_body_store(tmp_path: Path) -> None:
    """In a process of its own: a shared codec kills the interpreter."""
    r = subprocess.run(
        [sys.executable, "-c", _TWO_THREADS, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert (r.returncode, r.stdout.strip()) == (0, "wrong 0"), r.stderr[-2000:]


def test_a_body_can_be_read_while_another_worker_rewrites_it(tmp_path: Path) -> None:
    writer, reader = LocalBodyStore(tmp_path), LocalBodyStore(tmp_path)
    bodies = ["a" * 200_000, "b" * 200_000]

    def put(body: str) -> str:
        return writer.put(
            project_id="p", trace_id="t", observation_id="o", field="input", body=body
        )

    uri = put(bodies[0])
    stop = threading.Event()

    def rewrite() -> None:
        while not stop.is_set():
            put(bodies[1])
            put(bodies[0])

    thread = threading.Thread(target=rewrite)
    thread.start()
    try:
        for _ in range(1000):
            assert reader.get(uri) in bodies
    finally:
        stop.set()
        thread.join()
    assert [p.name for p in (tmp_path / "p" / "t").iterdir()] == ["o.input.json.zst"]


# --------------------------------------------------------------------------
# §6.5, Q-46 — card numbers beside other digits
# --------------------------------------------------------------------------

_CC = "[REDACTED:cc]"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("card 4111 1111 1111 1111 12/27 123", f"card {_CC} 12/27 123"),
        ("4111111111111111 1", f"{_CC} 1"),
        ("2 4111 1111 1111 1111", f"2 {_CC}"),
        ("4111-1111-1111-1111-12", f"{_CC}-12"),
        ("12 34 56 4111 1111 1111 1111", f"12 34 56 {_CC}"),
        ('{"content":"4111 1111 1111 1111 12/27"}', f'{{"content": "{_CC} 12/27"}}'),
        ("4111 1111 1111 1111 5500 0000 0000 0004", f"{_CC} {_CC}"),
        ("3782 822463 10005 10.1.2.3", f"{_CC} 10.1.2.3"),
        # Still not cards: a bad checksum, and small numbers in a row.
        ("order 4111 1111 1111 1112 12", "order 4111 1111 1111 1112 12"),
        ("41 11 11 11 11 11 11 11 12", "41 11 11 11 11 11 11 11 12"),
        ("4" * 40, "4" * 40),
    ],
)
def test_card_numbers_beside_other_digits_are_redacted(text: str, expected: str) -> None:
    assert Redactor().redact_text(text) == expected


# --------------------------------------------------------------------------
# §7.2, Q-44 — dead letters
# --------------------------------------------------------------------------


def test_an_overloaded_clickhouse_is_not_sent_every_row_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dsn = os.environ.get("HFAO_TEST_CLICKHOUSE_DSN")
    if not dsn:
        pytest.skip("HFAO_TEST_CLICKHOUSE_DSN not set")
    import clickhouse_connect
    from hfao.storage.clickhouse_backend import ClickHouseBackend

    monkeypatch.setattr(server_mod, "_RETRY_DELAYS_S", (0.0, 0.0, 0.0))
    db = f"revb_{uuid.uuid4().hex[:8]}"
    admin: Any = clickhouse_connect.get_client(dsn=dsn.rsplit("/", 1)[0] + "/default")
    admin.command(f"CREATE DATABASE {db}")
    try:
        ch = ClickHouseBackend(dsn.rsplit("/", 1)[0] + f"/{db}")
        ch.init_schema()
        admin.command(f"SYSTEM STOP MERGES {db}.events")
        admin.command(
            f"ALTER TABLE {db}.events MODIFY SETTING "
            "parts_to_throw_insert = 1, parts_to_delay_insert = 0"
        )
        ch.write_events([_obs("first")])
        calls = 0
        real = ch.write_events

        def counted(events: list[Observation]) -> int:
            nonlocal calls
            calls += 1
            return real(events)

        monkeypatch.setattr(ch, "write_events", counted)
        buf = MemoryBuffer()
        writer = IngestWriter(backend=ch, buffer=buf)
        writer._flush([_obs(i) for i in range(50)], [])  # pyright: ignore[reportPrivateUsage]
        assert (calls, buf.dlq_size) == (4, 50)
        ch.close()
    finally:
        admin.command(f"DROP DATABASE {db}")
        admin.close()


@pytest.mark.parametrize(
    ("message", "unavailable"),
    [
        ("Code: 252. DB::Exception: Too many parts", True),
        ("Code: 241. DB::Exception: Memory limit (total) exceeded", True),
        ("Code: 241. DB::Exception: Memory limit (for query) exceeded", False),
        ("Code: 27. DB::Exception: Cannot parse input", False),
    ],
)
def test_server_state_errors_are_told_from_row_errors(message: str, unavailable: bool) -> None:
    from clickhouse_connect.driver.exceptions import DatabaseError

    assert is_connection_error(DatabaseError(message)) is unavailable


def test_two_replays_at_once_do_not_trip_over_each_other(tmp_path: Path) -> None:
    buf = MemoryBuffer(dlq_dir=tmp_path)
    for i in range(3):
        buf.put_dlq([_obs(i)], [])
    files = sorted(tmp_path.glob("*.msgpack"))
    ours = file_dead_letters(tmp_path)
    first = next(ours)
    files[0].unlink()  # the other replay finished this one after we read it,
    files[1].unlink()  # and this one before
    assert replay_dead_letter(first, lambda rows: ([], [], [])) == (1, 0)
    assert [letter.name for letter in ours] == [str(files[2])]


def test_stopping_the_writer_parks_batches_there_is_no_time_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server_mod, "_STOP_DRAIN_DEADLINE_S", 0.5)
    monkeypatch.setattr(buffer_mod, "_BATCH_MAX_SIZE", 1)
    db = DuckDBBackend(":memory:")
    db.init_schema()
    real = db.write_events

    def slow(events: list[Observation]) -> int:
        time.sleep(0.1)
        return real(events)

    monkeypatch.setattr(db, "write_events", slow)
    buf = MemoryBuffer(dlq_dir=tmp_path)
    for i in range(30):
        buf.put([_obs(i)], [])
    writer = IngestWriter(backend=db, buffer=buf)
    writer.start()
    writer.stop()
    stored = len(db.get_trace("p", "t1"))
    assert stored and buf.dlq_size
    assert stored + buf.dlq_size == 30


# --------------------------------------------------------------------------
# Q-23 — merging message log records
# --------------------------------------------------------------------------

_TRACE = "5b8efff798038103d269b633813fc60c"
_SPAN = "eee19b7ec3c1b174"
_NS = 1_700_000_000_000_000_000
_PB = {"content-type": "application/x-protobuf"}


def _traces(project: str, **attrs: str) -> bytes:
    req = trace_service_pb2.ExportTraceServiceRequest()
    rs = req.resource_spans.add()
    rs.resource.attributes.add(key="hfao.project_id").value.string_value = project
    sp = rs.scope_spans.add().spans.add(
        trace_id=bytes.fromhex(_TRACE),
        span_id=bytes.fromhex(_SPAN),
        name="chat",
        start_time_unix_nano=_NS,
        end_time_unix_nano=_NS + 5_000_000,
    )
    for k, v in {"gen_ai.operation.name": "chat", **attrs}.items():
        sp.attributes.add(key=k).value.string_value = v
    return req.SerializeToString()


def _logs(project: str, *contents: str, event: str = "gen_ai.user.message") -> bytes:
    req = logs_service_pb2.ExportLogsServiceRequest()
    rl = req.resource_logs.add()
    rl.resource.attributes.add(key="hfao.project_id").value.string_value = project
    sl = rl.scope_logs.add()
    for i, text in enumerate(contents):
        lr = sl.log_records.add(
            event_name=event,
            time_unix_nano=_NS + i,
            trace_id=bytes.fromhex(_TRACE),
            span_id=bytes.fromhex(_SPAN),
        )
        lr.body.string_value = text
    return req.SerializeToString()


def _message(project: str, trace: str, text: str = "hi", *, second: int = 0) -> MessageEvent:
    return MessageEvent(
        project_id=project,
        trace_id=trace,
        observation_id="o1",
        name="gen_ai.user.message",
        timestamp=_T0 + timedelta(seconds=second),
        message=json.dumps({"role": "user", "content": text}),
    )


def _wait(check: Callable[[], Any], timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, "condition not reached in time"
        time.sleep(0.02)


class _Stack:
    """The ingest app with its writer, on one backend and buffer."""

    def __init__(self, backend: StorageBackend, buffer: IngestBuffer, tmp_path: Path) -> None:
        self.backend = backend
        self.store = LocalBodyStore(tmp_path / "bodies")
        self.offloader = BodyOffloader(self.store, threshold_bytes=2_000)
        self.writer = IngestWriter(backend=backend, buffer=buffer)
        cfg = HFAOConfig(control_plane_dsn=f"sqlite:///{tmp_path / 'control.db'}")
        self.client = TestClient(
            create_app(
                backend=backend,
                buffer=buffer,
                config=cfg,
                body_offloader=self.offloader,
                on_shutdown=self.writer.stop,
            )
        )

    def __enter__(self) -> _Stack:
        self.client.__enter__()
        return self

    def __exit__(self, *exc: object) -> None:
        self.client.__exit__(None, None, None)

    def post(self, path: str, body: bytes) -> int:
        return self.client.post(path, content=body, headers=_PB).status_code

    def row(self, project: str) -> Observation | None:
        rows = self.backend.get_trace(project, _TRACE)
        return rows[0] if rows else None

    def contents(self, project: str, field: str = "input") -> list[Any]:
        obs = self.row(project)
        if obs is None:
            return []
        ref = getattr(obs, f"{field}_ref")
        text = getattr(obs, field) or (self.store.get(ref) if ref else "[]")
        return [m.get("content") for m in json.loads(text)]


@pytest.fixture(params=["duckdb", "clickhouse"])
def backend(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[StorageBackend]:
    b: StorageBackend
    if request.param == "duckdb":
        b = DuckDBBackend(tmp_path / "hfao.duckdb")
    else:
        dsn = os.environ.get("HFAO_TEST_CLICKHOUSE_DSN")
        if not dsn:
            pytest.skip("HFAO_TEST_CLICKHOUSE_DSN not set")
        from hfao.storage.clickhouse_backend import ClickHouseBackend

        b = ClickHouseBackend(dsn)
    b.init_schema()
    yield b
    b.close()


@pytest.fixture
def workers(project: str) -> Iterator[tuple[str, dict[str, str], Any]]:
    """URL, streams of this test's own (others may use the database) and client."""
    url = os.environ.get("HFAO_TEST_REDIS_URL")
    if not url:
        pytest.skip("HFAO_TEST_REDIS_URL not set")
    import redis

    client: Any = redis.Redis.from_url(url)
    streams = {k: f"{project}:{k}" for k in ("stream", "message_stream", "dlq_stream")}
    yield url, streams, client
    client.delete(*streams.values())
    client.close()


@pytest.fixture
def project() -> str:
    return f"prj-{uuid.uuid4().hex[:12]}"


@pytest.fixture
def quick(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(messages_mod, "_POLL_S", 0.02)
    monkeypatch.setattr(messages_mod, "_RETRY_DELAYS_S", (0.05,) * 200)
    monkeypatch.setattr(server_mod, "_BATCH_MAX_AGE_S", 0.1)


def test_a_slow_merge_does_not_undo_that_of_another_worker(
    workers: tuple[str, dict[str, str], Any],
    tmp_path: Path,
    project: str,
    quick: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The write takes longer than the other worker needs to confirm its own."""
    url, streams, client = workers
    db = DuckDBBackend(":memory:")
    db.init_schema()
    real = db.write_events

    def slow(events: list[Observation]) -> int:
        time.sleep(0.3)
        return real(events)

    with (
        _Stack(db, RedisBuffer(url, **streams), tmp_path) as a,
        _Stack(db, RedisBuffer(url, **streams), tmp_path) as b,
    ):
        real([_obs("x", project=project, trace_id=_TRACE)])
        monkeypatch.setattr(db, "write_events", slow)
        a.writer.start()
        a.post("/v1/traces", _traces(project))
        _wait(lambda: len(db.get_trace(project, _TRACE)) == 2)
        expected = [f"m{i}" for i in range(8)]
        a_and_b = (a, b)
        for i, text in enumerate(expected):
            req = logs_service_pb2.ExportLogsServiceRequest.FromString(_logs(project, text))
            req.resource_logs[0].scope_logs[0].log_records[0].time_unix_nano = _NS + i
            assert a_and_b[i % 2].post("/v1/logs", req.SerializeToString()) == 200
            time.sleep(0.12)

        def merged() -> list[str]:
            [row] = db.get_observations([(project, _TRACE, _SPAN)])
            return [m["content"] for m in json.loads(row.input or "[]")]

        _wait(lambda: client.xlen(streams["message_stream"]) == 0, timeout=30)
        assert merged() == expected
    db.close()


def test_redis_merge_lock_shuts_out_other_workers_and_the_cli(
    workers: tuple[str, dict[str, str], Any],
) -> None:
    url, streams, _ = workers
    a, b = RedisBuffer(url, **streams), RedisBuffer(url, **streams)
    other = partial(buffer_mod.redis_merge_lock, url, stream=streams["message_stream"])
    inside = 0
    most = 0

    def work(lock: Callable[[], Any]) -> None:
        nonlocal inside, most
        for _ in range(20):
            with lock():
                inside += 1
                most = max(most, inside)
                time.sleep(0.001)
                inside -= 1

    locks = [a.merge_lock, b.merge_lock, other]
    threads = [threading.Thread(target=work, args=(lock,)) for lock in locks]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert (inside, most) == (0, 1)


def test_shutdown_with_a_message_backlog_loses_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(messages_mod, "MERGE_GROUP", 5, raising=False)
    db = DuckDBBackend(":memory:")
    db.init_schema()
    db.write_events([_obs(1, trace_id=f"t{i}") for i in range(200)])
    for name in ("get_observations", "get_trace"):
        real = getattr(db, name, None)

        def slow(*args: Any, _real: Any = real, **kwargs: Any) -> Any:
            time.sleep(0.05)
            return _real(*args, **kwargs)

        monkeypatch.setattr(db, name, slow, raising=False)
    buf = MemoryBuffer(dlq_dir=tmp_path / "dead-letter")
    buf.put_messages([_message("p", f"t{i}") for i in range(200)])
    merger = MessageMerger(
        db, buf, BodyOffloader(LocalBodyStore(tmp_path / "bodies"), threshold_bytes=65_536)
    )
    merger.start()
    merger.stop(timeout=1.5)
    monkeypatch.undo()
    merged = {o.trace_id for i in range(200) for o in db.get_trace("p", f"t{i}") if o.input}
    dead = {
        m["trace_id"]
        for p in (tmp_path / "dead-letter").glob("*.msgpack")
        for m in msgspec.msgpack.decode(p.read_bytes())["messages"]
    }
    assert merged and dead
    assert merged | dead == {f"t{i}" for i in range(200)}


@pytest.mark.parametrize("size", [10, 5_000])
def test_a_span_sent_again_keeps_its_merged_messages(
    backend: StorageBackend, tmp_path: Path, project: str, quick: None, size: int
) -> None:
    text = "x" * size  # inline, or offloaded
    with _Stack(backend, MemoryBuffer(), tmp_path) as s:
        s.writer.start()
        s.post("/v1/traces", _traces(project))
        s.post("/v1/logs", _logs(project, text))
        s.post("/v1/logs", _logs(project, "bye", event="gen_ai.choice"))
        _wait(lambda: s.contents(project) == [text] and s.contents(project, "output") == ["bye"])
        time.sleep(0.3)  # confirmed and forgotten
        s.post("/v1/traces", _traces(project, **{"gen_ai.request.model": "second"}))
        _wait(lambda: (row := s.row(project)) is not None and row.model == "second")
        assert (s.contents(project), s.contents(project, "output")) == ([text], ["bye"])
        # What the newer copy carries itself still wins, field by field.
        own = json.dumps([{"role": "user", "content": "own"}])
        s.post("/v1/traces", _traces(project, **{"gen_ai.input.messages": own}))
        _wait(lambda: s.contents(project) == ["own"])
        assert s.contents(project, "output") == ["bye"]


def test_a_replayed_span_keeps_the_merged_messages(
    backend: StorageBackend, tmp_path: Path, project: str
) -> None:
    offloader = BodyOffloader(LocalBodyStore(tmp_path), threshold_bytes=65_536)
    v1 = _obs(1, project=project, event_version=16)
    backend.write_events([v1])
    none = store_batch(backend, offloader, ([], [], [_message(project, "t1")]))
    assert none == ([], [], [])
    v2 = msgspec.structs.replace(v1, event_version=32, model="second")
    assert store_batch(backend, offloader, ([v2], [], [])) == ([], [], [])
    [row] = backend.get_trace(project, "t1")
    assert row.model == "second"
    assert json.loads(row.input or "")[0]["content"] == "hi"


def test_a_merge_spares_the_body_of_a_copy_not_stored_yet(
    backend: StorageBackend, tmp_path: Path, project: str, quick: None
) -> None:
    own = json.dumps([{"role": "user", "content": "own " + "x" * 5_000}])
    buf = MemoryBuffer()
    with _Stack(backend, buf, tmp_path) as s:
        s.post("/v1/traces", _traces(project))
        backend.write_events(buf.drain(timeout=0.5)[0])
        # Received and offloaded, but the writer has not come to it.
        s.post("/v1/traces", _traces(project, **{"gen_ai.input.messages": own}))
        s.post("/v1/logs", _logs(project, "log " + "y" * 5_000))
        time.sleep(0.4)
        s.writer.start()
        _wait(lambda: s.contents(project) == [json.loads(own)[0]["content"]])
        _wait(lambda: not buf._messages_held)  # pyright: ignore[reportPrivateUsage]
        assert s.contents(project) == [json.loads(own)[0]["content"]]
        assert buf.dlq_size == 0


def test_messages_without_a_parent_do_not_hold_up_spans(
    tmp_path: Path, project: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = DuckDBBackend(":memory:")
    db.init_schema()
    buf = MemoryBuffer(capacity=10)
    s = _Stack(db, buf, tmp_path)  # not started: what is queued stays queued
    assert s.post("/v1/logs", _logs(project, *"12345678")) == 200
    assert s.post("/v1/logs", _logs(project, "9")) == 429
    assert s.post("/v1/traces", _traces(project)) == 200
    # Few but large messages reach a limit as well, and leave it again.
    big = MemoryBuffer()
    monkeypatch.setattr(buffer_mod, "_MESSAGES_MAX_BYTES", 10_000)
    big.put_messages([_message("p", "t", "x" * 9_000)])
    taken = big.take_messages()
    assert big.messages_near_full() and not big.near_full()
    big.ack_messages([token for token, _ in taken])
    assert not big.messages_near_full()


def test_messages_of_many_traces_are_merged_in_bulk(
    backend: StorageBackend, tmp_path: Path, project: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    n = messages_mod.MERGE_GROUP
    backend.write_events([_obs(1, project=project, trace_id=f"t{i}") for i in range(n)])
    calls = 0
    for name in ("get_observations", "get_trace", "write_events"):
        real = getattr(backend, name)

        def counted(*args: Any, _real: Any = real, **kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            return _real(*args, **kwargs)

        monkeypatch.setattr(backend, name, counted)
    offloader = BodyOffloader(LocalBodyStore(tmp_path), threshold_bytes=65_536)
    events = [_message(project, f"t{i}") for i in range(n)]
    assert messages_mod.store_messages(backend, offloader, events) == ["written"] * n
    assert messages_mod.store_messages(backend, offloader, events) == ["stored"] * n
    assert calls == 3


def test_get_observations_returns_the_latest_versions(
    backend: StorageBackend, project: str
) -> None:
    rows = [_obs(i, project=project, event_version=v) for i in range(3) for v in (3, 1, 2)]
    rows.append(_obs(0, project=project + "x", event_version=9))
    rows.append(_obs("\t'\n\\é", project=project))
    for row in rows:
        backend.write_events([row])
    keys = [(project, "t1", f"o{i}") for i in (0, 1, 1, 7)]
    got = backend.get_observations(keys, started=(_T0, _T0))
    assert sorted((o.project_id, o.observation_id, o.event_version) for o in got) == [
        (project, "o0", 3),
        (project, "o1", 3),
    ]
    assert len(backend.get_observations([(project, "t1", "o\t'\n\\é")])) == 1
    later = _T0 + timedelta(hours=1)
    assert backend.get_observations(keys, started=(later, later)) == []
    assert backend.get_observations([]) == []
