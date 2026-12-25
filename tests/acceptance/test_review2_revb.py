"""Defects found in the second review of the ingest plane (§7, §16 Q-23, Q-44)."""

from __future__ import annotations

import json
import os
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
import msgspec
import pytest
from hfao.ingest.body_offload import BodyOffloader, LocalBodyStore
from hfao.ingest.buffer import RedisBuffer
from hfao.ingest.messages import MessageEvent, MessageMerger, store_messages
from hfao.ingest.server import store_batch
from hfao.schema.events import Observation
from hfao.storage import StorageBackend
from hfao.storage.duckdb_backend import DuckDBBackend

_T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
_NONE_LEFT: tuple[list[Any], list[Any], list[Any]] = ([], [], [])


def _obs(project: str, i: int | str = 1, *, version: int = 16, **fields: Any) -> Observation:
    defaults: dict[str, Any] = {
        "trace_id": "t1",
        "name": "chat",
        "type": "GENERATION",
        "start_time": _T0,
        "ingested_at": _T0,
    }
    return Observation(
        project_id=project,
        observation_id=f"o{i}",
        event_version=version,
        **{**defaults, **fields},
    )


def _message(project: str, text: str = "hi", *, i: int = 1, second: int = 0) -> MessageEvent:
    return MessageEvent(
        project_id=project,
        trace_id="t1",
        observation_id=f"o{i}",
        name="gen_ai.user.message",
        timestamp=_T0 + timedelta(seconds=second),
        message=json.dumps({"role": "user", "content": text}),
    )


def _contents(obs: Observation, offloader: BodyOffloader | None = None) -> list[str]:
    text = obs.input
    if not text and obs.input_ref and offloader:
        text = offloader.load(obs.input_ref)
    return [m["content"] for m in json.loads(text or "[]")]


@pytest.fixture(params=["duckdb", "clickhouse"])
def backend(request: pytest.FixtureRequest) -> Iterator[StorageBackend]:
    b: StorageBackend
    if request.param == "duckdb":
        b = DuckDBBackend(":memory:")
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
def project() -> str:
    return f"prj-{uuid.uuid4().hex[:12]}"


@pytest.fixture
def offloader(tmp_path: Path) -> BodyOffloader:
    return BodyOffloader(LocalBodyStore(tmp_path / "bodies"), threshold_bytes=2_000)


@pytest.fixture
def workers(project: str) -> Iterator[tuple[Callable[[], RedisBuffer], dict[str, str], Any]]:
    """Makes a buffer per worker, on streams of this test's own."""
    url = os.environ.get("HFAO_TEST_REDIS_URL")
    if not url:
        pytest.skip("HFAO_TEST_REDIS_URL not set")
    import redis

    client: Any = redis.Redis.from_url(url)
    streams = {k: f"{project}:{k}" for k in ("stream", "message_stream", "dlq_stream")}
    yield partial(RedisBuffer, url, **streams), streams, client
    client.delete(*client.keys(f"{project}:*"))
    client.close()


# --------------------------------------------------------------------------
# §7.4, Q-23 — copies of a span that has merged messages
# --------------------------------------------------------------------------


@pytest.mark.parametrize("moved_ms", [1, 2_000, -2_000])
def test_a_span_sent_again_with_another_start_time_keeps_its_messages(
    backend: StorageBackend, offloader: BodyOffloader, project: str, moved_ms: int
) -> None:
    start = _T0 + timedelta(minutes=5)
    v1 = _obs(project, start_time=start)
    assert store_batch(backend, offloader, ([v1], [], [_message(project)])) == _NONE_LEFT
    v2 = _obs(
        project, version=32, model="second", start_time=start + timedelta(milliseconds=moved_ms)
    )
    assert store_batch(backend, offloader, ([v2], [], [])) == _NONE_LEFT
    [row] = backend.get_trace(project, "t1")
    assert (row.model, _contents(row)) == ("second", ["hi"])


def test_an_odd_start_time_in_a_batch_does_not_hide_the_stored_spans(
    backend: StorageBackend, offloader: BodyOffloader, project: str
) -> None:
    """2106 is where ClickHouse's hours wrap around, 2262 the end of int64 ns."""
    odd = [datetime(year, 4, 11, tzinfo=timezone.utc) for year in (1970, 2110, 2239, 2262)]
    v1 = [_obs(project, i, start_time=t) for i, t in enumerate([_T0, *odd])]
    messages = [_message(project, i=i) for i in range(len(v1))]
    assert store_batch(backend, offloader, (v1, [], messages)) == _NONE_LEFT
    v2 = [msgspec.structs.replace(o, event_version=32, model="second") for o in v1]
    assert store_batch(backend, offloader, (v2, [], [])) == _NONE_LEFT
    rows = backend.get_trace(project, "t1")
    assert [(r.model, _contents(r)) for r in rows] == [("second", ["hi"])] * len(v1)


def test_a_batch_delivered_twice_keeps_the_merged_messages(
    backend: StorageBackend, offloader: BodyOffloader, project: str
) -> None:
    """As after a crash, or a lost reply, between the write and its acknowledgement."""
    v1 = _obs(project)
    assert store_batch(backend, offloader, ([v1], [], [_message(project)])) == _NONE_LEFT
    v2 = _obs(project, version=32, model="second")
    for copy in (v2, v2, v1):
        assert store_batch(backend, offloader, ([copy], [], [])) == _NONE_LEFT
        [row] = backend.get_trace(project, "t1")
        assert (row.model, _contents(row)) == ("second", ["hi"])


# --------------------------------------------------------------------------
# §7.2 — the Redis buffer
# --------------------------------------------------------------------------


@pytest.mark.parametrize("restarted", ["redis", "redis and ingest"])
def test_what_arrives_after_redis_lost_its_data_is_read(
    workers: tuple[Callable[[], RedisBuffer], dict[str, str], Any], restarted: str
) -> None:
    worker, streams, client = workers
    buf = worker()
    client.delete(*streams.values())  # what a restart without persistence leaves
    buf.put([_obs("p")], [])
    buf.put_messages([_message("p")])
    if restarted == "redis and ingest":
        buf = worker()
    observations, _ = buf.drain(timeout=0.05)
    buf.commit()
    taken = buf.take_messages()
    buf.ack_messages([token for token, _ in taken])
    assert (len(observations), len(taken)) == (1, 1)
    assert [client.xlen(s) for s in streams.values()] == [0, 0, 0]


# --------------------------------------------------------------------------
# Q-23 — workers that merge into the same row
# --------------------------------------------------------------------------


def test_a_slow_write_keeps_the_merge_lock(
    workers: tuple[Callable[[], RedisBuffer], dict[str, str], Any],
    offloader: BodyOffloader,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(buffer_mod, "_MERGE_LOCK_LIFETIME_S", 0.4)
    worker, _, _ = workers
    a, b = worker(), worker()
    db = DuckDBBackend(":memory:")
    db.init_schema()
    db.write_events([_obs("p")])
    real = db.write_events
    writing = threading.Event()

    def slow(events: list[Observation]) -> int:
        if not writing.is_set():
            writing.set()
            time.sleep(1.2)
        return real(events)

    monkeypatch.setattr(db, "write_events", slow)
    of_a, of_b = [_message("p", "from a")], [_message("p", "from b", second=1)]
    thread = threading.Thread(target=store_messages, args=(db, offloader, of_a, a.merge_lock))
    thread.start()
    assert writing.wait(5)
    assert store_messages(db, offloader, of_b, b.merge_lock) == ["written"]
    thread.join()
    [row] = db.get_observations([("p", "t1", "o1")])
    assert _contents(row) == ["from a", "from b"]


@pytest.mark.parametrize("size", [10, 5_000])
def test_a_worker_that_lost_the_merge_lock_writes_nothing(
    workers: tuple[Callable[[], RedisBuffer], dict[str, str], Any],
    offloader: BodyOffloader,
    monkeypatch: pytest.MonkeyPatch,
    size: int,
) -> None:
    """As after a pause of the whole process; ``size`` is inline or offloaded."""
    worker, streams, client = workers
    a, b = worker(), worker()
    db = DuckDBBackend(":memory:")
    db.init_schema()
    db.write_events([_obs("p")])
    real = db.get_observations
    of_a, of_b = [_message("p", "a" * size)], [_message("p", "b" * size, second=1)]

    def paused(*args: Any, **kwargs: Any) -> list[Observation]:
        rows = real(*args, **kwargs)
        monkeypatch.setattr(db, "get_observations", real)
        client.delete(f"{streams['message_stream']}:lock")
        assert store_messages(db, offloader, of_b, b.merge_lock) == ["written"]
        return rows

    monkeypatch.setattr(db, "get_observations", paused)
    assert store_messages(db, offloader, of_a, a.merge_lock) == ["failed"]
    [row] = db.get_observations([("p", "t1", "o1")])
    assert _contents(row, offloader) == ["b" * size]
    assert store_messages(db, offloader, of_a, a.merge_lock) == ["written"]


def test_a_merge_never_replaces_a_body_received_meanwhile(
    offloader: BodyOffloader, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The newer copy of the span arrives just as the merged body is written."""
    db = DuckDBBackend(":memory:")
    db.init_schema()
    v1 = _obs("p")
    db.write_events([v1])
    assert store_messages(db, offloader, [_message("p", "x" * 5_000)]) == ["written"]
    own = json.dumps([{"role": "user", "content": "own" * 1_000}])
    received: list[Observation] = []
    real = os.replace

    def receive() -> None:
        copy = msgspec.structs.replace(v1, event_version=32, input=own)
        other = BodyOffloader(LocalBodyStore(tmp_path / "bodies"), threshold_bytes=2_000)
        received.append(other.offload(copy))

    handler = threading.Thread(target=receive)

    def replace(src: Any, dst: Any) -> None:
        if threading.current_thread() is not handler:
            handler.start()
            handler.join(0.3)  # locked out until the merge is done
        real(src, dst)

    monkeypatch.setattr(os, "replace", replace)
    store_messages(db, offloader, [_message("p", "y" * 5_000, second=1)])
    monkeypatch.undo()
    handler.join()
    assert store_batch(db, offloader, (received, [], [])) == _NONE_LEFT
    [row] = db.get_observations([("p", "t1", "o1")])
    assert offloader.load(row.input_ref or "") == own


def test_a_large_backlog_is_dead_lettered_in_parts(
    workers: tuple[Callable[[], RedisBuffer], dict[str, str], Any],
    offloader: BodyOffloader,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One value for all of it can exceed what Redis takes (512 MB)."""
    monkeypatch.setattr(messages_mod, "_POLL_S", 0.02)
    monkeypatch.setattr(messages_mod, "_RETRY_DELAYS_S", ())
    monkeypatch.setattr(messages_mod, "_DEAD_LETTER_MAX_BYTES", 100_000, raising=False)
    worker, streams, client = workers
    db = DuckDBBackend(":memory:")
    db.init_schema()
    buf = worker()
    buf.put_messages([_message("p", "x" * 30_000, second=i) for i in range(10)])
    merger = MessageMerger(db, buf, offloader)
    merger.start()
    deadline = time.monotonic() + 10
    while client.xlen(streams["message_stream"]) and time.monotonic() < deadline:
        time.sleep(0.02)
    merger.stop()
    letters = [fields[b"payload"] for _, fields in client.xrange(streams["dlq_stream"])]
    assert [len(msgspec.msgpack.decode(x)["messages"]) for x in letters] == [3, 3, 3, 1]


def test_few_but_large_messages_fill_the_redis_buffer(
    workers: tuple[Callable[[], RedisBuffer], dict[str, str], Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(buffer_mod, "_MESSAGES_MAX_BYTES", 1_000_000)
    monkeypatch.setattr(buffer_mod, "_MEASURE_INTERVAL_S", 0.05, raising=False)
    worker, _, _ = workers
    a, b = worker(), worker()
    assert not a.messages_near_full()
    a.put_messages([_message("p", "x" * 300_000)] * 3)
    assert a.messages_near_full()  # at once,
    time.sleep(0.1)
    assert a.messages_near_full() and b.messages_near_full()  # and for all workers
    assert not a.near_full()  # spans are still accepted
    taken = b.take_messages()
    assert b.messages_near_full()
    b.ack_messages([token for token, _ in taken])
    time.sleep(0.1)
    assert not a.messages_near_full() and not b.messages_near_full()


# --------------------------------------------------------------------------
# §6.6, §13 — one body file per project, trace and span
# --------------------------------------------------------------------------


def test_ids_that_look_alike_do_not_share_bodies(tmp_path: Path) -> None:
    store = LocalBodyStore(tmp_path)
    ids = ["org/app", "org_app", "org\\app", "org%2Fapp", "org..app", "", "_", ".", "..", "%"]

    def put(body: str, **key: str) -> str:
        where = {"project_id": "p", "trace_id": "t", "observation_id": "o", **key}
        return store.put(**where, field="input", body=body)

    for part in ("project_id", "trace_id", "observation_id"):
        uris = {i: put(f"{part} {i}", **{part: i}) for i in ids}
        assert {i: store.get(uri) for i, uri in uris.items()} == {i: f"{part} {i}" for i in ids}
        for uri in uris.values():
            depth = Path(uri.removeprefix("file://")).relative_to(tmp_path.resolve()).parts
            assert len(depth) == 3
    assert put("x", project_id="org_app").endswith("/org_app/t/o.input.json.zst")  # unchanged
