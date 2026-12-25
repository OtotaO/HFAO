"""Defects found in the third review of the ingest plane (§7, §16 Q-55, Q-58)."""

from __future__ import annotations

import asyncio
import gc
import os
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any

import hfao.ingest.buffer as buffer_mod
import hfao.ingest.server as server_mod
import httpx
import pytest
from hfao.config import HFAOConfig
from hfao.ingest.buffer import MemoryBuffer, RedisBuffer
from hfao.ingest.messages import MessageEvent
from hfao.ingest.server import IngestWriter, create_app
from hfao.schema.events import Observation
from hfao.schema.scores import Score
from hfao.storage.duckdb_backend import DuckDBBackend

_T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _obs(i: int) -> Observation:
    return Observation(
        project_id="p",
        trace_id="t1",
        observation_id=f"o{i}",
        name="chat",
        type="GENERATION",
        start_time=_T0,
        ingested_at=_T0,
        event_version=1,
    )


@pytest.fixture
def worker() -> Iterator[Callable[[], RedisBuffer]]:
    """Makes the buffer of a worker, on streams of this test's own."""
    url = os.environ.get("HFAO_TEST_REDIS_URL")
    if not url:
        pytest.skip("HFAO_TEST_REDIS_URL not set")
    import redis

    name = f"revb3-{uuid.uuid4().hex[:12]}"
    streams = {k: f"{name}:{k}" for k in ("stream", "message_stream", "dlq_stream")}
    made: list[RedisBuffer] = []

    def make() -> RedisBuffer:
        made.append(RedisBuffer(url, **streams))
        return made[-1]

    yield make
    for buf in made:
        buf.close()
    client: Any = redis.Redis.from_url(url)
    client.delete(*streams.values())
    client.close()


# --------------------------------------------------------------------------
# Q-58 — a Redis that answers, but slowly
# --------------------------------------------------------------------------


class _SlowBuffer(MemoryBuffer):
    """A buffer server whose every check takes ``delay`` seconds."""

    durable = True
    delay = 0.1

    def near_full(self) -> bool:
        time.sleep(self.delay)
        return super().near_full()


def test_requests_do_not_queue_up_behind_a_slow_redis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    turn = 0.55
    assert server_mod._REQUEST_TURN_S == buffer_mod._SOCKET_TIMEOUT_S  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(server_mod, "_REQUEST_TURN_S", turn)
    db = DuckDBBackend(":memory:")
    db.init_schema()
    buffer = _SlowBuffer()
    config = HFAOConfig(
        bodies_path=str(tmp_path / "bodies"), control_plane_dsn=f"sqlite:///{tmp_path / 'c.db'}"
    )
    app = create_app(backend=db, buffer=buffer, config=config)
    span = (
        '{"resourceSpans":[{"scopeSpans":[{"spans":[{"traceId":"%032x","spanId":"%016x",'
        '"name":"chat","startTimeUnixNano":"1700000000000000000"}]}]}]}'
    )

    async def post(client: httpx.AsyncClient, i: int) -> tuple[httpx.Response, float]:
        started = time.monotonic()
        response = await client.post(
            "/v1/traces",
            content=span % (i + 1, i + 1),
            headers={"content-type": "application/json"},
        )
        return response, time.monotonic() - started

    async def run() -> list[tuple[httpx.Response, float]]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://x") as client:
            await post(client, 99)  # whatever is set up once
            buffer.drain(0)
            answers = await asyncio.gather(*(post(client, i) for i in range(40)))
            # Nobody waits any more, so the next one is served.
            assert (await post(client, 98))[0].status_code == 200
            return answers

    answers = asyncio.run(run())
    refused = [r for r, _ in answers if r.status_code != 200]
    assert len(refused) > 20  # 40 checks alone take 4 s
    assert {(r.status_code, r.headers["retry-after"]) for r in refused} == {(503, "1")}
    assert max(took for _, took in answers) < 3  # two turns, plus slack; was 8 s
    # What was refused was not stored: a client that repeats it adds no copy.
    stored, _ = buffer.drain(0)
    assert len(stored) == len(answers) - len(refused) + 1


# --------------------------------------------------------------------------
# Q-55 — work that takes longer than the reclaim time stays with its worker
# --------------------------------------------------------------------------


@pytest.fixture
def quick_reclaim(monkeypatch: pytest.MonkeyPatch) -> None:
    keep, idle = buffer_mod._KEEP_INTERVAL_S, buffer_mod._CLAIM_MIN_IDLE_MS  # pyright: ignore[reportPrivateUsage]
    assert keep * 1000 * 4 < idle  # some rounds may fail
    monkeypatch.setattr(buffer_mod, "_KEEP_INTERVAL_S", 0.1)
    monkeypatch.setattr(buffer_mod, "_CLAIM_MIN_IDLE_MS", 1_000)
    monkeypatch.setattr(buffer_mod, "_CLAIM_INTERVAL_S", 0.0)


def test_a_batch_that_takes_long_to_store_stays_with_its_worker(
    worker: Callable[[], RedisBuffer], quick_reclaim: None
) -> None:
    done = threading.Event()
    working = threading.Event()

    class _Slow:
        def get_observations(self, *_: Any, **__: Any) -> list[Observation]:
            return []

        def write_events(self, events: list[Observation]) -> None:
            working.set()
            done.wait(20)

        def write_scores(self, scores: list[Score]) -> None: ...

    first, second = worker(), worker()
    first.put([_obs(1)], [])
    backend: Any = _Slow()
    writer = IngestWriter(backend=backend, buffer=first)
    writer.start()
    try:
        assert working.wait(10)
        until = time.monotonic() + 2.5
        while time.monotonic() < until:
            assert second.drain(0.05) == ([], [])
    finally:
        done.set()
        writer.stop()
    assert second.drain(0.05) == ([], [])
    client = first._client  # pyright: ignore[reportPrivateUsage]
    assert client.xlen(first._stream) == 0  # pyright: ignore[reportPrivateUsage]


def test_messages_being_merged_stay_with_their_worker_until_it_stops(
    worker: Callable[[], RedisBuffer], quick_reclaim: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(buffer_mod, "_KEEP_IDS_PER_COMMAND", 2)
    first, second = worker(), worker()
    message = partial(
        MessageEvent, project_id="p", trace_id="t1", name="gen_ai.user.message", timestamp=_T0
    )
    first.put_messages([message(observation_id=f"o{i}", message="{}") for i in range(5)])
    taken = first.take_messages()
    assert len(taken) == 5
    first.ack_messages([taken[0][0]])  # finished: must not come back
    until = time.monotonic() + 2.0
    while time.monotonic() < until:
        assert second.take_messages() == []
        time.sleep(0.05)
    first.close()
    got: list[str] = []
    until = time.monotonic() + 10
    while len(got) < 4 and time.monotonic() < until:
        got += [m.observation_id for _, m in second.take_messages()]
        time.sleep(0.05)
    assert sorted(got) == ["o1", "o2", "o3", "o4"]


def test_a_dropped_buffer_leaves_no_thread_behind(monkeypatch: pytest.MonkeyPatch) -> None:
    """Else it would claim its entries for as long as the process runs."""

    def keepers() -> set[threading.Thread]:
        return {t for t in threading.enumerate() if t.name == "hfao-ingest-keep"}

    # pytest keeps log records, and with this one the exception and its frames.
    monkeypatch.setattr(buffer_mod.log, "disabled", True)
    before = keepers()
    buf = RedisBuffer("redis://127.0.0.1:1")  # nothing listens there
    (thread,) = keepers() - before
    del buf
    gc.collect()  # the failed connection leaves a reference cycle
    thread.join(timeout=5)
    assert not thread.is_alive()
