"""SPEC §16 resolutions on the ingest plane: Q-54, Q-55, Q-56, Q-58 and Q-61."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import signal
import socket
import subprocess
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import suppress
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any

import hfao.ingest.buffer as buffer_mod
import hfao.ingest.messages as messages_mod
import hfao.ingest.server as server_mod
import httpx
import pytest
from hfao.config import HFAOConfig
from hfao.ingest.body_offload import LocalBodyStore
from hfao.ingest.buffer import (
    BufferUnavailableError,
    IngestBuffer,
    MemoryBuffer,
    RedisBuffer,
    redis_dead_letters,
    redis_merge_lock,
)
from hfao.ingest.flush import bisect_rows
from hfao.ingest.messages import MessageEvent
from hfao.ingest.normalize import normalize
from hfao.ingest.prices import ModelPrice
from hfao.ingest.server import IngestWriter, create_app
from hfao.schema.otlp import Span
from hfao.storage import StorageBackend
from hfao.storage.duckdb_backend import DuckDBBackend
from starlette.testclient import TestClient

_T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
_NS = 1_700_000_000_000_000_000
_JSON = {"content-type": "application/json"}


def _any(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return {"kvlistValue": {"values": _attrs(value)}}
    return {"stringValue": value}


def _attrs(values: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"key": k, "value": _any(v)} for k, v in values.items()]


def _trace(project: str, *spans: str, **attrs: str) -> bytes:
    """An OTLP export of one span per 16-digit id."""
    rows = [
        {
            "traceId": "a" * 32,
            "spanId": span,
            "name": "chat",
            "startTimeUnixNano": str(_NS),
            "endTimeUnixNano": str(_NS + 5_000_000),
            "attributes": _attrs({"gen_ai.operation.name": "chat", **attrs}),
        }
        for span in spans or ("b" * 16,)
    ]
    resource = {"attributes": _attrs({"hfao.project_id": project})}
    doc = {"resourceSpans": [{"resource": resource, "scopeSpans": [{"spans": rows}]}]}
    return json.dumps(doc).encode()


def _logs(project: str, *records: tuple[int, str, Any], span: str = "b" * 16) -> bytes:
    """An OTLP export of ``(second, message kind, body)`` records."""
    rows = [
        {
            "traceId": "a" * 32,
            "spanId": span,
            "eventName": f"gen_ai.{kind}",
            "timeUnixNano": str(_NS + second * 1_000_000_000),
            "body": _any(body),
        }
        for second, kind, body in records
    ]
    resource = {"attributes": _attrs({"hfao.project_id": project})}
    doc = {"resourceLogs": [{"resource": resource, "scopeLogs": [{"logRecords": rows}]}]}
    return json.dumps(doc).encode()


def _wait(check: Callable[[], Any], timeout: float = 20.0) -> Any:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if got := check():
            return got
        time.sleep(0.02)
    raise AssertionError("condition not reached in time")


@pytest.fixture
def project() -> str:
    return f"prj-{uuid.uuid4().hex[:12]}"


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
def worker(project: str) -> Iterator[Callable[[], RedisBuffer]]:
    """Makes the buffer of a worker, on streams of this test's own."""
    url = os.environ.get("HFAO_TEST_REDIS_URL")
    if not url:
        pytest.skip("HFAO_TEST_REDIS_URL not set")
    import redis

    streams = {k: f"{project}:{k}" for k in ("stream", "message_stream", "dlq_stream")}
    yield partial(RedisBuffer, url, **streams)
    client: Any = redis.Redis.from_url(url)
    client.delete(*streams.values(), f"{streams['message_stream']}:lock")
    client.close()


def _waiting(buf: RedisBuffer) -> tuple[int, int]:
    """Entries in the span and in the message stream."""
    client = buf._client  # pyright: ignore[reportPrivateUsage]
    return client.xlen(buf._stream), client.xlen(buf._message_stream)  # pyright: ignore[reportPrivateUsage]


@pytest.fixture(params=["memory", "redis"])
def buffer(request: pytest.FixtureRequest) -> IngestBuffer:
    if request.param == "redis":
        return request.getfixturevalue("worker")()
    return MemoryBuffer()


class _Stack:
    """The ingest app with its writer and merger."""

    def __init__(self, backend: StorageBackend, buffer: IngestBuffer, tmp_path: Path) -> None:
        self.backend = backend
        self.bodies = tmp_path / "bodies"
        self.writer = IngestWriter(backend=backend, buffer=buffer)
        cfg = HFAOConfig(
            bodies_path=str(self.bodies),
            control_plane_dsn=f"sqlite:///{tmp_path / 'control.db'}",
            body_offload_threshold_bytes=2_000,
        )
        app = create_app(backend=backend, buffer=buffer, config=cfg, on_shutdown=self.writer.stop)
        self.client = TestClient(app)

    def __enter__(self) -> _Stack:
        self.writer.start()
        self.client.__enter__()
        return self

    def __exit__(self, *exc: object) -> None:
        self.client.__exit__(None, None, None)

    def post(self, path: str, body: bytes) -> int:
        return self.client.post(path, content=body, headers=_JSON).status_code

    def input(self, project: str) -> list[dict[str, Any]]:
        rows = self.backend.get_trace(project, "a" * 32)
        if not rows:
            return []
        obs = rows[0]
        ref = obs.input_ref
        text = obs.input or (LocalBodyStore(self.bodies).get(ref) if ref else "")
        return json.loads(text) if text else []


@pytest.fixture
def quick(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(messages_mod, "_POLL_S", 0.05)
    monkeypatch.setattr(messages_mod, "_RETRY_DELAYS_S", (0.1,) * 200)
    monkeypatch.setattr(server_mod, "_BATCH_MAX_AGE_S", 0.1)


# --------------------------------------------------------------------------
# Q-54 — cached tokens reported outside the prompt count
# --------------------------------------------------------------------------

_PRICE = ModelPrice(
    input_per_mtok=3.0, output_per_mtok=15.0, cache_read_per_mtok=0.3, cache_write_per_mtok=3.75
)
_USAGE_ATTRS = {
    "otel": {
        "prompt": "gen_ai.usage.input_tokens",
        "completion": "gen_ai.usage.output_tokens",
        "read": "gen_ai.usage.cache_read.input_tokens",
        "write": "gen_ai.usage.cache_creation.input_tokens",
        "total": "gen_ai.usage.total_tokens",
    },
    "openinference": {
        "prompt": "llm.token_count.prompt",
        "completion": "llm.token_count.completion",
        "read": "llm.token_count.prompt_details.cache_read",
        "write": "llm.token_count.prompt_details.cache_write",
        "total": "llm.token_count.total",
    },
}
_KIND = {
    "otel": {"gen_ai.operation.name": "chat", "gen_ai.request.model": "m"},
    "openinference": {"openinference.span.kind": "LLM", "llm.model_name": "m"},
}


@pytest.mark.parametrize("convention", ["otel", "openinference"])
@pytest.mark.parametrize(
    ("tokens", "uncached"),
    [
        # prompt + completion + cached, of either kind or both: separate
        ({"read": 600, "write": 200, "total": 1_900}, 1_000),
        ({"read": 600, "total": 1_700}, 1_000),
        ({"write": 200, "total": 1_300}, 1_000),
        # any other total, or none: inside the prompt count
        ({"read": 600, "write": 200, "total": 1_100}, 200),
        ({"read": 600, "write": 200, "total": 1_700}, 200),
        ({"read": 600, "write": 200, "total": 1_901}, 200),
        ({"read": 600, "write": 200}, 200),
        # nothing cached
        ({"total": 1_100}, 1_000),
        ({"total": 5_000}, 1_000),
        ({}, 1_000),
    ],
)
def test_the_reported_total_tells_whether_cached_tokens_are_separate(
    convention: str, tokens: dict[str, int], uncached: int
) -> None:
    sent = {"prompt": 1_000, "completion": 100, **tokens}
    names = _USAGE_ATTRS[convention]
    span = Span(
        trace_id="a" * 32,
        span_id="b" * 16,
        name="chat",
        start_time=_T0,
        attributes={**_KIND[convention], **{names[k]: v for k, v in sent.items()}},
    )
    [obs] = normalize(span, prices={"m": _PRICE})
    read, write = sent.get("read", 0), sent.get("write", 0)
    expected = (uncached * 3.0 + read * 0.3 + write * 3.75) / 1_000_000
    assert obs.cost.input_cost_usd == pytest.approx(expected)
    assert obs.cost.output_cost_usd == pytest.approx(100 * 15.0 / 1_000_000)
    # Only the cost depends on it: the usage is stored as reported.
    usage = obs.usage
    assert (usage.prompt_tokens, usage.cache_read_tokens) == (1_000, read)
    assert usage.cache_creation_tokens == write
    assert usage.total_tokens == sent.get("total", 1_100)


# --------------------------------------------------------------------------
# Q-55 — splitting a refused batch takes as long as it takes
# --------------------------------------------------------------------------


def test_splitting_has_no_limit_and_reports_progress_every_30_s(
    caplog: pytest.LogCaptureFixture,
) -> None:
    now = 0.0
    bad = {100, 700}
    stored: list[int] = []

    def slow(rows: list[int]) -> None:
        nonlocal now
        now += 11.0
        if bad & set(rows):
            raise ValueError("refused")
        stored.extend(rows)

    with caplog.at_level(logging.WARNING, logger="hfao.ingest.flush"):
        assert sorted(bisect_rows(slow, list(range(1_000)), clock=lambda: now)) == [100, 700]
    assert sorted(stored) == [i for i in range(1_000) if i not in bad]
    assert now > 300
    lines = [r.getMessage() for r in caplog.records]
    # A write takes 11 s here, so 30 s have passed after every third one.
    assert [line.split(":")[0] for line in lines] == [
        f"still splitting a refused batch after {t} s" for t in range(33, int(now) + 1, 33)
    ]
    counts = [int(line.split(": ")[1].split(" of ")[0]) for line in lines]
    assert counts == sorted(counts) and counts[-1] > counts[0]
    assert "of 1000 row(s) stored, 1 refused so far" in lines[-1]


def test_a_quick_split_reports_no_progress(caplog: pytest.LogCaptureFixture) -> None:
    def write(rows: list[int]) -> None:
        if 3 in rows:
            raise ValueError("refused")

    with caplog.at_level(logging.WARNING, logger="hfao.ingest.flush"):
        assert bisect_rows(write, list(range(100))) == [3]
    assert not caplog.records


# --------------------------------------------------------------------------
# Q-56 — message events
# --------------------------------------------------------------------------

_USER = (0, "user.message", {"content": "hi"})
_TOOL = (2, "tool.message", {"content": "4 degrees", "id": "call_1"})
_SYSTEM = (1, "system.message", {"content": "be brief, ask bob@example.com"})
_SYSTEM_2 = (3, "system.message", "answer in German")


@pytest.mark.parametrize(
    "arrival",
    [
        (_SYSTEM_2, _TOOL, _USER, _SYSTEM),
        (_SYSTEM, _USER, _TOOL, _SYSTEM_2),
        (_USER, _TOOL, _SYSTEM, _SYSTEM_2),
    ],
)
def test_system_messages_come_first_in_the_input(
    backend: StorageBackend,
    buffer: IngestBuffer,
    tmp_path: Path,
    project: str,
    quick: None,
    arrival: tuple[tuple[int, str, Any], ...],
) -> None:
    with _Stack(backend, buffer, tmp_path) as s:
        assert s.post("/v1/traces", _trace(project)) == 200
        for i, record in enumerate(arrival, start=1):
            assert s.post("/v1/logs", _logs(project, record)) == 200
            _wait(lambda n=i: len(s.input(project)) == n)
        # §16 Q-56 makes this shape the rule.
        at = "2023-11-14T22:13:2{}.000000+00:00".format
        assert s.input(project) == [
            {
                "role": "system",
                "content": "be brief, ask [REDACTED:email]",
                "event_name": "gen_ai.system.message",
                "timestamp": at(1),
            },
            {
                "role": "system",
                "content": "answer in German",
                "event_name": "gen_ai.system.message",
                "timestamp": at(3),
            },
            {
                "role": "user",
                "content": "hi",
                "event_name": "gen_ai.user.message",
                "timestamp": at(0),
            },
            {
                "role": "tool",
                "content": "4 degrees",
                "id": "call_1",
                "event_name": "gen_ai.tool.message",
                "timestamp": at(2),
            },
        ]


def test_a_large_system_message_is_offloaded_and_keeps_its_place(
    tmp_path: Path, project: str, quick: None
) -> None:
    db = DuckDBBackend(":memory:")
    db.init_schema()
    big = (5, "system.message", {"content": "x" * 5_000})
    with _Stack(db, MemoryBuffer(), tmp_path) as s:
        s.post("/v1/logs", _logs(project, big))
        s.post("/v1/traces", _trace(project))
        _wait(lambda: s.input(project))
        [obs] = db.get_trace(project, "a" * 32)
        assert obs.input_ref and not obs.input
        s.post("/v1/logs", _logs(project, _USER))
        _wait(lambda: [m["role"] for m in s.input(project)] == ["system", "user"])


def test_the_input_a_span_carries_wins_over_system_messages(
    tmp_path: Path, project: str, quick: None
) -> None:
    db = DuckDBBackend(":memory:")
    db.init_schema()
    own = [{"role": "user", "content": "own"}]
    with _Stack(db, MemoryBuffer(), tmp_path) as s:
        s.post("/v1/traces", _trace(project, **{"gen_ai.input.messages": json.dumps(own)}))
        s.post("/v1/logs", _logs(project, _SYSTEM, (4, "choice", {"message": {"content": "x"}})))
        _wait(lambda: (t := db.get_trace(project, "a" * 32)) and t[0].output)
        assert s.input(project) == own


def test_messages_wait_about_four_minutes_for_their_span() -> None:
    assert 230 <= sum(messages_mod._RETRY_DELAYS_S) <= 270  # pyright: ignore[reportPrivateUsage]


# --------------------------------------------------------------------------
# Q-58 — Redis does not answer
# --------------------------------------------------------------------------

_TIMEOUT_S = 0.5


@pytest.fixture
def short_timeouts(monkeypatch: pytest.MonkeyPatch) -> None:
    assert buffer_mod._SOCKET_TIMEOUT_S > server_mod._BATCH_MAX_AGE_S  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(buffer_mod, "_SOCKET_TIMEOUT_S", _TIMEOUT_S)
    monkeypatch.setattr(buffer_mod, "_DOWN_HOLD_S", _TIMEOUT_S + 0.3)
    monkeypatch.setattr(server_mod, "_UNAVAILABLE_WAIT_S", 0.1)


@pytest.fixture(params=["silent", "refused"])
def dead_redis(request: pytest.FixtureRequest) -> Iterator[str]:
    """Connects but never replies, or does not connect at all."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        if request.param == "silent":
            sock.listen(128)
        yield f"redis://127.0.0.1:{sock.getsockname()[1]}/0"


class _Redis:
    """A Redis of this test's own, to be paused and killed."""

    def __init__(self, directory: Path) -> None:
        exe = shutil.which("redis-server")
        if exe is None:
            pytest.skip("redis-server not installed")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self.url = f"redis://127.0.0.1:{self.port}/0"
        self._command = [
            exe, "--port", str(self.port), "--bind", "127.0.0.1", "--save", "",
            "--appendonly", "yes", "--appendfsync", "always", "--dir", str(directory),
        ]  # fmt: skip
        self._process: subprocess.Popen[bytes] | None = None

    def start(self) -> None:
        self._process = subprocess.Popen(self._command, stdout=subprocess.DEVNULL)

        def up() -> bool:
            with suppress(OSError):
                socket.create_connection(("127.0.0.1", self.port), timeout=0.2).close()
                return True
            return False

        _wait(up)

    def signal(self, number: signal.Signals) -> None:
        assert self._process is not None
        self._process.send_signal(number)

    def kill(self) -> None:
        if self._process is not None:
            self._process.kill()
            self._process.wait(timeout=10)


@pytest.fixture
def own_redis(tmp_path: Path) -> Iterator[_Redis]:
    directory = tmp_path / "redis"
    directory.mkdir()
    r = _Redis(directory)
    yield r
    r.kill()


def _duckdb() -> DuckDBBackend:
    db = DuckDBBackend(":memory:")
    db.init_schema()
    return db


def test_requests_get_503_quickly_and_others_are_served_meanwhile(
    dead_redis: str, short_timeouts: None, tmp_path: Path
) -> None:
    buf = RedisBuffer(dead_redis)
    s = _Stack(_duckdb(), buf, tmp_path)  # no consumer is running
    time.sleep(_TIMEOUT_S + 0.4)  # past what the constructor found out

    async def main() -> tuple[list[httpx.Response], float, float]:
        transport = httpx.ASGITransport(app=s.client.app)  # type: ignore[arg-type]  # its Any app
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            started = time.monotonic()
            posts = [
                asyncio.create_task(client.post(path, content=body, headers=_JSON))
                for path, body in [
                    ("/v1/traces", _trace("p")),
                    ("/v1/logs", _logs("p", _USER)),
                ]
                * 10
            ]
            slowest, last = 0.0, time.monotonic()
            while not all(p.done() for p in posts):
                await asyncio.sleep(0.01)
                assert (await client.get("/health")).status_code == 200
                slowest, last = max(slowest, time.monotonic() - last), time.monotonic()
            return [await p for p in posts], time.monotonic() - started, slowest

    replies, took, slowest = asyncio.run(main())
    buf.close()
    assert {(r.status_code, r.headers.get("retry-after")) for r in replies} == {(503, "1")}
    assert took < _TIMEOUT_S * 3  # not one timeout after the other
    assert slowest < _TIMEOUT_S * 0.8  # the event loop is not blocked


def test_every_other_client_gives_up_too(dead_redis: str, short_timeouts: None) -> None:
    import redis

    started = time.monotonic()
    with pytest.raises(BufferUnavailableError), redis_merge_lock(dead_redis):
        pass
    with pytest.raises((redis.ConnectionError, redis.TimeoutError)):
        next(redis_dead_letters(dead_redis))
    buf = RedisBuffer(dead_redis)
    for call in (partial(buf.drain, 0.1), buf.take_messages, partial(buf.put_dlq, [], [], [_MSG])):
        with pytest.raises(BufferUnavailableError):
            call()
    with pytest.raises(BufferUnavailableError), buf.merge_lock():
        pass
    assert time.monotonic() - started < _TIMEOUT_S * 14
    buf.close()


@pytest.mark.parametrize("outage", ["paused", "killed"])
def test_ingest_goes_on_when_redis_comes_back(
    own_redis: _Redis,
    outage: str,
    short_timeouts: None,
    quick: None,
    tmp_path: Path,
    project: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(buffer_mod, "_MERGE_LOCK_LIFETIME_S", 1.0)
    own_redis.start()
    db = _duckdb()
    buf = RedisBuffer(own_redis.url)
    spans = [f"{i:016x}" for i in range(1, 7)]
    with _Stack(db, buf, tmp_path) as s:
        for span in spans[:3]:
            assert s.post("/v1/traces", _trace(project, span)) == 200
            assert s.post("/v1/logs", _logs(project, _USER, span=span)) == 200
        # What was acknowledged a moment ago is still on its way.
        if outage == "paused":
            own_redis.signal(signal.SIGSTOP)
        else:
            own_redis.kill()
        for _ in range(3):
            assert s.post("/v1/traces", _trace(project, spans[3])) == 503
            assert s.post("/v1/logs", _logs(project, _USER, span=spans[3])) == 503
        if outage == "paused":
            time.sleep(_TIMEOUT_S * 2)  # every thread has run into its timeout
            own_redis.signal(signal.SIGCONT)
        else:
            own_redis.start()
        for span in spans[3:]:
            _wait(lambda x=span: s.post("/v1/traces", _trace(project, x)) == 200)
            _wait(lambda x=span: s.post("/v1/logs", _logs(project, _USER, span=x)) == 200)

        def merged() -> list[str]:
            rows = db.get_trace(project, "a" * 32)
            return sorted(o.observation_id for o in rows if o.input and "hi" in o.input)

        _wait(lambda: merged() == spans)
        _wait(lambda: _waiting(buf) == (0, 0))
    assert buf.dlq_size == 0
    assert len(db.get_trace(project, "a" * 32)) == len(spans)
    reported = [r.getMessage() for r in caplog.records if "answer" in r.getMessage()]
    assert reported and len(reported) < 20 and "Redis answers again" in reported
    assert not [r for r in caplog.records if r.exc_info]


def test_ingest_may_start_before_redis(
    own_redis: _Redis, short_timeouts: None, quick: None, tmp_path: Path, project: str
) -> None:
    db = _duckdb()
    with _Stack(db, RedisBuffer(own_redis.url), tmp_path) as s:
        assert s.post("/v1/traces", _trace(project)) == 503
        own_redis.start()
        _wait(lambda: s.post("/v1/traces", _trace(project)) == 200)
        _wait(lambda: db.get_trace(project, "a" * 32))


_MSG = MessageEvent(
    project_id="p",
    trace_id="t",
    observation_id="o",
    name="gen_ai.user.message",
    timestamp=_T0,
    message='{"role": "user", "content": "hi"}',
)


@pytest.fixture
def lose_reply(monkeypatch: pytest.MonkeyPatch) -> Callable[[RedisBuffer, str], None]:
    """Makes Redis carry out the next such command without the client knowing."""
    import redis

    def arrange(buf: RedisBuffer, command: str) -> None:
        client = buf._client  # pyright: ignore[reportPrivateUsage]
        owner = redis.client.Pipeline if command == "execute" else client
        real = getattr(owner, command)

        def lost(*args: Any, **kwargs: Any) -> None:
            real(*args, **kwargs)
            monkeypatch.setattr(owner, command, real)
            raise redis.TimeoutError("Timeout reading from socket")

        monkeypatch.setattr(owner, command, lost)

    return arrange


def test_a_span_sent_again_after_a_lost_reply_is_stored_once(
    worker: Callable[[], RedisBuffer],
    lose_reply: Callable[[RedisBuffer, str], None],
    short_timeouts: None,
    quick: None,
    tmp_path: Path,
    project: str,
) -> None:
    db = _duckdb()
    buf = worker()
    s = _Stack(db, buf, tmp_path)  # not running yet, so that both copies wait
    for path, body, command in [
        ("/v1/traces", _trace(project), "xadd"),
        ("/v1/logs", _logs(project, _USER, _TOOL), "execute"),
    ]:
        lose_reply(buf, command)
        assert s.post(path, body) == 503
        time.sleep(_TIMEOUT_S + 0.4)
        assert s.post(path, body) == 200
    assert _waiting(buf) == (2, 4)
    with s:
        _wait(lambda: _waiting(buf) == (0, 0))
        assert len(db.get_trace(project, "a" * 32)) == 1
        assert [m["content"] for m in s.input(project)] == ["hi", "4 degrees"]


def test_entries_are_delivered_again_when_a_reply_was_lost(
    worker: Callable[[], RedisBuffer],
    lose_reply: Callable[[RedisBuffer, str], None],
    short_timeouts: None,
) -> None:
    buf = worker()
    buf.put_messages([_MSG])
    lose_reply(buf, "xreadgroup")
    with pytest.raises(BufferUnavailableError):
        buf.take_messages()
    held = buf.take_messages()
    assert [m for _, m in held] == [_MSG]  # now, not after the reclaim time of 5 min
    buf.put_messages([_MSG])
    lose_reply(buf, "xreadgroup")
    with pytest.raises(BufferUnavailableError):
        buf.take_messages()
    more = buf.take_messages()
    assert len(more) == 1 and more[0][0] != held[0][0]  # without those already held
    # An acknowledgement whose fate is unknown can be repeated.
    lose_reply(buf, "execute")
    with pytest.raises(BufferUnavailableError):
        buf.ack_messages([held[0][0]])
    buf.ack_messages([held[0][0], more[0][0]])
    assert buf.take_messages() == []
    assert _waiting(buf) == (0, 0)


def test_a_failed_acknowledgement_leaves_nothing_behind(
    worker: Callable[[], RedisBuffer], short_timeouts: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An entry acknowledged but not deleted would fill the stream for good."""
    import redis

    buf = worker()
    [obs] = normalize(Span(trace_id="t", span_id="s", name="x", start_time=_T0))
    buf.put([obs], [])
    buf.put_messages([_MSG])
    assert len(buf.drain(0.1)[0]) == 1
    [(token, _)] = buf.take_messages()

    def fail(*_: object, **__: object) -> None:
        raise redis.TimeoutError("Timeout writing to socket")

    with monkeypatch.context() as m:
        m.setattr(redis.client.Pipeline, "execute", fail)
        m.setattr(buf._client, "xdel", fail)  # pyright: ignore[reportPrivateUsage]
        with pytest.raises(BufferUnavailableError):
            buf.commit()
        with pytest.raises(BufferUnavailableError):
            buf.ack_messages([token])
    assert len(buf.drain(0.1)[0]) == 1
    buf.commit()
    [(token, _)] = buf.take_messages()
    buf.ack_messages([token])
    assert _waiting(buf) == (0, 0)


def test_a_batch_that_cannot_get_the_merge_lock_waits_for_redis(
    worker: Callable[[], RedisBuffer],
    short_timeouts: None,
    quick: None,
    tmp_path: Path,
    project: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Its rows are fine, so they do not belong in the dead letters."""
    db = _duckdb()
    buf = worker()
    real = buf.merge_lock
    tries = threading.Semaphore(0)

    def no_lock_yet() -> Any:
        tries.release()
        raise BufferUnavailableError("cannot take the message merge lock")

    monkeypatch.setattr(buf, "merge_lock", no_lock_yet)
    with _Stack(db, buf, tmp_path) as s:
        assert s.post("/v1/traces", _trace(project)) == 200
        _wait(lambda: db.get_trace(project, "a" * 32))
        # A stored span that is sent again is written under the lock.
        assert s.post("/v1/traces", _trace(project, **{"gen_ai.request.model": "second"})) == 200
        assert all(tries.acquire(timeout=5) for _ in range(6))
        assert buf.dlq_size == 0
        s.writer._write_events = partial(  # pyright: ignore[reportPrivateUsage]
            messages_mod.write_observations, db, real
        )
        _wait(lambda: db.get_trace(project, "a" * 32)[0].model == "second")
    assert buf.dlq_size == 0


# --------------------------------------------------------------------------
# Q-61 — size limit of the Redis buffer
# --------------------------------------------------------------------------


def test_each_redis_stream_may_hold_256_mib() -> None:
    limits = (buffer_mod._SPANS_MAX_BYTES, buffer_mod._MESSAGES_MAX_BYTES)  # pyright: ignore[reportPrivateUsage]
    assert limits == (256 * 1024 * 1024,) * 2
    assert buffer_mod._BACKPRESSURE_PCT == 0.8  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize("full", ["spans", "messages"])
def test_a_full_stream_answers_429_on_every_worker_until_it_is_worked_off(
    worker: Callable[[], RedisBuffer],
    tmp_path: Path,
    project: str,
    monkeypatch: pytest.MonkeyPatch,
    full: str,
) -> None:
    monkeypatch.setattr(buffer_mod, f"_{full.upper()}_MAX_BYTES", 10_000)
    a, b = worker(), worker()
    on_a, on_b = (_Stack(_duckdb(), buf, tmp_path) for buf in (a, b))
    if full == "spans":
        send = partial(
            on_a.post, "/v1/traces", _trace(project, **{"gen_ai.input.messages": "x" * 1_900})
        )
        expected = {"/v1/traces": 429, "/v1/logs": 429}
    else:
        send = partial(
            on_a.post, "/v1/logs", _logs(project, (0, "user.message", {"content": "x" * 1_900}))
        )
        expected = {"/v1/traces": 200, "/v1/logs": 429}

    # What a worker adds itself counts at once, before the next measurement.
    statuses = [send() for _ in range(6)]
    assert statuses[:3] == [200] * 3 and statuses[-1] == 429
    probes = {"/v1/traces": _trace(project), "/v1/logs": _logs(project, _USER)}

    def answers(s: _Stack) -> dict[str, int]:
        return {path: s.post(path, body) for path, body in probes.items()}

    monkeypatch.setattr(buffer_mod, "_MEASURE_INTERVAL_S", 0.0)
    a._next_measure.clear()  # pyright: ignore[reportPrivateUsage]
    assert answers(on_a) == answers(on_b) == expected
    # Entries read but not acknowledged still take up the memory.
    if full == "spans":
        assert b.drain(0.1)[0]
        assert answers(on_a) == answers(on_b) == expected
        b.commit()
    else:
        taken = b.take_messages()
        assert answers(on_a) == answers(on_b) == expected
        b.ack_messages([token for token, _ in taken])
    assert set(answers(on_a).values()) == set(answers(on_b).values()) == {200}


def test_redis_is_measured_at_most_once_a_second_per_stream(
    worker: Callable[[], RedisBuffer], monkeypatch: pytest.MonkeyPatch
) -> None:
    buf = worker()
    client = buf._client  # pyright: ignore[reportPrivateUsage]
    measured: list[str] = []
    real = client.memory_usage

    def counting(key: str, samples: int | None = None) -> Any:
        measured.append(key)
        return real(key, samples=samples)

    monkeypatch.setattr(client, "memory_usage", counting)
    for _ in range(20):
        assert not buf.near_full() and not buf.messages_near_full()
    assert len(measured) == len(set(measured)) == 2
