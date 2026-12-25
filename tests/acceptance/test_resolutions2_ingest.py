"""SPEC §16 resolutions on the ingest plane: Q-54, Q-55, Q-56, Q-58 and Q-61."""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import hfao.ingest.messages as messages_mod
import hfao.ingest.server as server_mod
import pytest
from hfao.config import HFAOConfig
from hfao.ingest.body_offload import LocalBodyStore
from hfao.ingest.buffer import IngestBuffer, MemoryBuffer, RedisBuffer
from hfao.ingest.flush import bisect_rows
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


@pytest.fixture(params=["memory", "redis"])
def buffer(request: pytest.FixtureRequest) -> IngestBuffer:
    if request.param == "redis":
        return RedisBuffer(request.getfixturevalue("redis_url"))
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
