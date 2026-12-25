"""Regressions found by a second review: stopping, full disks and deployment files."""

from __future__ import annotations

import errno
import json
import socket
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import hfao.ingest.buffer as buffer_mod
import hfao.ingest.server as server_mod
import hfao.storage.duckdb_backend as duckdb_mod
import httpx
import msgspec
import pytest
from hfao import services
from hfao.compute.monitor import MonitorEngine, MonitorWorker
from hfao.config import HFAOConfig
from hfao.ingest.body_offload import BodyOffloader, LocalBodyStore
from hfao.ingest.buffer import MemoryBuffer, file_dead_letters
from hfao.ingest.messages import MessageEvent, MessageMerger
from hfao.ingest.server import IngestWriter, create_app
from hfao.schema.events import Observation
from hfao.storage.control_plane import ControlPlane
from hfao.storage.duckdb_backend import DuckDBBackend
from starlette.testclient import TestClient

_NOW = datetime.now(timezone.utc)


def _obs(oid: str = "root", trace: str = "t1") -> Observation:
    return Observation(
        project_id="p1",
        trace_id=trace,
        observation_id=oid,
        name="step",
        type="AGENT",
        start_time=_NOW,
        ingested_at=_NOW,
    )


# --------------------------------------------------------------------------- #
# §7.2, Q-44: the error a failed write reports
# --------------------------------------------------------------------------- #


def test_a_failed_write_reports_its_own_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """DuckDB ends the transaction by itself when the disk is full."""
    db = DuckDBBackend(":memory:")
    db.init_schema()

    def disk_full(*_: object) -> None:
        db._con.execute("ROLLBACK")
        raise duckdb.IOException("No space left on device")

    monkeypatch.setattr(db, "_upsert_rows", disk_full)
    with pytest.raises(duckdb.IOException, match="No space left"):
        db.write_events([_obs()])
    monkeypatch.undo()
    assert db.write_events([_obs()]) == 1
    db.close()


# --------------------------------------------------------------------------- #
# §7.2: dead letters while the disk is full
# --------------------------------------------------------------------------- #


def test_dead_letters_are_written_once_the_disk_has_room(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    folder = tmp_path / "dead-letter"
    buffer = MemoryBuffer(dlq_dir=folder)
    real = Path.write_bytes

    def disk_full(path: Path, data: bytes) -> int:
        real(path, data[: len(data) // 2])
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(buffer_mod, "_DLQ_RETRY_S", 0.0)
    monkeypatch.setattr(Path, "write_bytes", disk_full)
    buffer.put_dlq([_obs("a"), _obs("b")], [])
    buffer.put_dlq([_obs("c")], [])
    assert "3 dead-lettered row(s)" in caplog.text
    assert buffer.dlq_size == 3
    assert list(folder.iterdir()) == []  # no half-written leftovers either

    buffer.commit()  # as the writer does after every batch, still in vain
    monkeypatch.setattr(Path, "write_bytes", real)
    buffer.commit()
    ids: list[str] = []
    for letter in file_dead_letters(folder):
        ids += [o["observation_id"] for o in msgspec.msgpack.decode(letter.payload)["observations"]]
    assert ids == ["a", "b", "c"]
    assert buffer.dlq_size == 3


def test_stopping_ingest_makes_a_last_attempt_at_dead_letters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "dead-letter"
    buffer = MemoryBuffer(dlq_dir=folder)
    config = HFAOConfig(
        control_plane_dsn=f"sqlite:///{tmp_path / 'cp.db'}", bodies_path=str(tmp_path / "bodies")
    )
    db = DuckDBBackend(":memory:")
    db.init_schema()
    with TestClient(create_app(backend=db, buffer=buffer, config=config)):
        folder.write_text("in the way")
        buffer.put_dlq([_obs("a")], [])
        folder.unlink()
    assert len(list(folder.glob("*.msgpack"))) == 1
    db.close()


# --------------------------------------------------------------------------- #
# §7.2, Q-25: stopping while a query holds the database
# --------------------------------------------------------------------------- #

# Hours of work, in small steps.
_ENDLESS = "SELECT sum(length(a.name || b.name || c.name || d.name)) AS value FROM " + ", ".join(
    f"events_current {t}" for t in "abcd"
)


def _many(db: DuckDBBackend) -> None:
    db.write_events([_obs(f"o{i}", trace="many") for i in range(1_000)])


def _query(db: DuckDBBackend, errors: list[Exception]) -> threading.Thread:
    def run() -> None:
        try:
            db.execute_readonly_sql("p1", _ENDLESS)
        except Exception as e:  # noqa: BLE001 — handed to the test
            errors.append(e)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t


def _until(check: Callable[[], object], timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, "condition not reached in time"
        time.sleep(0.01)


def test_cancelled_queries_let_the_next_write_through() -> None:
    db = DuckDBBackend(":memory:")
    db.init_schema()
    _many(db)
    errors: list[Exception] = []
    queries = [_query(db, errors) for _ in range(3)]  # one runs, two wait
    _until(lambda: db._running is not None)
    time.sleep(0.2)
    db.cancel_queries()
    for t in queries:
        t.join(5)
    assert [type(e) for e in errors] == [duckdb.InterruptException] * 3
    assert db.write_events([_obs()]) == 1
    assert len(db.get_trace("p1", "t1")) == 1
    db.close()


def test_close_does_not_wait_for_a_query(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(duckdb_mod, "_CLOSE_WAIT_S", 0.1)
    db = DuckDBBackend(":memory:")
    db.init_schema()
    _many(db)
    errors: list[Exception] = []
    query = _query(db, errors)
    _until(lambda: db._running is not None)
    began = time.monotonic()
    db.close()
    assert time.monotonic() - began < 3
    query.join(5)
    assert len(errors) == 1


def _free_ports(n: int) -> list[int]:
    socks = [socket.create_server(("127.0.0.1", 0)) for _ in range(n)]
    ports = [s.getsockname()[1] for s in socks]
    for s in socks:
        s.close()
    return ports


def test_up_stores_accepted_spans_although_a_query_is_running(tmp_path: Path) -> None:
    ports = _free_ports(3)
    config = HFAOConfig(
        duckdb_path=str(tmp_path / "h.duckdb"),
        bodies_path=str(tmp_path / "bodies"),
        control_plane_dsn=f"sqlite:///{tmp_path / 'cp.db'}",
        ingest_port=ports[1],
        project="p1",
    )
    stop = threading.Event()
    errors: list[Exception] = []
    span = {
        "traceId": "ab" * 16,
        "spanId": "cd" * 8,
        "name": "chat",
        "startTimeUnixNano": str(time.time_ns()),
        "endTimeUnixNano": str(time.time_ns()),
    }

    def cockpit(backend: Any) -> Callable[[], None]:
        _many(backend)
        _query(backend, errors)
        _until(lambda: backend._running is not None)
        r = httpx.post(
            f"http://127.0.0.1:{ports[1]}/v1/traces",
            json={"resourceSpans": [{"scopeSpans": [{"spans": [span]}]}]},
            trust_env=False,
        )
        assert r.status_code == 200
        stop.set()
        return lambda: None

    began = time.monotonic()
    services.run_up(
        config, host="127.0.0.1", port=ports[0], ingest_host="127.0.0.1", mcp_port=ports[2],
        start_cockpit=cockpit, stop=stop, on_ready=lambda _: None,
    )
    assert time.monotonic() - began < 12
    assert len(errors) == 1
    db = DuckDBBackend(config.duckdb_path)
    assert len(db.get_trace("p1", "ab" * 16)) == 1
    db.close()
    assert not (tmp_path / "dead-letter").exists()


class _Stuck(DuckDBBackend):
    """A backend whose calls do not return until ``release`` is set."""

    def __init__(self) -> None:
        super().__init__(":memory:")
        self.init_schema()
        self.entered = threading.Event()
        self.release = threading.Event()

    def get_observations(self, *_: Any, **__: Any) -> Any:
        self.entered.set()
        self.release.wait(20)
        raise duckdb.ConnectionException("Connection already closed!")


def _dead(folder: Path) -> list[dict[str, Any]]:
    return [msgspec.msgpack.decode(d.payload) for d in file_dead_letters(folder)]


def test_a_stuck_writer_is_given_up_without_losing_spans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server_mod, "_RETRY_DELAYS_S", ())
    db = _Stuck()
    buffer = MemoryBuffer(dlq_dir=tmp_path)
    writer = IngestWriter(db, buffer)
    writer.start()
    buffer.put([_obs("a")], [])
    assert db.entered.wait(5)
    buffer.put([_obs("b")], [])
    writer.stop(timeout=0.1)
    ids = [[o["observation_id"] for o in b["observations"]] for b in _dead(tmp_path)]
    assert ids == [["a"], ["b"]]
    # The thread comes back later: nothing is parked twice.
    db.release.set()
    writer._thread.join(5)
    writer.stop()
    assert len(_dead(tmp_path)) == 2


def test_a_stuck_merger_is_given_up_without_losing_messages(tmp_path: Path) -> None:
    db = _Stuck()
    buffer = MemoryBuffer(dlq_dir=tmp_path)
    merger = MessageMerger(
        db, buffer, BodyOffloader(LocalBodyStore(tmp_path / "bodies"), threshold_bytes=1)
    )

    def event(oid: str) -> MessageEvent:
        return MessageEvent(
            project_id="p1", trace_id="t1", observation_id=oid, name="gen_ai.user.message",
            timestamp=_NOW, message='{"role":"user","content":"hi"}',
        )

    buffer.put_messages([event("a")])
    merger.start()
    assert db.entered.wait(5)
    buffer.put_messages([event("b")])
    merger.stop(timeout=0.1)
    [batch] = _dead(tmp_path)
    assert [m["observation_id"] for m in batch["messages"]] == ["a", "b"]
    db.release.set()
    merger._thread.join(5)
    assert len(_dead(tmp_path)) == 1


# --------------------------------------------------------------------------- #
# §8.4, §10.2, Q-28: stopping while an alert is delivered
# --------------------------------------------------------------------------- #


def test_an_alert_interrupted_during_delivery_is_on_record(control_dsn: str) -> None:
    control = ControlPlane(control_dsn)
    control.init_schema()
    control.ensure_project("p1")
    for name in ("s0", "s1"):
        control.create_monitor(
            project_id="p1", name=name, nl_description="x", sql_query="SELECT 5 AS value",
            threshold=0, operator="gt", window="24h", channels=["http://a/", "http://b/"],
        )
    db = DuckDBBackend(":memory:")
    db.init_schema()
    sending = threading.Event()
    resume = threading.Event()
    sent: list[tuple[str, str]] = []

    def webhook(url: str, payload: dict[str, Any]) -> tuple[bool, str | None]:
        sent.append((payload["monitor_name"], url))
        sending.set()
        resume.wait(10)
        return url == "http://a/", "HTTP 500"

    worker = MonitorWorker(MonitorEngine(db, control, webhook=webhook))
    worker.start()
    thread = worker._thread
    assert thread is not None
    assert sending.wait(5)
    worker.stop(timeout=0.1)
    # What a process that ends here leaves behind.
    [alert] = control.list_alerts(project_id="p1")
    assert json.loads(alert["channels_notified"]) == []
    assert json.loads(alert["delivery_errors"]) == [
        "http://a/: delivery not finished",
        "http://b/: delivery not finished",
    ]
    # With a little more time it finishes this monitor and starts no other.
    resume.set()
    thread.join(5)
    [alert] = control.list_alerts(project_id="p1")
    assert json.loads(alert["channels_notified"]) == ["http://a/"]
    assert json.loads(alert["delivery_errors"]) == ["http://b/: HTTP 500"]
    [first] = {name for name, _ in sent}
    evaluated = {m["name"] for m in control.list_monitors(project_id="p1") if m["last_evaluated_at"]}
    assert evaluated == {first}
    db.close()
    control.close()
