"""Regressions found by reviewing the merged SPEC §16 resolutions.

Q-27 (cost history under repeated and concurrent purges), Q-31 (re-runs with
a failing replay), Q-41 (trace summaries) and §8.4 webhook delivery.

The ``backend`` fixture runs a test on DuckDB and, when
``HFAO_TEST_CLICKHOUSE_DSN`` is set, on a live ClickHouse.
"""

from __future__ import annotations

import contextlib
import logging
import os
import socket
import ssl
import threading
import time
from collections.abc import Callable, Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pytest
from hfao.compute import monitor as monitor_mod
from hfao.compute.causal import attribute_failure, counterfactual
from hfao.compute.causal.counterfactual import DeterministicReplayDriver
from hfao.compute.monitor import http_webhook
from hfao.config import HFAOConfig
from hfao.schema.events import CostBreakdown, Observation, TokenUsage
from hfao.storage import StorageBackend
from hfao.storage.clickhouse_backend import ClickHouseBackend, parse_dsn
from hfao.storage.duckdb_backend import DuckDBBackend

_CH_DSN = os.environ.get("HFAO_TEST_CLICKHOUSE_DSN")
_DAY = datetime(2026, 4, 10, tzinfo=timezone.utc)
_NOON = _DAY + timedelta(hours=12)


def _hours(n: float) -> datetime:
    return _DAY + timedelta(hours=n)


class _Applied(ClickHouseBackend):
    """Its purges are applied before ``purge_old`` returns."""

    def purge_old(self, project_id: str, *, before: datetime) -> dict[str, int]:
        counts = super().purge_old(project_id, before=before)
        self._client.command(
            "ALTER TABLE events DELETE WHERE 0", settings={"mutations_sync": 1}
        )
        return counts


def _connect(dsn: str) -> ClickHouseBackend:
    return _Applied(dsn)


@pytest.fixture
def ch_dsn() -> str:
    """DSN of a new, empty database."""
    if not _CH_DSN:
        pytest.skip("HFAO_TEST_CLICKHOUSE_DSN not set")
    name = f"{parse_dsn(_CH_DSN)['database']}_review_revc"
    admin = ClickHouseBackend(_CH_DSN)
    client: Any = admin._client  # pyright: ignore[reportPrivateUsage]
    client.command(f"DROP DATABASE IF EXISTS `{name}` SYNC")
    client.command(f"CREATE DATABASE `{name}`")
    admin.close()
    return urlparse(_CH_DSN)._replace(path=f"/{name}").geturl()


@pytest.fixture(params=["duckdb", "clickhouse"])
def backend(request: pytest.FixtureRequest) -> Iterator[StorageBackend]:
    b: StorageBackend
    if request.param == "clickhouse":
        b = _connect(request.getfixturevalue("ch_dsn"))
    else:
        b = DuckDBBackend(":memory:")
    b.init_schema()
    yield b
    b.close()


def _obs(oid: str, at: datetime = _NOON, *, cost: float = 1.0, **kw: Any) -> Observation:
    return Observation(
        **{
            "project_id": "p1",
            "trace_id": "t1",
            "observation_id": oid,
            "name": "step",
            "type": "GENERATION",
            "start_time": at,
            "end_time": at + timedelta(seconds=1),
            "ingested_at": at,
            "usage": TokenUsage(total_tokens=10),
            "cost": CostBreakdown(total_cost_usd=cost),
            "event_version": 1,
            **kw,
        }
    )


def _cost(b: StorageBackend) -> tuple[float, int]:
    """``(cost, calls)`` of the only date with events."""
    b.refresh_cost_rollup()
    [row] = b.cost_rollup("p1", date_from=_DAY, date_to=_DAY, group_by=["date"])
    return row["total_cost_usd"], int(row["call_count"])


# --------------------------------------------------------------------------- #
# Q-27: cost history under repeated and concurrent purges
# --------------------------------------------------------------------------- #


def test_concurrent_purges_save_cost_history_once(ch_dsn: str) -> None:
    """Two processes purging one project must not add their copies up."""
    workers = [_connect(ch_dsn), _connect(ch_dsn)]
    workers[0].init_schema()
    workers[0].write_events(
        [_obs(f"o{i}", _hours(i % 24), user_id=f"u{i % 50}") for i in range(2000)]
    )
    barrier = threading.Barrier(2)

    def purge(b: ClickHouseBackend) -> None:
        barrier.wait()
        b.purge_old("p1", before=_hours(48))

    threads = [threading.Thread(target=purge, args=(b,)) for b in workers]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert workers[0].get_trace("p1", "t1") == []
    assert _cost(workers[0]) == (2000.0, 2000)
    for b in workers:
        b.close()


def _late(b: StorageBackend) -> None:
    b.write_events([_obs("late", _hours(13), cost=5.0)])


def _new_version(b: StorageBackend) -> None:
    b.write_events([_obs("noon", cost=5.0, event_version=2)])


def _two_late(b: StorageBackend) -> None:
    b.write_events([_obs("l1", _hours(13), cost=5.0), _obs("l2", _hours(14), cost=5.0)])


@pytest.mark.parametrize(
    ("first", "write", "want"),
    [
        ([_obs("noon")], _late, (6.0, 2)),
        ([_obs("noon")], _new_version, (5.0, 1)),
        ([_obs("dawn", _hours(1)), _obs("noon")], _two_late, (12.0, 4)),
    ],
)
def test_purge_keeps_costs_written_since_the_previous_purge(
    backend: StorageBackend,
    first: list[Observation],
    write: Callable[[StorageBackend], None],
    want: tuple[float, int],
) -> None:
    backend.write_events(first)
    backend.purge_old("p1", before=_hours(6))
    write(backend)
    assert _cost(backend) == want
    backend.purge_old("p1", before=_hours(48))
    assert backend.get_trace("p1", "t1") == []
    assert _cost(backend) == want


# --------------------------------------------------------------------------- #
# Q-41: the summary covers the whole trace
# --------------------------------------------------------------------------- #


def test_trace_summary_finds_ids_set_on_a_later_span(backend: StorageBackend) -> None:
    backend.write_events(
        [_obs("root", input="hello"), _obs("child", _hours(13), session_id="s1", user_id="u1")]
    )
    [listed] = backend.list_traces("p1", where_sql="session_id = 's1'")
    [found] = backend.search_traces_text("p1", "hello")
    for row in (listed, found):
        assert (row["session_id"], row["user_id"], row["span_count"]) == ("s1", "u1", 2)


# --------------------------------------------------------------------------- #
# Q-31: a failed replay does not erase that candidate's verified cause
# --------------------------------------------------------------------------- #


def test_failed_replay_keeps_only_its_own_verified_edge(
    backend: StorageBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(counterfactual, "_DRIVERS", {})
    meta = {"framework": "langgraph", "langgraph.thread_id": "th"}
    failed = {"parent_observation_id": "root", "status": "error", "metadata": meta}
    backend.write_events(
        [_obs("root")] + [_obs(o, _hours(13), **failed) for o in ("o1", "o2", "o3")]
    )

    def verified(driver: DeterministicReplayDriver) -> set[str]:
        counterfactual.register_driver(driver)
        attribute_failure(backend, project_id="p1", trace_id="t1", config=HFAOConfig())
        return {
            e.target_observation_id
            for e in backend.get_causal_edges("p1", "t1")
            if e.method == "COUNTERFACTUAL_REPLAY"
        }

    assert verified(DeterministicReplayDriver(flips={"o1": True, "o2": True})) == {"o1", "o2"}
    # o1's replay fails; o2 no longer flips and o3 now does.
    assert verified(
        DeterministicReplayDriver(flips={"o3": True}, raises_for={"o1"})
    ) == {"o1", "o3"}
    # o1 is no longer a candidate at all: its old edge is stale.
    backend.write_events([_obs("o1", _hours(13), event_version=2)])
    assert verified(DeterministicReplayDriver(raises_for={"o2"})) == set()


# --------------------------------------------------------------------------- #
# §8.4: one receiver cannot hold the monitor worker, and URLs stay secret
# --------------------------------------------------------------------------- #


class _Server:
    """Accepts one connection and answers it with ``respond`` in a thread."""

    def __init__(
        self, respond: Callable[[socket.socket], None], tls: ssl.SSLContext | None = None
    ) -> None:
        self._respond = respond
        self._tls = tls
        self._listener = socket.create_server(("127.0.0.1", 0))
        self.port: int = self._listener.getsockname()[1]
        self.gone = threading.Event()  # the client hung up, or the answer is complete

    def __enter__(self) -> _Server:
        threading.Thread(target=self._run, daemon=True).start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._listener.close()

    def _run(self) -> None:
        with contextlib.suppress(OSError):
            conn, _ = self._listener.accept()
            if self._tls is not None:
                conn = self._tls.wrap_socket(conn, server_side=True)
            with conn, contextlib.suppress(OSError):
                conn.recv(65536)
                self._respond(conn)
        self.gone.set()


def _drip(head: bytes) -> Callable[[socket.socket], None]:
    def respond(conn: socket.socket) -> None:
        conn.sendall(head)
        for _ in range(400):  # 20 s, never more than 0.05 s apart
            time.sleep(0.05)
            conn.sendall(b"x")

    return respond


@pytest.fixture
def private_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HFAO_WEBHOOK_ALLOW_PRIVATE", "true")


@pytest.mark.usefixtures("private_ok")
def test_webhook_does_not_wait_for_the_response_body() -> None:
    with _Server(_drip(b"HTTP/1.1 200 OK\r\nContent-Length: 1000000\r\n\r\n")) as server:
        start = time.monotonic()
        assert http_webhook(f"http://127.0.0.1:{server.port}/", {}) == (True, None)
        assert time.monotonic() - start < 5
        assert server.gone.wait(5)


@pytest.mark.usefixtures("private_ok")
@pytest.mark.parametrize("tls", [False, True])
def test_webhook_with_slow_headers_fails_at_the_deadline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tls: bool
) -> None:
    monkeypatch.setattr(monitor_mod, "_WEBHOOK_TOTAL_TIMEOUT_S", 1.0)
    context: ssl.SSLContext | None = None
    if tls:
        from tests.acceptance.test_resolutions_outbound import (
            _self_signed,  # pyright: ignore[reportPrivateUsage]
        )

        cert, key = _self_signed(tmp_path, "localhost")
        monkeypatch.setenv("SSL_CERT_FILE", str(cert))
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(cert, key)
    with _Server(_drip(b"HTTP/1.1 200 OK\r\nX-Slow: "), context) as server:
        scheme = "https" if tls else "http"
        start = time.monotonic()
        result = http_webhook(f"{scheme}://localhost:{server.port}/", {})
        assert result == (False, "HTTP request failed")
        assert 0.9 < time.monotonic() - start < 5
        assert server.gone.wait(5)


@pytest.mark.usefixtures("private_ok")
def test_webhook_url_is_not_logged(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    with _Server(lambda c: c.sendall(b"HTTP/1.1 204 No Content\r\n\r\n")) as server:
        url = f"http://user:hunter2@127.0.0.1:{server.port}/services/T0/SECRET?k=TOKEN"
        assert http_webhook(url, {}) == (True, None)
    for secret in ("hunter2", "SECRET", "TOKEN"):
        assert secret not in caplog.text
    # Other httpx users keep their request log.
    logging.getLogger("httpx").info("still here")
    assert "still here" in caplog.text
