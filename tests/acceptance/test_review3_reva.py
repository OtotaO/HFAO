"""Regressions found by a third review: cancelled queries, replaced bodies, tunnels."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import duckdb
import pytest
from hfao.compute.anomaly import AnomalyWorker, SignalProbe
from hfao.compute.worker import WorkerSet
from hfao.config import HFAOConfig
from hfao.schema.events import Observation
from hfao.storage import QueryCancelledError
from hfao.storage.control_plane import ControlPlane
from hfao.storage.duckdb_backend import DuckDBBackend

# --------------------------------------------------------------------------- #
# Q-25, Q-28: workers whose queries a stopping `hfao up` cancels
# --------------------------------------------------------------------------- #


@pytest.fixture
def db() -> Iterator[DuckDBBackend]:
    backend = DuckDBBackend(":memory:")
    backend.init_schema()
    now = datetime.now(timezone.utc)
    backend.write_events(
        Observation(
            project_id=project,
            trace_id=trace,
            observation_id="root",
            name="step",
            type="AGENT",
            status="error",
            start_time=now - timedelta(minutes=30),
            ingested_at=now - timedelta(minutes=30),
        )
        for project in ("p1", "p2")
        for trace in ("t1", "t2")
    )
    yield backend
    backend.close()


@pytest.fixture
def control(tmp_path: Path) -> Iterator[ControlPlane]:
    cp = ControlPlane(f"sqlite:///{tmp_path / 'cp.db'}")
    cp.init_schema()
    for project in ("p1", "p2"):
        cp.ensure_project(project)
        cp.upsert_retention_policy(project_id=project)
        for name in ("m1", "m2"):
            cp.create_monitor(
                project_id=project,
                name=name,
                nl_description=name,
                sql_query="SELECT count(*) AS value FROM events",
                threshold=1e9,
                operator="gt",
                window="1h",
            )
    yield cp
    cp.close()


def _tick_cancelled_at(
    db: DuckDBBackend, control: ControlPlane, index: int, nth: int
) -> tuple[str, int]:
    """Run one tick of a new worker, whose ``nth`` query is cancelled.

    Returns the worker's name and how many queries it made.
    """
    config = HFAOConfig(project="p1", auto_judge_daily_limit=0)
    worker = WorkerSet(db, control, config)._workers[index]
    if isinstance(worker, AnomalyWorker):
        count = "SELECT 1 AS bucket, count(*) AS value FROM events"
        worker._engine.probes.append(SignalProbe(name="b", sql=count, baseline_sql=count))
    worker._stop.wait = lambda timeout=None: worker._stop.set() or True  # type: ignore[method-assign]  # one tick only
    real = db._query
    seen = 0

    @contextmanager
    def query() -> Iterator[None]:
        nonlocal seen
        with real():
            seen += 1
            if seen == nth:
                db._cancelled += 1  # as cancel_queries() does to a running query
                raise duckdb.InterruptException("Interrupted!")
            yield

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(db, "_query", query)
        worker._run()
    return worker._name, seen


@pytest.mark.parametrize("index", range(6))
def test_a_cancelled_query_ends_the_tick_without_an_error(
    index: int, db: DuckDBBackend, control: ControlPlane, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG, "hfao")
    least = {"hfao-monitor-worker": 4, "hfao-anomaly": 10, "hfao-retention": 2, "hfao-causal": 6}
    for nth in range(1, 100):
        name, queries = _tick_cancelled_at(db, control, index, nth)
        errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
        assert not errors, (name, nth)
        if queries < nth:  # the whole tick ran
            assert queries >= least.get(name, 1)
            return
        assert queries == nth, f"{name} went on after its query was cancelled"
    raise AssertionError("the tick does not end")


def test_an_error_of_a_query_is_not_taken_for_a_cancellation(db: DuckDBBackend) -> None:
    db.cancel_queries()
    with pytest.raises(duckdb.Error) as e:
        db.execute_readonly_sql("p1", "SELECT nothing FROM events")
    assert not isinstance(e.value, QueryCancelledError)
