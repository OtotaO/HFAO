"""Regressions found by reviewing the resolutions of §16 Q-49 to Q-61.

Q-57 (projects found in events), Q-53 (cost of purged dates on ClickHouse),
§6.4 (retention on large tables) and §14.3 with Q-60 (large bodies in Stage 1).

ClickHouse tests need ``HFAO_TEST_CLICKHOUSE_DSN``.
"""

from __future__ import annotations

import json
import os
import random
import sqlite3
import time
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pytest
from hfao.compute.causal.static import shares_substring, stage1_static
from hfao.compute.worker import ProjectRegistrar
from hfao.schema.events import CostBreakdown, Observation, TokenUsage
from hfao.storage.clickhouse_backend import ClickHouseBackend, parse_dsn
from hfao.storage.control_plane import ControlPlane
from hfao.storage.duckdb_backend import DuckDBBackend
from urllib3.util.timeout import Timeout

_CH_DSN = os.environ.get("HFAO_TEST_CLICKHOUSE_DSN")
_PG_DSN = os.environ.get("HFAO_TEST_POSTGRES_DSN")
_DAY = datetime(2026, 4, 10, tzinfo=timezone.utc)


def _hour(n: float) -> datetime:
    return _DAY + timedelta(hours=n)


def _obs(oid: str, at: datetime = _DAY, **kw: Any) -> Observation:
    return Observation(
        **{
            "project_id": "p1", "trace_id": "t1", "observation_id": oid, "name": "step",
            "type": "GENERATION", "start_time": at, "ingested_at": at, "event_version": 1,
            "usage": TokenUsage(total_tokens=10), "cost": CostBreakdown(total_cost_usd=1.0),
            **kw,
        }
    )


# --------------------------------------------------------------------------- #
# Q-57: a control plane that is busy or restarts refuses no project
# --------------------------------------------------------------------------- #


@pytest.fixture
def found() -> Iterator[DuckDBBackend]:
    """Holds events of two projects nobody has registered."""
    b = DuckDBBackend(":memory:")
    b.init_schema()
    b.write_events([_obs("a", project_id=p) for p in ("alpha", "beta")])
    yield b
    b.close()


def test_a_locked_control_plane_delays_registration_only(
    found: DuckDBBackend, tmp_path: Path
) -> None:
    path = tmp_path / "cp.db"
    control = ControlPlane(f"sqlite:///{path}")
    control.init_schema()
    control._con.execute("PRAGMA busy_timeout = 10")  # pyright: ignore[reportPrivateUsage]
    registrar = ProjectRegistrar(found, control)
    other = sqlite3.connect(path, isolation_level=None)
    other.execute("BEGIN IMMEDIATE")  # reads still work
    with pytest.raises(sqlite3.OperationalError):
        registrar.tick()
    other.execute("ROLLBACK")
    other.close()
    registrar.tick()
    assert control.project_ids() == {"alpha", "beta"}
    control.close()


@pytest.mark.skipif(not _PG_DSN, reason="HFAO_TEST_POSTGRES_DSN not set")
def test_a_restarted_postgres_delays_registration_only(
    found: DuckDBBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    import psycopg

    assert _PG_DSN
    with psycopg.connect(_PG_DSN, autocommit=True) as admin:
        admin.execute("DROP SCHEMA IF EXISTS review3_revc CASCADE")
        admin.execute("CREATE SCHEMA review3_revc")
        sep = "&" if "?" in _PG_DSN else "?"
        control = ControlPlane(f"{_PG_DSN}{sep}options=-csearch_path%3Dreview3_revc")
        control.init_schema()
        create = control.create_project_with_id

        def cut_off(**kw: Any) -> Any:
            """The server ends the session in the middle of the transaction."""
            pid = control._con.execute(  # pyright: ignore[reportPrivateUsage]
                "SELECT pg_backend_pid() AS pid"
            ).fetchone()
            assert pid is not None
            admin.execute("SELECT pg_terminate_backend(%s, 5000)", (pid["pid"],))
            return create(**kw)

        registrar = ProjectRegistrar(found, control)
        with monkeypatch.context() as m:
            m.setattr(control, "create_project_with_id", cut_off)
            with pytest.raises(psycopg.OperationalError):
                registrar.tick()
        registrar.tick()
        assert control.project_ids() == {"alpha", "beta"}
        # An id Postgres cannot store is about the id, and says so.
        for bad in ("a\0b", random.Random(1).randbytes(20_000).hex()):
            with pytest.raises(ValueError, match="stored"):
                control.ensure_project(bad)
        control.close()
        admin.execute("DROP SCHEMA review3_revc CASCADE")


# --------------------------------------------------------------------------- #
# §14.3, Q-60: Stage 1 on large bodies that nearly match
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("prefix", ["", "Sort these: "])
def test_stage_1_is_fast_on_the_same_ids_in_another_order(prefix: str) -> None:
    rng = random.Random(1)
    ids = [f"ORD-{rng.randrange(10**12):012d}" for _ in range(25_000)]
    shuffled = rng.sample(ids, len(ids))
    spans = [
        _obs("0", type="RETRIEVAL", output=json.dumps(ids)),
        _obs("1", _hour(1), input=prefix + json.dumps(shuffled)),
    ]
    t = time.process_time()
    stage1_static(spans)
    # Below 0.5 s; one search per window took 3 s and more.
    assert time.process_time() - t < 2


def test_matches_are_found_among_many_near_matches() -> None:
    """Past the point where the needle gets an index."""
    rng = random.Random(2)
    ids = [f"{rng.getrandbits(64):016x}" for _ in range(500)]
    a, b = "|".join(ids), "|".join(rng.sample(ids, len(ids)))
    assert not shares_substring(a, b, 36)
    longest = max(
        n for n in range(16, 36) if any(a[i : i + n] in b for i in range(len(a) - n + 1))
    )
    for n in range(longest - 1, longest + 2):
        assert shares_substring(a, b, n) is (n <= longest)
    assert shares_substring(a, b + a[-40:], 36)


# --------------------------------------------------------------------------- #
# §6.4, Q-53: ClickHouse
# --------------------------------------------------------------------------- #


@pytest.fixture
def ch() -> Iterator[ClickHouseBackend]:
    if not _CH_DSN:
        pytest.skip("HFAO_TEST_CLICKHOUSE_DSN not set")
    name = f"{parse_dsn(_CH_DSN)['database']}_review3_revc"
    admin = ClickHouseBackend(_CH_DSN)
    _run(admin, f"DROP DATABASE IF EXISTS `{name}` SYNC")
    _run(admin, f"CREATE DATABASE `{name}`")
    admin.close()
    b = ClickHouseBackend(urlparse(_CH_DSN)._replace(path=f"/{name}").geturl())
    b.init_schema()
    yield b
    b.close()


def _run(b: ClickHouseBackend, sql: str) -> None:
    client: Any = b._client  # pyright: ignore[reportPrivateUsage]
    client.command(sql, settings={"mutations_sync": 1})


def _apply(b: ClickHouseBackend) -> None:
    """Wait for the deletions ``purge_old`` has started."""
    _run(b, "ALTER TABLE events DELETE WHERE 0")


def _day_costs(b: ClickHouseBackend, day: datetime = _DAY) -> tuple[float, int, int]:
    rows = b.cost_rollup("p1", date_from=day, date_to=day, group_by=["date"])
    if not rows:
        return 0.0, 0, 0
    [r] = rows
    return r["total_cost_usd"], int(r["total_tokens"]), int(r["call_count"])


def _set_timeout(b: ClickHouseBackend, seconds: float) -> None:
    client: Any = b._client  # pyright: ignore[reportPrivateUsage]
    client.timeout = Timeout(connect=5, read=seconds)


def test_a_statement_that_timed_out_blocks_no_other(ch: ClickHouseBackend) -> None:
    _set_timeout(ch, 0.3)
    with pytest.raises(Exception, match="(?i)timed out"):
        _run(ch, "SELECT sleep(3)")
    _set_timeout(ch, 10)
    assert ch.project_ids() == set()
