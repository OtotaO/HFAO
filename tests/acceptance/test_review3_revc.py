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

import pytest
from hfao.compute.causal.static import shares_substring, stage1_static
from hfao.compute.worker import ProjectRegistrar
from hfao.schema.events import CostBreakdown, Observation, TokenUsage
from hfao.storage.control_plane import ControlPlane
from hfao.storage.duckdb_backend import DuckDBBackend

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
