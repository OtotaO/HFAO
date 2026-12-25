"""Regressions found by a second review: stopping, full disks and deployment files."""

from __future__ import annotations

from datetime import datetime, timezone

import duckdb
import pytest
from hfao.schema.events import Observation
from hfao.storage.duckdb_backend import DuckDBBackend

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
