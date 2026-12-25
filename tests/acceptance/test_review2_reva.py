"""Regressions found by a second review: stopping, full disks and deployment files."""

from __future__ import annotations

import errno
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import hfao.ingest.buffer as buffer_mod
import msgspec
import pytest
from hfao.config import HFAOConfig
from hfao.ingest.buffer import MemoryBuffer, file_dead_letters
from hfao.ingest.server import create_app
from hfao.schema.events import Observation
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
