"""Defects found reviewing the merged §16 ingest resolutions (Q-23, Q-44, Q-46)."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from hfao.ingest.body_offload import LocalBodyStore
from hfao.ingest.buffer import MemoryBuffer, file_dead_letters, replay_dead_letter
from hfao.ingest.flush import is_connection_error
from hfao.ingest.redact import Redactor
from hfao.ingest.server import IngestWriter
from hfao.schema.events import Observation

_TWO_THREADS = """
import random, string, sys, threading
from hfao.ingest.body_offload import LocalBodyStore

store = LocalBodyStore(sys.argv[1])
bodies = ["".join(random.choices(string.ascii_letters, k=200_000)) for _ in range(4)]
wrong = []

def work(n):
    for i in range(150):
        body = bodies[(n + i) % 4]
        uri = store.put(
            project_id="p", trace_id="t", observation_id=f"{n}-{i}", field="input", body=body
        )
        if store.get(uri) != body:
            wrong.append(uri)

threads = [threading.Thread(target=work, args=(n,)) for n in range(2)]
[t.start() for t in threads]
[t.join() for t in threads]
print("wrong", len(wrong))
"""

_T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _obs(i: int | str, *, project: str = "p", **fields: Any) -> Observation:
    defaults: dict[str, Any] = {
        "trace_id": "t1",
        "name": "chat",
        "type": "GENERATION",
        "start_time": _T0,
        "ingested_at": _T0,
    }
    return Observation(project_id=project, observation_id=f"o{i}", **{**defaults, **fields})


# --------------------------------------------------------------------------
# §6.6 — the body store under concurrency
# --------------------------------------------------------------------------


def test_two_threads_can_share_one_body_store(tmp_path: Path) -> None:
    """In a process of its own: a shared codec kills the interpreter."""
    r = subprocess.run(
        [sys.executable, "-c", _TWO_THREADS, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert (r.returncode, r.stdout.strip()) == (0, "wrong 0"), r.stderr[-2000:]


def test_a_body_can_be_read_while_another_worker_rewrites_it(tmp_path: Path) -> None:
    writer, reader = LocalBodyStore(tmp_path), LocalBodyStore(tmp_path)
    bodies = ["a" * 200_000, "b" * 200_000]

    def put(body: str) -> str:
        return writer.put(
            project_id="p", trace_id="t", observation_id="o", field="input", body=body
        )

    uri = put(bodies[0])
    stop = threading.Event()

    def rewrite() -> None:
        while not stop.is_set():
            put(bodies[1])
            put(bodies[0])

    thread = threading.Thread(target=rewrite)
    thread.start()
    try:
        for _ in range(1000):
            assert reader.get(uri) in bodies
    finally:
        stop.set()
        thread.join()
    assert [p.name for p in (tmp_path / "p" / "t").iterdir()] == ["o.input.json.zst"]


# --------------------------------------------------------------------------
# §6.5, Q-46 — card numbers beside other digits
# --------------------------------------------------------------------------

_CC = "[REDACTED:cc]"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("card 4111 1111 1111 1111 12/27 123", f"card {_CC} 12/27 123"),
        ("4111111111111111 1", f"{_CC} 1"),
        ("2 4111 1111 1111 1111", f"2 {_CC}"),
        ("4111-1111-1111-1111-12", f"{_CC}-12"),
        ("12 34 56 4111 1111 1111 1111", f"12 34 56 {_CC}"),
        ('{"content":"4111 1111 1111 1111 12/27"}', f'{{"content": "{_CC} 12/27"}}'),
        ("4111 1111 1111 1111 5500 0000 0000 0004", f"{_CC} {_CC}"),
        ("3782 822463 10005 10.1.2.3", f"{_CC} 10.1.2.3"),
        # Still not cards: a bad checksum, and small numbers in a row.
        ("order 4111 1111 1111 1112 12", "order 4111 1111 1111 1112 12"),
        ("41 11 11 11 11 11 11 11 12", "41 11 11 11 11 11 11 11 12"),
        ("4" * 40, "4" * 40),
    ],
)
def test_card_numbers_beside_other_digits_are_redacted(text: str, expected: str) -> None:
    assert Redactor().redact_text(text) == expected


# --------------------------------------------------------------------------
# §7.2, Q-44 — dead letters
# --------------------------------------------------------------------------


def test_an_overloaded_clickhouse_is_not_sent_every_row_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dsn = os.environ.get("HFAO_TEST_CLICKHOUSE_DSN")
    if not dsn:
        pytest.skip("HFAO_TEST_CLICKHOUSE_DSN not set")
    import clickhouse_connect
    import hfao.ingest.server as server_mod
    from hfao.storage.clickhouse_backend import ClickHouseBackend

    monkeypatch.setattr(server_mod, "_RETRY_DELAYS_S", (0.0, 0.0, 0.0))
    db = f"revb_{uuid.uuid4().hex[:8]}"
    admin: Any = clickhouse_connect.get_client(dsn=dsn.rsplit("/", 1)[0] + "/default")
    admin.command(f"CREATE DATABASE {db}")
    try:
        ch = ClickHouseBackend(dsn.rsplit("/", 1)[0] + f"/{db}")
        ch.init_schema()
        admin.command(f"SYSTEM STOP MERGES {db}.events")
        admin.command(
            f"ALTER TABLE {db}.events MODIFY SETTING "
            "parts_to_throw_insert = 1, parts_to_delay_insert = 0"
        )
        ch.write_events([_obs("first")])
        calls = 0
        real = ch.write_events

        def counted(events: list[Observation]) -> int:
            nonlocal calls
            calls += 1
            return real(events)

        monkeypatch.setattr(ch, "write_events", counted)
        buf = MemoryBuffer()
        writer = IngestWriter(backend=ch, buffer=buf)
        writer._flush([_obs(i) for i in range(50)], [])  # pyright: ignore[reportPrivateUsage]
        assert (calls, buf.dlq_size) == (4, 50)
        ch.close()
    finally:
        admin.command(f"DROP DATABASE {db}")
        admin.close()


@pytest.mark.parametrize(
    ("message", "unavailable"),
    [
        ("Code: 252. DB::Exception: Too many parts", True),
        ("Code: 241. DB::Exception: Memory limit (total) exceeded", True),
        ("Code: 241. DB::Exception: Memory limit (for query) exceeded", False),
        ("Code: 27. DB::Exception: Cannot parse input", False),
    ],
)
def test_server_state_errors_are_told_from_row_errors(message: str, unavailable: bool) -> None:
    from clickhouse_connect.driver.exceptions import DatabaseError

    assert is_connection_error(DatabaseError(message)) is unavailable


def test_two_replays_at_once_do_not_trip_over_each_other(tmp_path: Path) -> None:
    buf = MemoryBuffer(dlq_dir=tmp_path)
    for i in range(3):
        buf.put_dlq([_obs(i)], [])
    files = sorted(tmp_path.glob("*.msgpack"))
    ours = file_dead_letters(tmp_path)
    first = next(ours)
    files[0].unlink()  # the other replay finished this one after we read it,
    files[1].unlink()  # and this one before
    assert replay_dead_letter(first, lambda rows: ([], [], [])) == (1, 0)
    assert [letter.name for letter in ours] == [str(files[2])]
