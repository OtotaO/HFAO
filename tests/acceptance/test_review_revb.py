"""Defects found reviewing the merged §16 ingest resolutions (Q-23, Q-44, Q-46)."""

from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path

import pytest
from hfao.ingest.body_offload import LocalBodyStore
from hfao.ingest.redact import Redactor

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
