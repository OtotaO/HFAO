"""Defects found reviewing the merged §16 ingest resolutions (Q-23, Q-44, Q-46)."""

from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path

from hfao.ingest.body_offload import LocalBodyStore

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
