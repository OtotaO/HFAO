"""Defects found in the third review of the ingest plane (§7, §16 Q-58)."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import hfao.ingest.buffer as buffer_mod
import hfao.ingest.server as server_mod
import httpx
import pytest
from hfao.config import HFAOConfig
from hfao.ingest.buffer import MemoryBuffer
from hfao.ingest.server import create_app
from hfao.storage.duckdb_backend import DuckDBBackend

# --------------------------------------------------------------------------
# Q-58 — a Redis that answers, but slowly
# --------------------------------------------------------------------------


class _SlowBuffer(MemoryBuffer):
    """A buffer server whose every check takes ``delay`` seconds."""

    durable = True
    delay = 0.1

    def near_full(self) -> bool:
        time.sleep(self.delay)
        return super().near_full()


def test_requests_do_not_queue_up_behind_a_slow_redis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    turn = 0.55
    assert server_mod._REQUEST_TURN_S == buffer_mod._SOCKET_TIMEOUT_S  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(server_mod, "_REQUEST_TURN_S", turn)
    db = DuckDBBackend(":memory:")
    db.init_schema()
    buffer = _SlowBuffer()
    config = HFAOConfig(
        bodies_path=str(tmp_path / "bodies"), control_plane_dsn=f"sqlite:///{tmp_path / 'c.db'}"
    )
    app = create_app(backend=db, buffer=buffer, config=config)
    span = (
        '{"resourceSpans":[{"scopeSpans":[{"spans":[{"traceId":"%032x","spanId":"%016x",'
        '"name":"chat","startTimeUnixNano":"1700000000000000000"}]}]}]}'
    )

    async def post(client: httpx.AsyncClient, i: int) -> tuple[httpx.Response, float]:
        started = time.monotonic()
        response = await client.post(
            "/v1/traces",
            content=span % (i + 1, i + 1),
            headers={"content-type": "application/json"},
        )
        return response, time.monotonic() - started

    async def run() -> list[tuple[httpx.Response, float]]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://x") as client:
            await post(client, 99)  # whatever is set up once
            buffer.drain(0)
            answers = await asyncio.gather(*(post(client, i) for i in range(40)))
            # Nobody waits any more, so the next one is served.
            assert (await post(client, 98))[0].status_code == 200
            return answers

    answers = asyncio.run(run())
    refused = [r for r, _ in answers if r.status_code != 200]
    assert len(refused) > 20  # 40 checks alone take 4 s
    assert {(r.status_code, r.headers["retry-after"]) for r in refused} == {(503, "1")}
    assert max(took for _, took in answers) < 3  # two turns, plus slack; was 8 s
    # What was refused was not stored: a client that repeats it adds no copy.
    stored, _ = buffer.drain(0)
    assert len(stored) == len(answers) - len(refused) + 1
