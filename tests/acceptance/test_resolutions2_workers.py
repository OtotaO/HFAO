"""The answers to §16 Q-52, Q-53, Q-57 and Q-59, as the background workers
and the storage backends implement them.

ClickHouse and Postgres variants need HFAO_TEST_CLICKHOUSE_DSN and
HFAO_TEST_POSTGRES_DSN.
"""

from __future__ import annotations

import http.server
import os
import threading
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import hfao.compute.worker as worker_mod
import pytest
from hfao.compute.causal.judge import (
    AnthropicJudge,
    HFJudge,
    JudgeHypothesis,
    OpenAIJudge,
    count_requests,
)
from hfao.compute.worker import CausalAttributionWorker, JudgeBudget, JudgeLimitError
from hfao.config import HFAOConfig
from hfao.schema.events import Observation
from hfao.storage import StorageBackend
from hfao.storage.clickhouse_backend import ClickHouseBackend
from hfao.storage.control_plane import ControlPlane
from hfao.storage.duckdb_backend import DuckDBBackend
from msgspec.structs import replace

_CH_DSN = os.environ.get("HFAO_TEST_CLICKHOUSE_DSN")
_PG_DSN = os.environ.get("HFAO_TEST_POSTGRES_DSN")
_NOW = datetime.now(timezone.utc)
_REPO = Path(__file__).resolve().parents[2]


def _command(b: StorageBackend, sql: str) -> Any:
    """Run ``sql`` on ClickHouse, waiting for mutations."""
    client: Any = b._client  # type: ignore[attr-defined]  # tests reach into the backend
    return client.command(sql, settings={"mutations_sync": 1})


def _clickhouse() -> ClickHouseBackend:
    """A backend on a new database of its own."""
    if not _CH_DSN:
        pytest.skip("HFAO_TEST_CLICKHOUSE_DSN not set")
    admin = ClickHouseBackend(_CH_DSN)
    _command(admin, "DROP DATABASE IF EXISTS hfao_workers2 SYNC")
    _command(admin, "CREATE DATABASE hfao_workers2")
    admin.close()
    b = ClickHouseBackend(urlparse(_CH_DSN)._replace(path="/hfao_workers2").geturl())
    b.init_schema()
    return b


@pytest.fixture
def duck() -> Iterator[DuckDBBackend]:
    b = DuckDBBackend(":memory:")
    b.init_schema()
    yield b
    b.close()


@pytest.fixture(params=["duckdb", "clickhouse"])
def backend(request: pytest.FixtureRequest) -> Iterator[StorageBackend]:
    if request.param == "duckdb":
        yield request.getfixturevalue("duck")
        return
    b = _clickhouse()
    yield b
    b.close()


@pytest.fixture(params=["sqlite", "postgres"])
def control_dsn(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[str]:
    """An empty control plane."""
    if request.param == "sqlite":
        yield f"sqlite:///{tmp_path / 'cp.db'}"
        return
    if not _PG_DSN:
        pytest.skip("HFAO_TEST_POSTGRES_DSN not set")
    import psycopg

    with psycopg.connect(_PG_DSN, autocommit=True) as con:
        con.execute("DROP SCHEMA IF EXISTS hfao_workers2 CASCADE")
        con.execute("CREATE SCHEMA hfao_workers2")
        yield f"{_PG_DSN}?options=-csearch_path%3Dhfao_workers2"
        con.execute("DROP SCHEMA hfao_workers2 CASCADE")


@pytest.fixture
def control(control_dsn: str) -> Iterator[ControlPlane]:
    c = ControlPlane(control_dsn)
    c.init_schema()
    yield c
    c.close()


@pytest.fixture
def sqlite(tmp_path: Path) -> Iterator[ControlPlane]:
    c = ControlPlane(f"sqlite:///{tmp_path / 'cp.db'}")
    c.init_schema()
    yield c
    c.close()


def _failing(trace: str, project: str = "p1") -> list[Observation]:
    """Two spans, so that Stage 1 always finds an edge."""
    at = _NOW - timedelta(minutes=5)
    return [
        Observation(
            project_id=project, trace_id=trace, observation_id=oid,
            parent_observation_id=parent, name="step", type="AGENT", start_time=at,
            ingested_at=at, status=status, event_version=1,
        )
        for oid, parent, status in (("root", None, "ok"), ("child", "root", "error"))
    ]


# --------------------------------------------------------------------------- #
# Q-52: the daily limit of automatic judge calls
# --------------------------------------------------------------------------- #


def test_daily_limit_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    name = "HFAO_AUTO_JUDGE_DAILY_LIMIT"
    monkeypatch.delenv(name, raising=False)
    assert HFAOConfig.from_env().auto_judge_daily_limit == 200
    for raw, value in (("", 200), ("0", 0), ("7", 7)):
        monkeypatch.setenv(name, raw)
        assert HFAOConfig.from_env().auto_judge_daily_limit == value
    for raw in ("-1", "many", "1.5"):
        monkeypatch.setenv(name, raw)
        with pytest.raises(ValueError, match=name):
            HFAOConfig.from_env()


def test_deployments_pass_the_daily_limit_on() -> None:
    line = "HFAO_AUTO_JUDGE_DAILY_LIMIT: ${HFAO_AUTO_JUDGE_DAILY_LIMIT:-200}"
    for name in ("docker-compose.yml", "docker-compose.clickhouse.yml"):
        assert (_REPO / name).read_text().count(line) == 1
    helm = (_REPO / "helm/hfao/templates/_helpers.tpl").read_text()
    assert "- name: HFAO_AUTO_JUDGE_DAILY_LIMIT\n" in helm


class _Judge:
    """Blames the failing child, except for the traces in ``broken``."""

    model = "fake"

    def __init__(self, *broken: str) -> None:
        self.calls: list[str] = []
        self._broken = broken

    def attribute(self, observations: Any, candidates: Any) -> list[JudgeHypothesis]:
        trace = observations[0].trace_id
        self.calls.append(trace)
        if trace in self._broken:
            raise OSError("provider down")
        return [JudgeHypothesis("child", 0.9, "because")]


def _methods(b: StorageBackend, trace: str) -> set[str]:
    return {e.method for e in b.get_causal_edges("p1", trace)}


def test_past_the_limit_traces_get_the_other_stages(
    duck: DuckDBBackend,
    sqlite: ControlPlane,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    judge = _Judge("t0")
    monkeypatch.setattr(worker_mod, "select_usable_judge", lambda _cfg: judge)
    sqlite.ensure_project("p1")
    traces = [f"t{i}" for i in range(14)]
    for t in traces:
        duck.write_events(_failing(t))
    worker = CausalAttributionWorker(duck, sqlite, HFAOConfig(auto_judge_daily_limit=3))
    for _ in range(4):
        worker.tick()
    # The failed call counts too, and no trace waits for a judge.
    assert judge.calls == sorted(traces)[:3]
    assert all("STATIC" in _methods(duck, t) for t in traces)
    assert [t for t in traces if "LLM_JUDGE" in _methods(duck, t)] == judge.calls[1:]
    assert caplog.text.count("HFAO_AUTO_JUDGE_DAILY_LIMIT") == 1

    class Tomorrow(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> Any:
            return datetime.now(tz) + timedelta(days=1)

    # The next day new traces are judged again; the skipped ones are done.
    day = timedelta(days=1)
    late = [replace(o, start_time=o.start_time + day) for o in _failing("t99")]
    monkeypatch.setattr(worker_mod, "datetime", Tomorrow)
    duck.write_events(late)
    worker.tick()
    assert judge.calls[3:] == ["t99"]


def test_zero_turns_automatic_judging_off(
    duck: DuckDBBackend,
    sqlite: ControlPlane,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    judge = _Judge()
    monkeypatch.setattr(worker_mod, "select_usable_judge", lambda _cfg: judge)
    sqlite.ensure_project("p1")
    duck.write_events(_failing("t1"))
    CausalAttributionWorker(duck, sqlite, HFAOConfig(auto_judge_daily_limit=0)).tick()
    assert (judge.calls, _methods(duck, "t1")) == ([], {"STATIC"})
    assert "limit" not in caplog.text


@pytest.fixture
def provider() -> Iterator[tuple[str, list[str]]]:
    """A provider that answers 503, which the SDKs retry: ``(url, requests)``."""
    seen: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            seen.append(self.path)
            self.send_response(503)
            self.send_header("retry-after-ms", "1")
            self.send_header("content-length", "0")
            self.end_headers()

        def log_message(self, *_: Any) -> None: ...

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", seen
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("sdk", ["anthropic", "openai"])
def test_retries_inside_the_sdk_count(
    sdk: str, provider: tuple[str, list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip(sdk)
    url, seen = provider
    monkeypatch.setenv(f"{sdk.upper()}_API_KEY", "k")
    monkeypatch.setenv(f"{sdk.upper()}_BASE_URL", url)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    judge = AnthropicJudge("m") if sdk == "anthropic" else OpenAIJudge("m")
    budget = JudgeBudget(2)
    count_requests(judge, budget.spend)
    with pytest.raises(Exception):  # noqa: B017 — the SDK's own error type
        judge.complete(system="s", user="u")
    assert len(seen) == 2  # of the three attempts the SDK makes
    assert budget.spent()


def test_hugging_face_calls_count() -> None:
    judge = HFJudge("m")
    count_requests(judge, JudgeBudget(0).spend)
    with pytest.raises(JudgeLimitError):
        judge.complete(system="s", user="u")
