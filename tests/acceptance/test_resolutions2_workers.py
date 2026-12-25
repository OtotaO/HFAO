"""The answers to §16 Q-52, Q-53, Q-57 and Q-59, as the background workers
and the storage backends implement them.

ClickHouse and Postgres variants need HFAO_TEST_CLICKHOUSE_DSN and
HFAO_TEST_POSTGRES_DSN.
"""

from __future__ import annotations

import http.server
import json
import os
import random
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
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
from hfao.compute.monitor import MonitorEngine, MonitorWorker, create_monitor, http_webhook
from hfao.compute.worker import (
    CausalAttributionWorker,
    JudgeBudget,
    JudgeLimitError,
    ProjectRegistrar,
    WorkerSet,
)
from hfao.config import HFAOConfig
from hfao.schema.events import CostBreakdown, Observation, TokenUsage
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
    # Beside the database of the DSN, which another test run does not share.
    name = f"{urlparse(_CH_DSN).path.strip('/') or 'default'}_workers2"
    admin = ClickHouseBackend(_CH_DSN)
    _command(admin, f"DROP DATABASE IF EXISTS {name} SYNC")
    _command(admin, f"CREATE DATABASE {name}")
    admin.close()
    b = ClickHouseBackend(urlparse(_CH_DSN)._replace(path=f"/{name}").geturl())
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


# --------------------------------------------------------------------------- #
# Q-53: costs of purged dates
# --------------------------------------------------------------------------- #

_DAY = datetime(2026, 4, 10, tzinfo=timezone.utc)
_Totals = dict[Any, tuple[float, int, int]]


def _obs(oid: str, at: datetime = _DAY, **kw: Any) -> Observation:
    return Observation(
        **{
            "project_id": "p1", "trace_id": "t1", "observation_id": oid, "name": "step",
            "type": "GENERATION", "start_time": at, "ingested_at": at, "event_version": 1,
            "usage": TokenUsage(total_tokens=10), "cost": CostBreakdown(total_cost_usd=1.0),
            **kw,
        }
    )


def _hour(n: float) -> datetime:
    return _DAY + timedelta(hours=n)


def _costs(b: StorageBackend, by: str = "date", project: str = "p1") -> _Totals:
    """``{key: (cost, tokens, calls)}``, without a refresh."""
    rows = b.cost_rollup(
        project, date_from=_hour(-240), date_to=_hour(240), group_by=[by]
    )
    return {
        r[by]: (round(r["total_cost_usd"], 6), int(r["total_tokens"]), int(r["call_count"]))
        for r in rows
    }


def _refreshed(b: StorageBackend) -> tuple[float, int, int]:
    """The totals of ``_DAY`` after a refresh."""
    b.refresh_cost_rollup()
    return _costs(b).get(_DAY.date(), (0.0, 0, 0))


class _Model:
    """What the costs must be: the purged calls plus the stored ones."""

    def __init__(self) -> None:
        self.stored: dict[str, Observation] = {}
        self.purged: list[Observation] = []

    def purge(self, before: datetime) -> None:
        old = [k for k, o in self.stored.items() if o.start_time < before]
        self.purged += [self.stored.pop(k) for k in old]

    def costs(self, key: Callable[[Observation], Any]) -> _Totals:
        sums: dict[Any, list[float]] = defaultdict(lambda: [0.0, 0, 0])
        for o in [*self.stored.values(), *self.purged]:
            for i, x in enumerate((o.cost.total_cost_usd, o.usage.total_tokens, 1)):
                sums[key(o)][i] += x
        return {k: (round(c, 6), int(t), int(n)) for k, (c, t, n) in sums.items()}


@pytest.mark.parametrize("seed", range(4))
def test_costs_are_the_purged_plus_the_stored_calls(
    backend: StorageBackend, seed: int
) -> None:
    rng = random.Random(seed)
    model = _Model()
    ids = 0

    def new_event() -> Observation:
        nonlocal ids
        ids += 1
        return variant(f"o{ids}", _hour(rng.uniform(0, 96)), 1)

    def variant(oid: str, at: datetime, version: int) -> Observation:
        return _obs(
            oid, at.replace(microsecond=0), event_version=version,
            # Whatever the client's or the buffer's delay was.
            ingested_at=_hour(rng.uniform(-100, 300)),
            user_id=rng.choice([None, "", "u1", "u2"]),
            cost=CostBreakdown(total_cost_usd=rng.randrange(1000) / 100),
            usage=TokenUsage(total_tokens=rng.randrange(100)),
        )

    for _ in range(45):
        action = rng.random()
        if action < 0.45:
            batch = [new_event() for _ in range(rng.randrange(1, 6))]
        elif action < 0.65 and model.stored:
            # A new version, or the same one again; it may move within its hour.
            o = rng.choice(list(model.stored.values()))
            hour = o.start_time.replace(minute=0, second=0)
            at = hour + timedelta(seconds=rng.randrange(3600))
            batch = [variant(o.observation_id, at, o.event_version + 1)]
        elif action < 0.75 and model.purged:
            batch = [rng.choice(model.purged)]  # delivered again: counted again
        else:
            batch = []
        if batch:
            backend.write_events(batch)
            model.stored |= {o.observation_id: o for o in batch}
        elif action > 0.8:
            before = _hour(rng.uniform(0, 100))
            backend.purge_old("p1", before=before)
            model.purge(before)
        else:
            backend.refresh_cost_rollup()
        if rng.random() < 0.5:
            backend.refresh_cost_rollup()
            assert _costs(backend) == model.costs(lambda o: o.start_time.date())
            assert _costs(backend, "user_id") == model.costs(lambda o: o.user_id or "")
    assert model.purged


def test_nothing_is_lost_or_doubled_while_purges_and_writes_race(
    backend: StorageBackend,
) -> None:
    backend.write_events([_obs(f"a{i}", _hour(i % 24)) for i in range(200)])
    backends = [backend, backend]
    if isinstance(backend, ClickHouseBackend):
        backends = [
            ClickHouseBackend(backend._dsn)  # pyright: ignore[reportPrivateUsage]
            for _ in range(2)
        ]
    errors: list[BaseException] = []
    writing = threading.Event()

    def guarded(work: Callable[[], None]) -> threading.Thread:
        def run() -> None:
            try:
                work()
            except BaseException as e:  # noqa: BLE001 — reported by the test
                errors.append(e)

        t = threading.Thread(target=run)
        t.start()
        return t

    def purge(b: StorageBackend) -> Callable[[], None]:
        def work() -> None:
            while not writing.is_set():
                b.purge_old("p1", before=_hour(30))
                b.refresh_cost_rollup()

        return work

    purgers = [guarded(purge(b)) for b in backends]
    seen = [0]
    for i in range(25):
        # Written later than it claims, as after a wait in the buffer.
        backend.write_events([_obs(f"late{i}", _hour(i % 24))])
        seen.append(_costs(backend).get(_DAY.date(), (0, 0, 0))[2])
    writing.set()
    for t in purgers:
        t.join()
    assert not errors
    if isinstance(backend, ClickHouseBackend):  # DuckDB shows the last refresh
        assert seen[1:] == list(range(201, 226))
    assert _refreshed(backend) == (225.0, 2250, 225)
    backend.purge_old("p1", before=_hour(30))
    assert _refreshed(backend) == (225.0, 2250, 225)
    for b in backends:
        if b is not backend:
            b.close()


@pytest.mark.parametrize("step", [0, 1, 2])
def test_an_interrupted_clickhouse_purge_is_finished_by_the_next(
    step: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The mark, the saved costs and the deletion are separate statements."""
    b = _clickhouse()
    b.write_events([_obs("a"), _obs("b", _hour(20))])
    client: Any = b._connect()  # pyright: ignore[reportPrivateUsage]
    real, done = client.command, [0]

    def command(sql: str, **kw: Any) -> Any:
        if "events" in sql:
            if done[0] == step:
                raise OSError("connection lost")
            done[0] += 1
        return real(sql, **kw)

    with monkeypatch.context() as m:
        m.setattr(b, "_connect", lambda **_: client)
        m.setattr(client, "command", command)
        with pytest.raises(OSError):
            b.purge_old("p1", before=_hour(10))
    assert _refreshed(b) == (2.0, 20, 2)
    b.write_events([_obs("late")])
    b.purge_old("p1", before=_hour(5))
    assert _refreshed(b) == (3.0, 30, 3)
    _command(b, "ALTER TABLE events DELETE WHERE 0")
    assert [o.observation_id for o in b.get_trace("p1", "t1")] == ["b"]
    b.close()


def test_costs_of_projects_stay_apart(backend: StorageBackend) -> None:
    for project in ("p1", "p", "1", "purged", ""):
        backend.write_events([_obs("a", project_id=project)])
    backend.purge_old("p", before=_hour(48))
    backend.purge_old("", before=_hour(48))
    backend.write_events([_obs("late", project_id="p")])
    backend.refresh_cost_rollup()
    for project, calls in (("p1", 1), ("p", 2), ("1", 1), ("purged", 1), ("", 1)):
        assert _costs(backend, project=project)[_DAY.date()][2] == calls


def test_a_duckdb_file_from_before_keeps_its_history(tmp_path: Path) -> None:
    """It holds only the totals of purged dates, and some of their events."""
    path = tmp_path / "hfao.duckdb"
    b = DuckDBBackend(path)
    b.init_schema()
    b.write_events([_obs("am", user_id="u1"), _obs("pm", _hour(20)), _obs("gone", _hour(-48))])
    b.refresh_cost_rollup()
    con = b._con  # pyright: ignore[reportPrivateUsage]
    con.execute("DROP TABLE cost_daily_purged")
    con.execute("DELETE FROM events WHERE observation_id <> 'pm'")
    b.close()

    for _ in range(2):  # an upgrade happens once, however often it starts
        b = DuckDBBackend(path)
        b.init_schema()
        assert _refreshed(b) == (2.0, 20, 2)
        assert _costs(b)[_hour(-48).date()] == (1.0, 10, 1)
        b.close()
    b = DuckDBBackend(path)
    b.init_schema()
    b.write_events([_obs("late")])
    b.purge_old("p1", before=_hour(48))
    assert _refreshed(b) == (3.0, 30, 3)
    b.close()


def test_clickhouse_history_from_before_is_kept() -> None:
    """Older releases saved a date's whole costs, or nothing at all."""
    b = _clickhouse()
    view_only, half = _hour(-48), _DAY
    b.write_events([_obs("x", view_only), _obs("am", half), _obs("pm", _hour(20))])
    saved_at = _hour(100)
    run = f"{int(saved_at.timestamp()) * 10**9:020d}{'a' * 32}"
    _command(
        b,
        "INSERT INTO cost_daily_mv SELECT concat(char(0), 'purged', char(0), "
        f"'{run}', char(0), 'p1'), date, user_id, agent_id, model, prompt_name, "
        "total_cost_usd, total_tokens, call_count FROM cost_daily_mv "
        f"WHERE date = '{half.date()}'",
    )
    _command(b, "ALTER TABLE events DELETE WHERE observation_id != 'pm'")
    b.init_schema()  # the upgraded server starts
    b.init_schema()
    want = {view_only.date(): (1.0, 10, 1), half.date(): (2.0, 20, 2)}
    assert _costs(b) == want
    b.write_events([_obs("l1", view_only), _obs("l2", half, ingested_at=_hour(101))])
    want = {view_only.date(): (2.0, 20, 2), half.date(): (3.0, 30, 3)}
    assert _costs(b) == want
    for _ in range(2):
        b.purge_old("p1", before=_hour(48))
        assert _costs(b) == want
    b.close()


# --------------------------------------------------------------------------- #
# Q-57: projects that exist only in events
# --------------------------------------------------------------------------- #


def _wait(check: Callable[[], Any], timeout: float = 20.0) -> Any:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        got = check()
        if got:
            return got
        time.sleep(0.02)
    raise AssertionError("condition not reached in time")


def test_projects_in_events_are_registered_while_no_key_exists(
    backend: StorageBackend, control: ControlPlane
) -> None:
    registrar = ProjectRegistrar(backend, control)
    registrar.tick()
    assert control.project_ids() == set()
    backend.write_events([_obs("a", project_id="found"), _obs("a", project_id="org/app")])
    registrar.tick()
    registrar.tick()
    [workspace] = control.list_workspaces()
    assert workspace["slug"] == "default"
    assert {p["id"] for p in control.list_projects(workspace["id"])} == {"found", "org/app"}

    _, key = control.issue_api_key(workspace_id=workspace["id"], role="owner", name="k")
    backend.write_events([_obs("a", project_id="later")])
    registrar.tick()
    assert "later" not in control.project_ids()
    # Ingest is open again without a live key.
    control.revoke_api_key(key["id"])
    registrar.tick()
    assert "later" in control.project_ids()


def test_odd_project_ids_do_not_stop_the_others(
    backend: StorageBackend, control: ControlPlane, caplog: pytest.LogCaptureFixture
) -> None:
    rng = random.Random(1)
    long = "".join(rng.choice("abcdefghijklmnop0123456789") for _ in range(20_000))
    odd = ["", "a\0b", long, "../x", "a'b\\", "%s", "\u00e9\U0001f600", "z"]
    backend.write_events([_obs("a", project_id=p) for p in odd])
    registrar = ProjectRegistrar(backend, control)
    for _ in range(3):
        registrar.tick()
    known = control.project_ids()
    assert set(odd[3:]) <= known
    assert "" not in known
    refused = {"a\0b", long} - known
    assert caplog.text.count("cannot register project") == len(refused)


def test_the_worker_set_serves_a_project_that_only_has_events(
    duck: DuckDBBackend, sqlite: ControlPlane
) -> None:
    for project in ("only-events", "a\0b", "x" * 5000):
        duck.write_events(_failing("t1", project))
    workers = WorkerSet(duck, sqlite, HFAOConfig(auto_judge_daily_limit=0))
    workers.start()
    try:
        # Its first pass already covers the project.
        _wait(lambda: duck.get_causal_edges("only-events", "t1"))
        create_monitor(
            sqlite, project_id="only-events", name="m", nl_description="x",
            threshold=0, operator="gt", window="1h",
        )
        sqlite.upsert_retention_policy(project_id="only-events")
    finally:
        workers.stop()


def test_a_control_plane_failure_refuses_no_project(
    duck: DuckDBBackend, sqlite: ControlPlane, monkeypatch: pytest.MonkeyPatch
) -> None:
    duck.write_events([_obs("a")])
    registrar = ProjectRegistrar(duck, sqlite)

    def down(*_: Any) -> Any:
        raise OSError("database is down")

    with monkeypatch.context() as m:
        real, calls = sqlite.project_ids, [0]

        def once() -> set[str]:
            calls[0] += 1
            return real() if calls[0] == 1 else down()

        m.setattr(sqlite, "ensure_project", down)
        m.setattr(sqlite, "project_ids", once)
        with pytest.raises(OSError):
            registrar.tick()
    registrar.tick()
    assert sqlite.project_ids() == {"p1"}


# --------------------------------------------------------------------------- #
# Q-59: webhook deliveries cut short by a restart
# --------------------------------------------------------------------------- #

_A, _B, _C = "http://a.example/x: y", "http://b.example/", "http://c.example/"


class _Killed(BaseException):
    """The process ends here."""


class _Receiver:
    """Takes deliveries; ``fail`` maps a URL to its error, or to its exception."""

    def __init__(self, **fail: Any) -> None:
        self.got: list[tuple[str, dict[str, Any]]] = []
        self.fail: dict[str, Any] = fail

    def __call__(self, url: str, payload: dict[str, Any]) -> tuple[bool, str | None]:
        self.got.append((url, payload))
        error = self.fail.get(url)
        if isinstance(error, BaseException):
            raise error
        return error is None, error


def _monitor(cp: ControlPlane, *channels: str) -> dict[str, Any]:
    cp.ensure_project("p1")
    return create_monitor(
        cp, project_id="p1", name="M", nl_description="all calls", threshold=0.1 + 0.2,
        operator="gt", window="1h", channels=list(channels),
    )


def _cut_short(duck: DuckDBBackend, cp: ControlPlane, at: str, *channels: str) -> _Receiver:
    """A worker that is killed while it delivers to ``at``."""
    now = datetime.now(timezone.utc)
    duck.write_events([_obs(f"o{i}", now, trace_id="t") for i in range(3)])
    receiver = _Receiver(**{at: _Killed()})
    with pytest.raises(_Killed):
        MonitorEngine(duck, cp, webhook=receiver).evaluate(_monitor(cp, *channels))
    return receiver


def _start(duck: DuckDBBackend, cp: ControlPlane, webhook: Any) -> MonitorWorker:
    """What a new process does first."""
    worker = MonitorWorker(MonitorEngine(duck, cp, webhook=webhook))
    worker.tick()
    return worker


def _outcome(cp: ControlPlane) -> tuple[list[str], list[str]]:
    [alert] = cp.list_alerts(project_id="p1")
    return json.loads(alert["channels_notified"]), json.loads(alert["delivery_errors"])


def test_unfinished_deliveries_are_sent_once_more(
    duck: DuckDBBackend, control: ControlPlane
) -> None:
    first = _cut_short(duck, control, _B, _A, _B, _C)
    assert _outcome(control) == ([_A], [f"{u}: delivery not finished" for u in (_B, _C)])

    second = _Receiver(**{_C: "HTTP 500"})
    worker = _start(duck, control, second)
    assert [url for url, _ in second.got] == [_B, _C]
    payload = first.got[0][1]
    assert all(json.dumps(p) == json.dumps(payload) for _, p in second.got)
    assert _outcome(control) == ([_A, _B], [f"{_C}: HTTP 500"])

    worker.tick()
    _start(duck, control, second)
    assert len(second.got) == 2


def test_a_second_try_that_is_cut_short_is_the_last(
    duck: DuckDBBackend, control: ControlPlane
) -> None:
    _cut_short(duck, control, _A, _A, _B)
    with pytest.raises(_Killed):
        _start(duck, control, _Receiver(**{_A: _Killed()}))
    third = _Receiver()
    _start(duck, control, third)
    # Only the channel that has not had its second try yet.
    assert [url for url, _ in third.got] == [_B]
    [again] = _outcome(control)[1]
    assert again == f"{_A}: delivery not finished, sent again after a restart"
    _start(duck, control, third)
    assert len(third.got) == 1


def test_old_alerts_stay_as_they_are(duck: DuckDBBackend, control: ControlPlane) -> None:
    monitor = _monitor(control, _A)
    unfinished = [f"{_A}: delivery not finished"]
    receiver = _Receiver()
    for age, sent in ((61, 0), (59, 1)):
        fired_at = datetime.now(timezone.utc) - timedelta(minutes=age)
        control.record_alert(
            project_id="p1", monitor_id=monitor["id"], fired_at=fired_at.isoformat(),
            actual_value=1, threshold=0, operator="gt", message="m",
            delivery_errors=unfinished,
        )
        _start(duck, control, receiver)
        assert len(receiver.got) == sent
    errors = [json.loads(a["delivery_errors"]) for a in control.list_alerts(project_id="p1")]
    assert errors == [[], unfinished]


def test_workers_that_start_together_send_once(
    duck: DuckDBBackend, control: ControlPlane, control_dsn: str
) -> None:
    channels = [f"http://{i}.example/" for i in range(5)]
    _cut_short(duck, control, channels[0], *channels)
    receiver = _Receiver()
    planes = [ControlPlane(control_dsn) for _ in range(4)]
    barrier = threading.Barrier(len(planes))

    def start(cp: ControlPlane) -> None:
        barrier.wait()
        MonitorEngine(duck, cp, webhook=receiver).resend_unfinished()

    threads = [threading.Thread(target=start, args=(cp,)) for cp in planes]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(url for url, _ in receiver.got) == channels
    delivered, errors = _outcome(control)
    assert (sorted(delivered), errors) == (channels, [])
    for cp in planes:
        cp.close()


def test_a_worker_that_joins_during_a_second_try_loses_no_outcome(
    duck: DuckDBBackend, control: ControlPlane, control_dsn: str
) -> None:
    """The first worker's channel is still being sent when the second one starts."""
    _cut_short(duck, control, _A, _A, _B)
    other = ControlPlane(control_dsn)
    sent: list[str] = []

    def second(url: str, _payload: dict[str, Any]) -> tuple[bool, str | None]:
        sent.append(url)
        return True, None

    def first(url: str, _payload: dict[str, Any]) -> tuple[bool, str | None]:
        sent.append(url)
        MonitorEngine(duck, other, webhook=second).resend_unfinished()
        return True, None

    MonitorEngine(duck, control, webhook=first).resend_unfinished()
    other.close()
    assert sent == [_A, _B]
    assert _outcome(control) == ([_B, _A], [])


def test_a_stop_leaves_the_rest_for_the_next_start(
    duck: DuckDBBackend, sqlite: ControlPlane
) -> None:
    _cut_short(duck, sqlite, _A, _A, _B)
    stop = threading.Event()
    sent: list[str] = []

    def webhook(url: str, _payload: dict[str, Any]) -> tuple[bool, str | None]:
        sent.append(url)
        stop.set()
        return True, None

    engine = MonitorEngine(duck, sqlite, webhook=webhook)
    engine.resend_unfinished(stop=stop)
    assert _outcome(sqlite) == ([_A], [f"{_B}: delivery not finished"])
    engine.resend_unfinished()
    assert sent == [_A, _B]


def test_a_second_try_checks_the_address(
    duck: DuckDBBackend, sqlite: ControlPlane, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An address that was allowed when the monitor was made may not be now."""
    monkeypatch.setenv("HFAO_WEBHOOK_ALLOW_PRIVATE", "true")
    url = "http://127.0.0.1:9/"
    _cut_short(duck, sqlite, url, url)
    monkeypatch.delenv("HFAO_WEBHOOK_ALLOW_PRIVATE")
    _start(duck, sqlite, http_webhook)
    [error] = _outcome(sqlite)[1]
    assert error.startswith(url)
    assert "HFAO_WEBHOOK_ALLOW_PRIVATE" in error
