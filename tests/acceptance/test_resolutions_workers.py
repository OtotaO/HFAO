"""SPEC §16 resolutions on running HFAO: Q-28 (background workers), Q-25 (one
process owns DuckDB) and the §10.2 "Re-run causal attribution" button.

Storage tests run on DuckDB and, with ``HFAO_TEST_CLICKHOUSE_DSN`` set, on a
live ClickHouse. The process tests start the real commands.
"""

from __future__ import annotations

import asyncio
import importlib
import logging
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import hfao.compute.worker as worker_mod
import httpx
import pytest
from hfao import services
from hfao.cli import app as cli_app
from hfao.compute.causal.pipeline import AttributionResult
from hfao.compute.monitor import MonitorEngine, MonitorWorker
from hfao.compute.worker import CausalAttributionWorker, WorkerSet
from hfao.config import HFAOConfig
from hfao.schema.causal import CausalEdge
from hfao.schema.events import CostBreakdown, Observation
from hfao.schema.scores import Score
from hfao.storage import StorageBackend
from hfao.storage.clickhouse_backend import ClickHouseBackend
from hfao.storage.control_plane import ControlPlane
from hfao.storage.duckdb_backend import DuckDBBackend
from opentelemetry.proto.collector.trace.v1 import trace_service_pb2
from typer.testing import CliRunner

REPO = Path(__file__).resolve().parents[2]
_CH_DSN = os.environ.get("HFAO_TEST_CLICKHOUSE_DSN")
_NOW = datetime.now(timezone.utc)


def _clickhouse_dsn(database: str) -> str:
    """The DSN of a new database of its own."""
    if not _CH_DSN:
        pytest.skip("HFAO_TEST_CLICKHOUSE_DSN not set")
    admin = ClickHouseBackend(_CH_DSN)
    client: Any = admin._client  # pyright: ignore[reportPrivateUsage]
    client.command(f"DROP DATABASE IF EXISTS {database} SYNC")
    client.command(f"CREATE DATABASE {database}")
    admin.close()
    return urlparse(_CH_DSN)._replace(path=f"/{database}").geturl()


@pytest.fixture(params=["duckdb", "clickhouse"])
def backend(request: pytest.FixtureRequest) -> Iterator[StorageBackend]:
    b: StorageBackend = (
        DuckDBBackend(":memory:")
        if request.param == "duckdb"
        else ClickHouseBackend(_clickhouse_dsn("hfao_workers"))
    )
    b.init_schema()
    yield b
    b.close()


@pytest.fixture
def duck() -> Iterator[DuckDBBackend]:
    b = DuckDBBackend(":memory:")
    b.init_schema()
    yield b
    b.close()


@pytest.fixture
def control(tmp_path: Path) -> Iterator[ControlPlane]:
    c = ControlPlane(f"sqlite:///{tmp_path / 'cp.db'}")
    c.init_schema()
    yield c
    c.close()


@pytest.fixture(autouse=True)
def no_judge_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)


def _obs(
    trace: str,
    oid: str = "root",
    *,
    project: str = "p1",
    age: timedelta = timedelta(minutes=5),
    parent: str | None = None,
    status: Any = "error",
    version: int = 1,
) -> Observation:
    """A span that started and was stored ``age`` ago."""
    at = _NOW - age
    return Observation(
        project_id=project,
        trace_id=trace,
        observation_id=oid,
        parent_observation_id=parent,
        name="step",
        type="AGENT",
        start_time=at,
        ingested_at=at,
        status=status,
        cost=CostBreakdown(total_cost_usd=0.5),
        event_version=version,
    )


def _family(trace: str, **kw: Any) -> list[Observation]:
    """Two spans, so that Stage 1 always finds an edge."""
    return [_obs(trace, status="ok", **kw), _obs(trace, "child", parent="root", **kw)]


def _failures(b: StorageBackend, project: str = "p1", limit: int = 50) -> list[str]:
    found = b.unattributed_failures(
        project,
        since=_NOW - timedelta(hours=24),
        quiet_since=_NOW - timedelta(seconds=60),
        stalled_since=_NOW - timedelta(minutes=10),
        limit=limit,
    )
    return list(found)


# --------------------------------------------------------------------------- #
# Q-28: which traces are attributed
# --------------------------------------------------------------------------- #


def test_failures_are_the_section_8_1_triggers(backend: StorageBackend) -> None:
    minute = timedelta(minutes=1)
    backend.write_events(
        [
            _obs("error", age=5 * minute),
            _obs("low-score", status="ok", age=6 * minute),
            _obs("good-score", status="ok"),
            _obs("other-score", status="ok"),
            _obs("fine", status="ok"),
            _obs("foreign", project="p2"),
            _obs("old", age=timedelta(hours=25)),
            *_family("explained"),
        ]
    )
    backend.write_scores(
        [
            Score(
                project_id="p1", trace_id=trace, name=name, value=value,
                source="API", timestamp=_NOW,
            )
            for trace, name, value in (
                ("low-score", "success", 0.4),
                ("good-score", "success", 0.5),
                ("other-score", "quality", 0.1),
            )
        ]
    )
    backend.write_causal_edges(
        [
            CausalEdge(
                project_id="p1", trace_id="explained", source_observation_id="root",
                target_observation_id="child", edge_type="PARENT_CHILD", confidence=1.0,
                method="STATIC", evidence="", replay_supported=False, computed_at=_NOW,
            )
        ]
    )
    assert _failures(backend) == ["error", "low-score"]
    assert _failures(backend, limit=1) == ["error"]
    assert _failures(backend, "p2") == ["foreign"]


def test_a_trace_still_being_written_is_left_alone(backend: StorageBackend) -> None:
    minute = timedelta(minutes=1)
    backend.write_events(
        [
            # One span old, one just stored.
            _obs("busy", age=5 * minute),
            _obs("busy", "late", parent="root", age=timedelta(seconds=10)),
            # The failing child is here; its parent has not ended yet.
            _obs("open", "child", parent="missing", age=5 * minute),
            # The parent will never come (recorded elsewhere).
            _obs("orphan", "child", parent="elsewhere", age=11 * minute),
            *_family("done", age=2 * minute),
        ]
    )
    assert _failures(backend) == ["done", "orphan"]


# --------------------------------------------------------------------------- #
# Q-28: the causal worker
# --------------------------------------------------------------------------- #


def _tick_all(worker: CausalAttributionWorker, times: int) -> None:
    for _ in range(times):
        worker.tick()


def test_failing_traces_get_edges_once(
    backend: StorageBackend, control: ControlPlane, monkeypatch: pytest.MonkeyPatch
) -> None:
    control.ensure_project("p1")
    backend.write_events([*_family("t1"), _obs("lonely"), _obs("fine", status="ok")])
    calls: list[str] = []
    real = worker_mod.attribute_failure

    def spy(*a: Any, **kw: Any) -> AttributionResult:
        calls.append(kw["trace_id"])
        return real(*a, **kw)

    monkeypatch.setattr(worker_mod, "attribute_failure", spy)
    worker = CausalAttributionWorker(backend, control, HFAOConfig())
    _tick_all(worker, 3)
    # "lonely" has a single span: no edges, and still tried only once.
    assert sorted(calls) == ["lonely", "t1"]
    assert {e.method for e in backend.get_causal_edges("p1", "t1")} == {"STATIC"}
    assert _failures(backend) == ["lonely"]


def test_a_backlog_is_worked_off_in_bounded_batches(
    duck: DuckDBBackend, control: ControlPlane, monkeypatch: pytest.MonkeyPatch
) -> None:
    """None of these yields edges, so storage keeps naming all of them."""
    control.ensure_project("noisy")
    control.ensure_project("quiet")
    duck.write_events([_obs(f"n{i}", project="noisy") for i in range(35)])
    duck.write_events([_obs("q", project="quiet")])
    seen: list[str] = []

    def nothing(*_: Any, trace_id: str, **__: Any) -> AttributionResult:
        seen.append(trace_id)
        return AttributionResult(trace_id, [], 0, 0, True)

    monkeypatch.setattr(worker_mod, "attribute_failure", nothing)
    worker = CausalAttributionWorker(duck, control, HFAOConfig())
    worker.tick()
    assert len(seen) == worker_mod.CAUSAL_BATCH
    assert "q" in seen
    _tick_all(worker, 5)
    assert len(seen) == len(set(seen)) == 36


def test_projects_take_turns_when_there_are_more_than_a_batch(
    duck: DuckDBBackend, control: ControlPlane, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: set[str] = set()
    for i in range(25):
        control.ensure_project(f"p{i:02}")
        duck.write_events([_obs(f"t{n}", project=f"p{i:02}") for n in range(9)])

    def nothing(*_: Any, project_id: str, **__: Any) -> AttributionResult:
        seen.add(project_id)
        return AttributionResult("", [], 0, 0, True)

    monkeypatch.setattr(worker_mod, "attribute_failure", nothing)
    _tick_all(CausalAttributionWorker(duck, control, HFAOConfig()), 3)
    assert len(seen) == 25


def test_storage_errors_are_retried_three_times(
    duck: DuckDBBackend, control: ControlPlane, monkeypatch: pytest.MonkeyPatch
) -> None:
    control.ensure_project("p1")
    duck.write_events([_obs("bad"), _obs("good")])
    calls: list[str] = []

    def flaky(*_: Any, trace_id: str, **__: Any) -> AttributionResult:
        calls.append(trace_id)
        if trace_id == "bad":
            raise OSError("disk")
        return AttributionResult(trace_id, [], 0, 0, True)

    monkeypatch.setattr(worker_mod, "attribute_failure", flaky)
    _tick_all(CausalAttributionWorker(duck, control, HFAOConfig()), 5)
    assert sorted(calls) == ["bad", "bad", "bad", "good"]


def test_a_day_of_full_batches_fits_the_memory() -> None:
    per_day = worker_mod.CAUSAL_LOOKBACK.total_seconds() / worker_mod.CAUSAL_INTERVAL_S
    assert per_day * worker_mod.CAUSAL_BATCH < worker_mod._TRIED_MAX  # pyright: ignore[reportPrivateUsage]


# --------------------------------------------------------------------------- #
# Q-28: projects and the worker set
# --------------------------------------------------------------------------- #


_earlier_threads: set[threading.Thread] = set()


@pytest.fixture(autouse=True)
def _remember_threads() -> None:  # pyright: ignore[reportUnusedFunction]  # autouse
    """Other test files may have left some; this file checks its own."""
    _earlier_threads.clear()
    _earlier_threads.update(threading.enumerate())


def _own_threads() -> list[str]:
    """HFAO's threads that started during this test and still run."""
    new = set(threading.enumerate()) - _earlier_threads
    return [t.name for t in new if t.name.startswith("hfao-")]


def _wait(check: Callable[[], Any], timeout: float = 20.0) -> Any:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        got = check()
        if got:
            return got
        time.sleep(0.02)
    raise AssertionError("condition not reached in time")


def test_a_failing_project_stops_neither_others_nor_new_ones(
    duck: DuckDBBackend, control: ControlPlane
) -> None:
    control.ensure_project("a-broken")
    control.ensure_project("b")
    seen: list[str] = []

    class Engine(MonitorEngine):
        def evaluate_due(self, *, project_id: str, **_: Any) -> Any:
            seen.append(project_id)
            if project_id == "a-broken":
                raise RuntimeError("boom")
            return []

    worker = MonitorWorker(Engine(duck, control))
    worker.tick()
    assert seen == ["a-broken", "b"]
    control.ensure_project("c")
    worker.tick()
    assert seen[2:] == ["a-broken", "b", "c"]


def test_ensure_project_is_safe_from_many_processes(control_dsn: str) -> None:
    planes = [ControlPlane(control_dsn) for _ in range(6)]
    planes[0].init_schema()
    with ThreadPoolExecutor(len(planes)) as pool:
        list(pool.map(lambda cp: cp.ensure_project("app"), planes))
    [workspace] = planes[0].list_workspaces()
    assert workspace["slug"] == "default"
    assert [p["id"] for p in planes[0].list_projects(workspace["id"])] == ["app"]
    # The slug may belong to a project created with a generated id.
    planes[0].create_project(workspace_id=workspace["id"], slug="taken", name="Taken")
    planes[0].ensure_project("taken")
    assert planes[0].get_project("taken")["workspace_id"] == workspace["id"]
    for cp in planes:
        cp.close()


def test_the_set_covers_the_default_project(
    backend: StorageBackend, control: ControlPlane, caplog: pytest.LogCaptureFixture
) -> None:
    """It has events but no control-plane row, as after a first `hfao init`."""
    backend.write_events(_family("t1", project="app"))
    workers = WorkerSet(backend, control, HFAOConfig(project="app"))
    with caplog.at_level(logging.INFO, "hfao"):
        workers.start()
        try:
            _wait(lambda: backend.get_causal_edges("app", "t1"))
            day = timedelta(days=1)
            [row] = _wait(
                lambda: backend.cost_rollup(
                    "app", date_from=_NOW - day, date_to=_NOW + day, group_by=["model"]
                )
            )
        finally:
            workers.stop()
    assert row["total_cost_usd"] == 1.0
    assert control.project_ids() == {"app"}
    assert "background workers ready" in caplog.text
    assert not _own_threads()


def test_no_worker_calls_a_provider_without_a_key(
    duck: DuckDBBackend, control: ControlPlane, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hfao.compute.causal.judge as judge_mod

    def refuse(*_: Any) -> Any:
        raise AssertionError("a judge was built without a key")

    monkeypatch.setattr(judge_mod, "_construct", refuse)
    monkeypatch.setenv("HF_TOKEN", "hf_present_but_no_model_chosen")
    control.ensure_project("p1")
    duck.write_events(_family("t1"))
    CausalAttributionWorker(duck, control, HFAOConfig()).tick()
    assert duck.get_causal_edges("p1", "t1")


def test_worker_command_refuses_duckdb(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HFAO_BACKEND", "duckdb")
    res = CliRunner().invoke(cli_app, ["worker"])
    assert res.exit_code == 1
    assert "`hfao up` already runs the workers" in " ".join(res.output.split())


# --------------------------------------------------------------------------- #
# §10.2, Q-31: "Re-run causal attribution"
# --------------------------------------------------------------------------- #


@pytest.fixture
def cockpit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """The cockpit module, imported afresh: it reads the environment then."""
    monkeypatch.setenv("HFAO_DUCKDB_PATH", str(tmp_path / "hfao.duckdb"))
    monkeypatch.setenv("HFAO_CONTROL_PLANE_DSN", f"sqlite:///{tmp_path / 'cp.db'}")
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    monkeypatch.delenv("HFAO_BACKEND", raising=False)
    sys.modules.pop("apps.cockpit.cockpit", None)
    yield importlib.import_module("apps.cockpit.cockpit")
    sys.modules.pop("apps.cockpit.cockpit", None)


def test_rerun_button_replaces_the_edges_of_stages_that_ran(cockpit: Any) -> None:
    def edge(method: Any, source: str) -> CausalEdge:
        return CausalEdge(
            project_id="p1", trace_id="t1", source_observation_id=source,
            target_observation_id="child", edge_type="PROMPT", confidence=0.5,
            method=method, evidence="", replay_supported=False, computed_at=_NOW,
        )

    with cockpit._open_backend() as b:
        # Status "ok" everywhere: a manual request needs no failure (§8.1).
        b.write_events([_obs("t1", status="ok"), _obs("t1", "child", parent="root", status="ok")])
        b.write_causal_edges([edge("STATIC", "stale"), edge("LLM_JUDGE", "earlier")])
    [button] = [
        f for f in cockpit.demo.fns.values() if f.api_name == "cockpit.write.rerun_attribution"
    ]
    message = button.fn("p1", " t1 ")
    assert "1 static edges" in message
    assert "earlier judge hypotheses are kept" in message
    with cockpit._open_backend() as b:
        stored = {(e.method, e.source_observation_id) for e in b.get_causal_edges("p1", "t1")}
    assert stored == {("STATIC", "root"), ("LLM_JUDGE", "earlier")}
    with cockpit._open_control_plane() as cp:
        [entry] = cp.list_audit(cp.get_project("p1")["workspace_id"])
    assert (entry["action"], entry["target"]) == ("rerun_causal_attribution", "p1/t1")
    assert button.fn("p1", "nope") == "⚠ trace not found: nope"
    # The table is reloaded after the run.
    assert any(
        f.name == "cockpit_read_trace_detail" and f.trigger_after == button._id
        for f in cockpit.demo.fns.values()
    )


# --------------------------------------------------------------------------- #
# Q-25, Q-28: the real processes
# --------------------------------------------------------------------------- #



def _run_up(tmp_path: Path, start_cockpit: Any, *, ports: list[int], stop: Any = None) -> None:
    config = HFAOConfig(
        duckdb_path=str(tmp_path / "h.duckdb"),
        bodies_path=str(tmp_path / "bodies"),
        control_plane_dsn=f"sqlite:///{tmp_path / 'cp.db'}",
        ingest_port=ports[1],
    )
    services.run_up(
        config, host="127.0.0.1", port=ports[0], ingest_host="127.0.0.1", mcp_port=ports[2],
        start_cockpit=start_cockpit, stop=stop or threading.Event(), on_ready=lambda _: None,
    )


def _assert_nothing_runs(tmp_path: Path, ports: list[int]) -> None:
    assert not _own_threads()
    for port in ports:
        with socket.socket() as s:
            s.bind(("127.0.0.1", port))
    DuckDBBackend(str(tmp_path / "h.duckdb")).close()


@pytest.mark.parametrize(
    ("taken", "message"),
    [
        (0, "the cockpit cannot listen on .*--port"),
        (1, "OTLP ingest cannot listen on .*HFAO_INGEST_PORT"),
        (2, "the MCP server cannot listen on .*--mcp-port"),
    ],
)
def test_up_names_the_port_that_is_taken(tmp_path: Path, taken: int, message: str) -> None:
    ports = _free_ports(3)
    with socket.socket() as s:
        s.bind(("127.0.0.1", ports[taken]))
        s.listen()
        with pytest.raises(services.ServiceError, match=message):
            _run_up(tmp_path, lambda _: pytest.fail("started"), ports=ports)
    # Checked before anything is opened.
    assert not list(tmp_path.iterdir())
    _assert_nothing_runs(tmp_path, ports)


def test_up_leaves_nothing_running_when_the_cockpit_fails(tmp_path: Path) -> None:
    ports = _free_ports(3)

    def broken(_: Any) -> Any:
        assert _healthy(ports[1])
        raise RuntimeError("no cockpit today")

    with pytest.raises(services.ServiceError, match="no cockpit today"):
        _run_up(tmp_path, broken, ports=ports)
    _assert_nothing_runs(tmp_path, ports)


def test_up_stops_when_a_server_dies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    servers: list[Any] = []
    init = services._Server.__init__  # pyright: ignore[reportPrivateUsage]

    def record(self: Any, *a: Any) -> None:
        init(self, *a)
        servers.append(self)

    monkeypatch.setattr(services._Server, "__init__", record)  # pyright: ignore[reportPrivateUsage]
    ports = _free_ports(3)
    closed: list[str] = []

    def cockpit(_: Any) -> Any:
        [mcp] = [s for s in servers if s.name == "MCP"]
        mcp._server.should_exit = True
        return lambda: closed.append("cockpit")

    with pytest.raises(services.ServiceError, match="the MCP server stopped"):
        _run_up(tmp_path, cockpit, ports=ports)
    assert closed == ["cockpit"]
    _assert_nothing_runs(tmp_path, ports)


def test_cockpit_uses_the_backend_it_is_given(cockpit: Any, duck: DuckDBBackend) -> None:
    cockpit.share_backend(duck)
    duck.write_events(_family("t1"))
    assert "2 " in cockpit.cockpit_trace_detail("p1", "t1")["summary"]
    with cockpit._open_backend() as b:
        assert b is duck
    assert duck.get_trace("p1", "t1")  # still open
    cockpit.share_backend(None)
    with cockpit._open_backend() as b:
        assert b is not duck


# The command under test, with the waits of the workers cut to a second.
_CHILD = """
import sys
from datetime import timedelta
import hfao.compute.worker as w
from hfao.compute.periodic import PeriodicWorker
from hfao.cli import app
init = PeriodicWorker.__init__
PeriodicWorker.__init__ = lambda self, *, name, interval_s: init(self, name=name, interval_s=1)
w.CAUSAL_QUIET = timedelta(seconds=1)
app(sys.argv[1:])
"""


def _free_ports(n: int) -> list[int]:
    socks = [socket.socket() for _ in range(n)]
    try:
        for s in socks:
            s.bind(("127.0.0.1", 0))
        return [s.getsockname()[1] for s in socks]
    finally:
        for s in socks:
            s.close()


class _Process:
    def __init__(self, args: list[str], env: dict[str, str], cwd: Path) -> None:
        self.log = cwd / f"{args[-1].rpartition('.')[2]}-{uuid.uuid4().hex[:6]}.log"
        with self.log.open("wb") as out:
            self.proc = subprocess.Popen(
                [sys.executable, *args], env=env, cwd=cwd, stdout=out, stderr=out
            )

    def output(self) -> str:
        return self.log.read_text(errors="replace")

    def wait_for(self, text: str) -> None:
        def ready() -> bool:
            assert self.proc.poll() is None, self.output()
            return text in self.output()

        _wait(ready, 60)

    def stop(self) -> None:
        self.proc.send_signal(signal.SIGTERM)
        assert self.proc.wait(40) == 0, self.output()


@pytest.fixture
def spawn(tmp_path: Path) -> Iterator[Callable[..., _Process]]:
    started: list[_Process] = []

    def start(*args: str, **env: str) -> _Process:
        base = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("HFAO_", "ANTHROPIC_", "OPENAI_")) and k != "HF_TOKEN"
        }
        base["PYTHONPATH"] = os.pathsep.join([str(REPO / "packages"), str(REPO)])
        base["GRADIO_ANALYTICS_ENABLED"] = "False"
        started.append(_Process([*args], {**base, **env}, tmp_path))
        return started[-1]

    yield start
    for p in started:  # after a failure: SIGKILL alone would orphan Granian's workers
        if p.proc.poll() is None:
            p.proc.terminate()
            try:
                p.proc.wait(20)
            except subprocess.TimeoutExpired:
                p.proc.kill()
                p.proc.wait()


def _export(port: int, token: str, trace: str, spans: range, *, failing: bool) -> None:
    """One root and its children, the last of which failed."""
    req = trace_service_pb2.ExportTraceServiceRequest()
    rs = req.resource_spans.add()
    rs.resource.attributes.add(key="hfao.project_id").value.string_value = "app"
    now = time.time_ns()
    for i in spans:
        span = rs.scope_spans.add().spans.add(
            trace_id=bytes.fromhex(trace),
            span_id=(i + 1).to_bytes(8, "big"),
            parent_span_id=(1).to_bytes(8, "big") if i else b"",
            name=f"step {i}",
            start_time_unix_nano=now + i,
            end_time_unix_nano=now + i + 1_000_000,
        )
        span.attributes.add(key="gen_ai.operation.name").value.string_value = "chat"
        span.attributes.add(key="llm.cost.total").value.double_value = 0.25
        if failing and i == spans[-1]:
            span.status.code = 2
    r = httpx.post(
        f"http://127.0.0.1:{port}/v1/traces",
        content=req.SerializeToString(),
        headers={
            "content-type": "application/x-protobuf",
            "authorization": f"Bearer {token}",
        },
    )
    assert r.status_code == 200, r.text


def _mcp_trace(port: int, token: str, trace: str) -> dict[str, Any]:
    from fastmcp import Client
    from fastmcp.client.transports import StreamableHttpTransport

    async def go() -> Any:
        transport = StreamableHttpTransport(
            url=f"http://127.0.0.1:{port}/mcp", headers={"Authorization": f"Bearer {token}"}
        )
        async with Client(transport) as client:
            res = await client.call_tool("get_trace", {"project": "app", "trace_id": trace})
            return res.structured_content

    return asyncio.run(go())


def _exercise(
    *, ingest: int, mcp: int, cockpit: int, token: str, stop: Callable[[], None]
) -> tuple[str, int]:
    """Send, read back through each server, stop. Returns a late trace's size."""
    from gradio_client import Client

    failing, late = uuid.uuid4().hex, uuid.uuid4().hex
    _export(ingest, token, failing, range(3), failing=True)
    seen = _wait(
        lambda: (t := _mcp_trace(mcp, token, failing))["causal_edges"] and t, 30
    )
    assert len(seen["observations"]) == 3
    assert {e["method"] for e in seen["causal_edges"]} == {"STATIC"}

    ui = Client(f"http://127.0.0.1:{cockpit}", verbose=False)
    detail = ui.predict("app", failing, api_name="/cockpit.read.trace_detail")
    assert ">error<" in detail[0]
    assert detail[4]["data"]

    # Accepted right before the signal, so mostly still in the buffer.
    for n in range(20):
        _export(ingest, token, late, range(n * 50, n * 50 + 50), failing=False)
    stop()
    return late, 1000


def _check_stored(backend: StorageBackend, late: str, count: int) -> None:
    try:
        assert len(backend.get_trace("app", late)) == count
        day = timedelta(days=1)
        now = datetime.now(timezone.utc)
        [row] = backend.cost_rollup(
            "app", date_from=now - day, date_to=now + day, group_by=["model"]
        )
        assert row["total_cost_usd"] >= 0.75
    finally:
        backend.close()


def _new_key(dsn: str) -> str:
    cp = ControlPlane(dsn)
    cp.init_schema()
    cp.ensure_project("app")
    token, _ = cp.issue_api_key(
        workspace_id=cp.get_project("app")["workspace_id"], role="admin", name="t"
    )
    cp.close()
    return token


def test_up_serves_everything_on_one_duckdb_file(
    spawn: Callable[..., _Process], tmp_path: Path
) -> None:
    dsn = f"sqlite:///{tmp_path / 'cp.db'}"
    token = _new_key(dsn)
    cockpit, ingest, mcp = _free_ports(3)
    args = ("-c", _CHILD, "up", "--port", str(cockpit), "--mcp-port", str(mcp))
    env = {
        "HFAO_PROJECT": "app",
        "HFAO_CONTROL_PLANE_DSN": dsn,
        "HFAO_INGEST_PORT": str(ingest),
    }
    up = spawn(*args, **env)
    up.wait_for("HFAO is ready")

    # A second one changes nothing and says which port is taken.
    second = spawn(*args, **env)
    assert second.proc.wait(60) == 1
    said = " ".join(second.output().split())
    assert f"the cockpit cannot listen on 127.0.0.1:{cockpit}" in said and "--port" in said
    assert "Traceback" not in said

    late = _exercise(
        ingest=ingest, mcp=mcp, cockpit=cockpit, token=token, stop=up.stop
    )
    # (The MCP SDK logs a traceback of its own per client that disconnects.)
    assert "ERROR hfao" not in up.output()
    # Same directory: no /data here, so the file is ./hfao.duckdb.
    _check_stored(DuckDBBackend(str(tmp_path / "hfao.duckdb")), *late)


def test_separate_processes_share_clickhouse(
    spawn: Callable[..., _Process], postgres_dsn: str, redis_url: str, tmp_path: Path
) -> None:
    ch = _clickhouse_dsn("hfao_processes")
    dsn = postgres_dsn
    token = _new_key(dsn)
    cockpit, ingest, mcp = _free_ports(3)
    env = {
        "HFAO_PROJECT": "app",
        "HFAO_BACKEND": "clickhouse",
        "HFAO_CLICKHOUSE_DSN": ch,
        "HFAO_CONTROL_PLANE_DSN": dsn,
        "HFAO_REDIS_URL": redis_url,
        "HFAO_BODIES_PATH": str(tmp_path / "bodies"),
        "HFAO_INGEST_HOST": "127.0.0.1",
        "HFAO_INGEST_PORT": str(ingest),
    }
    processes = [
        spawn("-c", _CHILD, "up", "--port", str(cockpit), "--mcp-port", str(mcp), **env),
        spawn("-m", "hfao.ingest.server", **env),
        spawn("-c", _CHILD, "worker", **env),
    ]
    processes[0].wait_for("HFAO is ready")
    processes[2].wait_for("background workers ready")
    assert "OTLP" not in processes[0].output()  # ingest is a process of its own
    _wait(lambda: _healthy(ingest), 60)

    def stop() -> None:
        for p in processes:
            p.stop()

    late = _exercise(
        ingest=ingest, mcp=mcp, cockpit=cockpit, token=token, stop=stop
    )
    _check_stored(ClickHouseBackend(ch), *late)


def _healthy(port: int) -> bool:
    try:
        return httpx.get(f"http://127.0.0.1:{port}/health").status_code == 200
    except httpx.TransportError:
        return False
