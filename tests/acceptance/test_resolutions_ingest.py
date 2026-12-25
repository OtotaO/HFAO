"""SPEC §16 resolutions on the ingest plane: Q-22, Q-23, Q-24 and Q-44."""

from __future__ import annotations

import base64
import json
import os
import re
import sqlite3
import time
import uuid
from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import hfao.ingest.auth as auth_mod
import hfao.ingest.messages as messages_mod
import hfao.ingest.server as server_mod
import msgspec
import pytest
from clickhouse_connect.driver.exceptions import OperationalError
from duckdb import IOException
from hfao.cli import app as cli_app
from hfao.config import HFAOConfig
from hfao.ingest.buffer import IngestBuffer, MemoryBuffer, RedisBuffer
from hfao.ingest.messages import MessageEvent
from hfao.ingest.normalize import normalize, rewrite_version
from hfao.ingest.otlp_http import parse_traces
from hfao.ingest.server import IngestWriter, create_app
from hfao.schema.events import Observation, TokenUsage
from hfao.schema.scores import Score
from hfao.storage import StorageBackend
from hfao.storage.control_plane import ControlPlane
from hfao.storage.duckdb_backend import DuckDBBackend
from opentelemetry.proto.collector.logs.v1 import logs_service_pb2
from opentelemetry.proto.collector.trace.v1 import trace_service_pb2
from opentelemetry.proto.common.v1 import common_pb2
from starlette.testclient import TestClient
from typer.testing import CliRunner

_NS = 1_700_000_000_000_000_000
_TRACE = "5b8efff798038103d269b633813fc60c"
_SPAN = "eee19b7ec3c1b174"
_PB = {"content-type": "application/x-protobuf"}


def _any(value: Any) -> common_pb2.AnyValue:
    out = common_pb2.AnyValue()
    if isinstance(value, dict):
        out.kvlist_value.SetInParent()
        for k, v in value.items():
            out.kvlist_value.values.add(key=k, value=_any(v))
    elif isinstance(value, int):
        out.int_value = value
    else:
        out.string_value = value
    return out


def _traces(
    *spans: tuple[str, str],
    attrs: dict[str, Any] | None = None,
    trace: str = _TRACE,
    evaluation: bool = False,
) -> bytes:
    """An export with one resource per ``(project_id, span_id)``."""
    req = trace_service_pb2.ExportTraceServiceRequest()
    for project, span_id in spans:
        rs = req.resource_spans.add()
        rs.resource.attributes.add(key="hfao.project_id", value=_any(project))
        sp = rs.scope_spans.add().spans.add(
            trace_id=bytes.fromhex(trace),
            span_id=bytes.fromhex(span_id),
            name="chat",
            start_time_unix_nano=_NS,
            end_time_unix_nano=_NS + 5_000_000,
        )
        for k, v in {"gen_ai.operation.name": "chat", **(attrs or {})}.items():
            sp.attributes.add(key=k, value=_any(v))
        if evaluation:
            sp.events.add(name="gen_ai.evaluation.result", time_unix_nano=_NS)
    return req.SerializeToString()


def _logs(
    project: str,
    *records: tuple[str, Any],
    span: str = _SPAN,
    trace: str = _TRACE,
    start: int = 0,
) -> bytes:
    """An export of ``(event_name, body)`` records, one second apart."""
    req = logs_service_pb2.ExportLogsServiceRequest()
    rl = req.resource_logs.add()
    rl.resource.attributes.add(key="hfao.project_id", value=_any(project))
    sl = rl.scope_logs.add()
    for i, (name, body) in enumerate(records, start=start):
        lr = sl.log_records.add(
            event_name=name,
            time_unix_nano=_NS + i * 1_000_000_000,
            trace_id=bytes.fromhex(trace),
            span_id=bytes.fromhex(span),
        )
        lr.body.CopyFrom(_any(body))
    return req.SerializeToString()


def _wait(check: Callable[[], Any], timeout: float = 15.0) -> Any:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        got = check()
        if got:
            return got
        time.sleep(0.02)
    raise AssertionError("condition not reached in time")


def _obs(i: int | str, *, project: str = "p1", tokens: int = 0) -> Observation:
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return Observation(
        project_id=project,
        trace_id="t1",
        observation_id=f"o{i}",
        name="x",
        type="GENERATION",
        start_time=now,
        ingested_at=now,
        usage=TokenUsage(prompt_tokens=tokens),
    )


def _score(name: str, *, project: str = "p1", trace: str = "t1") -> Score:
    return Score(
        project_id=project,
        trace_id=trace,
        observation_id="o1",
        name=name,
        value=1.0,
        source="HEURISTIC",
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )


_BAD_TOKENS = 2**40  # no backend's token column can hold it


# --------------------------------------------------------------------------
# live backends and buffers
# --------------------------------------------------------------------------


@pytest.fixture(params=["duckdb", "clickhouse"])
def backend(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[StorageBackend]:
    b: StorageBackend
    if request.param == "duckdb":
        b = DuckDBBackend(tmp_path / "hfao.duckdb")
    else:
        dsn = os.environ.get("HFAO_TEST_CLICKHOUSE_DSN")
        if not dsn:
            pytest.skip("HFAO_TEST_CLICKHOUSE_DSN not set")
        from hfao.storage.clickhouse_backend import ClickHouseBackend

        b = ClickHouseBackend(dsn)
    b.init_schema()
    yield b
    b.close()


@pytest.fixture
def redis_url() -> Iterator[str]:
    url = os.environ.get("HFAO_TEST_REDIS_URL")
    if not url:
        pytest.skip("HFAO_TEST_REDIS_URL not set")
    import redis

    client: Any = redis.Redis.from_url(url)
    streams = ("hfao:ingest", "hfao:messages", "hfao:dlq")
    client.delete(*streams)
    yield url
    client.delete(*streams)
    client.close()


@pytest.fixture(params=["memory", "redis"])
def buffer(request: pytest.FixtureRequest, tmp_path: Path) -> IngestBuffer:
    if request.param == "redis":
        return RedisBuffer(request.getfixturevalue("redis_url"))
    return MemoryBuffer(dlq_dir=tmp_path / "dead-letter")


@pytest.fixture
def project() -> str:
    return f"prj-{uuid.uuid4().hex[:12]}"


# --------------------------------------------------------------------------
# Q-22 — API keys on the OTLP endpoints
# --------------------------------------------------------------------------


class _Tenants:
    """Two workspaces with a project each, in a SQLite control plane."""

    def __init__(self, tmp_path: Path) -> None:
        self.dsn = f"sqlite:///{tmp_path / 'control.db'}"
        self.control = ControlPlane(self.dsn)
        self.control.init_schema()
        self.mine = self.control.create_workspace(slug="mine", name="Mine")["id"]
        other = self.control.create_workspace(slug="other", name="Other")["id"]
        self.project = self.control.create_project(workspace_id=self.mine, slug="a", name="A")["id"]
        self.foreign = self.control.create_project(workspace_id=other, slug="b", name="B")["id"]

    def issue(self, role: str = "member") -> tuple[str, str]:
        raw, meta = self.control.issue_api_key(workspace_id=self.mine, role=role, name="k")
        return raw, meta["id"]


@pytest.fixture
def tenants(tmp_path: Path) -> Iterator[_Tenants]:
    t = _Tenants(tmp_path)
    yield t
    t.control.close()


@pytest.fixture
def ingest(tenants: _Tenants, tmp_path: Path) -> Iterator[tuple[TestClient, MemoryBuffer]]:
    db = DuckDBBackend(":memory:")
    db.init_schema()
    buf = MemoryBuffer()
    cfg = HFAOConfig(
        project=tenants.project,
        control_plane_dsn=tenants.dsn,
        bodies_path=str(tmp_path / "bodies"),
        body_offload_threshold_bytes=64,
    )
    # No lifespan: queued rows and messages stay in the buffer to be looked at.
    yield TestClient(create_app(backend=db, buffer=buf, config=cfg)), buf
    db.close()


def _bearer(key: str) -> dict[str, str]:
    return {**_PB, "authorization": f"Bearer {key}"}


def _bodies(project: str) -> list[tuple[str, bytes]]:
    return [
        ("/v1/traces", _traces((project, _SPAN))),
        ("/v1/logs", _logs(project, ("gen_ai.user.message", {"content": "hi"}))),
    ]


def _queued(buf: MemoryBuffer) -> int:
    obs, scores = buf.drain(timeout=0)
    return len(obs) + len(scores) + len(buf.take_messages())


def test_ingest_is_open_until_the_first_key_exists(
    ingest: tuple[TestClient, MemoryBuffer],
    tenants: _Tenants,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, buf = ingest
    monkeypatch.setattr(auth_mod, "CACHE_TTL_S", 0.0)
    for path, body in _bodies("anything"):
        assert client.post(path, content=body, headers=_PB).status_code == 200
        assert _queued(buf) == 1
        # A PAT is verified even while ingest is open.
        assert client.post(path, content=body, headers=_bearer("hfao_pat_x")).status_code == 401
        other = {**_PB, "authorization": "Bearer some-proxy-token"}
        assert client.post(path, content=body, headers=other).status_code == 200
        assert _queued(buf) == 1

    raw, _ = tenants.issue()
    for path, body in _bodies(tenants.project):
        refused = client.post(path, content=body, headers=_PB)
        assert refused.status_code == 401
        assert refused.headers["www-authenticate"] == "Bearer"
        assert client.post(path, content=body, headers=other).status_code == 401
        assert _queued(buf) == 0
        assert client.post(path, content=body, headers=_bearer(raw)).status_code == 200
        assert _queued(buf) == 1


def test_missing_control_plane_file_is_not_created(tmp_path: Path) -> None:
    db = DuckDBBackend(":memory:")
    path = tmp_path / "nowhere" / "control.db"
    cfg = HFAOConfig(control_plane_dsn=f"sqlite:///{path}", bodies_path=str(tmp_path / "b"))
    client = TestClient(create_app(backend=db, buffer=MemoryBuffer(), config=cfg))
    body = _traces(("p", _SPAN))
    assert client.post("/v1/traces", content=body, headers=_PB).status_code == 200
    assert client.post("/v1/traces", content=body, headers=_bearer("hfao_pat_x")).status_code == 401
    assert not path.parent.exists()


def test_viewer_foreign_and_unknown_projects_get_403(
    ingest: tuple[TestClient, MemoryBuffer], tenants: _Tenants, tmp_path: Path
) -> None:
    client, buf = ingest
    member, _ = tenants.issue()
    viewer, _ = tenants.issue("viewer")
    errors: list[str] = []
    for project in (tenants.foreign, "never-heard-of", "nul\0byte"):
        for path, body in _bodies(project):
            r = client.post(path, content=body, headers=_bearer(member))
            assert r.status_code == 403
            errors.append(r.json()["error"].replace(project, "X"))
    # A key cannot probe which ids exist elsewhere.
    assert len(set(errors)) == 1
    for path, body in _bodies(tenants.project):
        assert client.post(path, content=body, headers=_bearer(viewer)).status_code == 403
    big = _traces((tenants.foreign, _SPAN), attrs={"gen_ai.input.messages": "x" * 500})
    assert client.post("/v1/traces", content=big, headers=_bearer(member)).status_code == 403
    assert _queued(buf) == 0
    # Not even an offloaded body reached the other tenant's directory.
    assert not [p for p in (tmp_path / "bodies").rglob("*") if p.is_file()]


def test_foreign_part_of_a_request_is_reported_not_dropped_silently(
    ingest: tuple[TestClient, MemoryBuffer], tenants: _Tenants
) -> None:
    client, buf = ingest
    raw, _ = tenants.issue()
    mixed = _traces((tenants.project, _SPAN), (tenants.foreign, "aa" * 8), evaluation=True)
    r = client.post("/v1/traces", content=mixed, headers=_bearer(raw))
    assert r.status_code == 200
    reply = trace_service_pb2.ExportTraceServiceResponse.FromString(r.content)
    assert reply.partial_success.rejected_spans == 1
    assert tenants.foreign in reply.partial_success.error_message
    obs, scores = buf.drain(timeout=0)
    assert [o.project_id for o in obs] == [s.project_id for s in scores] == [tenants.project]

    logs = logs_service_pb2.ExportLogsServiceRequest()
    for project in (tenants.project, tenants.foreign):
        for name in ("gen_ai.user.message", "gen_ai.evaluation.result"):
            logs.MergeFromString(_logs(project, (name, "hi")))
    r = client.post("/v1/logs", content=logs.SerializeToString(), headers=_bearer(raw))
    assert r.status_code == 200
    log_reply = logs_service_pb2.ExportLogsServiceResponse.FromString(r.content)
    assert log_reply.partial_success.rejected_log_records == 2
    assert tenants.foreign in log_reply.partial_success.error_message
    _, scores = buf.drain(timeout=0)
    assert [s.project_id for s in scores] == [tenants.project]
    assert [m.project_id for _, m in buf.take_messages()] == [tenants.project]


def test_default_project_must_belong_to_the_workspace_too(
    tenants: _Tenants, tmp_path: Path
) -> None:
    """A span without a project id resolves to HFAO_PROJECT, checked likewise."""
    raw, _ = tenants.issue()
    req = trace_service_pb2.ExportTraceServiceRequest.FromString(_traces(("x", _SPAN)))
    del req.resource_spans[0].resource.attributes[:]
    for project, status in ((tenants.project, 200), (tenants.foreign, 403)):
        cfg = HFAOConfig(
            project=project, control_plane_dsn=tenants.dsn, bodies_path=str(tmp_path / "b")
        )
        app = create_app(backend=DuckDBBackend(":memory:"), buffer=MemoryBuffer(), config=cfg)
        r = TestClient(app).post(
            "/v1/traces", content=req.SerializeToString(), headers=_bearer(raw)
        )
        assert r.status_code == status


def test_basic_presentation_of_the_key(
    ingest: tuple[TestClient, MemoryBuffer], tenants: _Tenants
) -> None:
    client, _ = ingest
    raw, _ = tenants.issue()
    body = _traces((tenants.project, _SPAN))
    for slug, status in (("mine", 200), ("other", 401)):
        token = base64.b64encode(f"{slug}:{raw}".encode()).decode()
        headers = {**_PB, "authorization": f"Basic {token}"}
        assert client.post("/v1/traces", content=body, headers=headers).status_code == status


def test_keys_are_cached_but_a_revoked_key_stops_within_the_ttl(
    ingest: tuple[TestClient, MemoryBuffer],
    tenants: _Tenants,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = ingest
    monkeypatch.setattr(auth_mod, "CACHE_TTL_S", 1.0)
    tenants.issue()  # keeps ingest closed after the revocation below
    raw, key_id = tenants.issue()
    verified: list[str] = []
    real = ControlPlane.verify_api_key

    def counting(self: ControlPlane, key: str) -> dict[str, Any] | None:
        verified.append(key)
        return real(self, key)

    monkeypatch.setattr(ControlPlane, "verify_api_key", counting)
    body = _traces((tenants.project, _SPAN))

    def post() -> int:
        return client.post("/v1/traces", content=body, headers=_bearer(raw)).status_code

    started = time.monotonic()
    codes = {post() for _ in range(20)}
    assert codes == {200}
    if time.monotonic() - started < 0.9:
        assert len(verified) == 1  # each verification writes last_used_at
    tenants.control.revoke_api_key(key_id)
    revoked = time.monotonic()
    _wait(lambda: post() == 401, timeout=5)
    assert time.monotonic() - revoked < 2.0


def test_unreachable_control_plane_fails_closed_and_recovers(
    ingest: tuple[TestClient, MemoryBuffer],
    tenants: _Tenants,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, buf = ingest
    raw, _ = tenants.issue()
    monkeypatch.setattr(auth_mod, "_FAILURE_BACKOFF_S", 0.0)

    def down(self: ControlPlane) -> None:
        raise sqlite3.OperationalError("unreachable")

    with monkeypatch.context() as m:
        m.setattr(ControlPlane, "init_schema", down)
        for path, body in _bodies(tenants.project):
            for headers in (_PB, _bearer(raw)):
                r = client.post(path, content=body, headers=headers)
                assert r.status_code == 503
                assert r.headers["retry-after"] == "1"
    assert _queued(buf) == 0
    for path, body in _bodies(tenants.project):
        assert client.post(path, content=body, headers=_bearer(raw)).status_code == 200


def test_connection_lost_after_start_fails_closed(
    ingest: tuple[TestClient, MemoryBuffer],
    tenants: _Tenants,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = ingest
    raw, _ = tenants.issue()
    body = _traces((tenants.project, _SPAN))
    assert client.post("/v1/traces", content=body, headers=_bearer(raw)).status_code == 200

    def down(self: ControlPlane, project_id: str) -> dict[str, Any]:
        raise sqlite3.OperationalError("connection lost")

    other = tenants.control.create_project(workspace_id=tenants.mine, slug="c", name="C")["id"]
    monkeypatch.setattr(ControlPlane, "get_project", down)
    body = _traces((other, _SPAN))
    assert client.post("/v1/traces", content=body, headers=_bearer(raw)).status_code == 503


# --------------------------------------------------------------------------
# Q-23 — message log records
# --------------------------------------------------------------------------


class _Stack:
    """The ingest app with its writer, on one backend and buffer."""

    def __init__(self, backend: StorageBackend, buffer: IngestBuffer, tmp_path: Path) -> None:
        self.backend = backend
        self.buffer = buffer
        self.bodies = tmp_path / "bodies"
        cfg = HFAOConfig(
            bodies_path=str(self.bodies),
            control_plane_dsn=f"sqlite:///{tmp_path / 'control.db'}",
            body_offload_threshold_bytes=2_000,
        )
        self.writer = IngestWriter(backend=backend, buffer=buffer)
        app = create_app(
            backend=backend, buffer=buffer, config=cfg, on_shutdown=self.writer.stop
        )
        self.client = TestClient(app)

    def __enter__(self) -> _Stack:
        self.writer.start()
        self.client.__enter__()
        return self

    def __exit__(self, *exc: object) -> None:
        self.client.__exit__(None, None, None)

    def post(self, path: str, body: bytes) -> None:
        r = self.client.post(path, content=body, headers=_PB)
        assert r.status_code == 200, r.text

    def stored(self, project: str) -> Observation | None:
        rows = self.backend.get_trace(project, _TRACE)
        return rows[0] if rows else None

    def body(self, text: str | None, ref: str | None) -> list[dict[str, Any]]:
        if not text and ref:
            from hfao.ingest.body_offload import LocalBodyStore

            text = LocalBodyStore(self.bodies).get(ref)
        return json.loads(text) if text else []

    def contents(self, project: str) -> tuple[list[Any], list[Any]]:
        obs = self.stored(project)
        if obs is None:
            return [], []
        return (
            [m.get("content") for m in self.body(obs.input, obs.input_ref)],
            [m.get("content") for m in self.body(obs.output, obs.output_ref)],
        )


@pytest.fixture
def quick_merges(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(messages_mod, "_POLL_S", 0.05)
    monkeypatch.setattr(messages_mod, "_RETRY_DELAYS_S", (0.1,) * 100)
    monkeypatch.setattr(server_mod, "_BATCH_MAX_AGE_S", 0.1)


@pytest.fixture
def stack(
    backend: StorageBackend, buffer: IngestBuffer, tmp_path: Path, quick_merges: None
) -> Iterator[_Stack]:
    with _Stack(backend, buffer, tmp_path) as s:
        yield s


_CONVERSATION: tuple[tuple[str, Any], ...] = (
    ("gen_ai.user.message", {"content": "weather in Zürich? mail bob@example.com"}),
    ("gen_ai.tool.message", {"content": "4 degrees", "id": "call_1"}),
    ("gen_ai.assistant.message", "looking it up"),
    (
        "gen_ai.choice",
        {"index": 0, "finish_reason": "stop", "message": {"content": "It is 4 degrees."}},
    ),
)
_MERGED = (
    ["weather in Zürich? mail [REDACTED:email]", "4 degrees"],
    ["looking it up", "It is 4 degrees."],
)


@pytest.mark.parametrize("order", ["logs-first", "span-first"])
def test_messages_become_input_and_output(stack: _Stack, project: str, order: str) -> None:
    logs = ("/v1/logs", _logs(project, *_CONVERSATION))
    span = ("/v1/traces", _traces((project, _SPAN), attrs={"gen_ai.request.model": "m1"}))
    stack.post(*(logs if order == "logs-first" else span))
    if order == "logs-first":
        time.sleep(0.4)  # several attempts find no parent
        assert stack.stored(project) is None  # and no stub row is invented
    else:
        _wait(lambda: stack.stored(project))
    stack.post(*(span if order == "logs-first" else logs))
    _wait(lambda: stack.contents(project) == _MERGED)
    obs = stack.stored(project)
    assert obs is not None
    # Everything else about the span survived the rewrite.
    assert (obs.model, obs.type, obs.name, obs.duration_ms) == ("m1", "GENERATION", "chat", 5)
    assert obs.start_time.replace(tzinfo=None).isoformat() == "2023-11-14T22:13:20"
    [user, tool] = stack.body(obs.input, None)
    assert (user["role"], tool["role"], tool["id"]) == ("user", "tool", "call_1")
    choice = stack.body(obs.output, None)[1]
    assert (choice["role"], choice["finish_reason"], choice["index"]) == ("assistant", "stop", 0)
    assert stack.buffer.dlq_size == 0


def test_messages_sent_twice_and_in_pieces_are_stored_once(stack: _Stack, project: str) -> None:
    stack.post("/v1/traces", _traces((project, _SPAN)))
    # Newest first, and each export repeated as a retrying exporter would.
    for i in (3, 1, 2, 0):
        for _ in range(2):
            stack.post("/v1/logs", _logs(project, _CONVERSATION[i], start=i))
        time.sleep(0.15)
    _wait(lambda: stack.contents(project) == _MERGED)
    time.sleep(0.4)
    assert stack.contents(project) == _MERGED
    # Once confirmed, nothing keeps being rewritten.
    first = stack.stored(project)
    time.sleep(0.4)
    assert first == stack.stored(project)


def test_span_attributes_take_precedence_per_field(stack: _Stack, project: str) -> None:
    attrs = {"gen_ai.input.messages": '[{"role":"user","content":"from the span"}]'}
    stack.post("/v1/traces", _traces((project, _SPAN), attrs=attrs))
    stack.post("/v1/logs", _logs(project, *_CONVERSATION))
    _wait(lambda: stack.contents(project) == (["from the span"], _MERGED[1]))


def test_large_merged_body_is_offloaded_and_can_still_grow(stack: _Stack, project: str) -> None:
    stack.post("/v1/traces", _traces((project, _SPAN)))
    big = "x" * 5_000
    stack.post("/v1/logs", _logs(project, ("gen_ai.user.message", {"content": big})))
    _wait(lambda: stack.contents(project)[0] == [big])
    obs = stack.stored(project)
    assert obs is not None and not obs.input and obs.input_ref
    stack.post("/v1/logs", _logs(project, ("gen_ai.user.message", {"content": "more"}), start=1))
    _wait(lambda: stack.contents(project)[0] == [big, "more"])


def test_a_newer_copy_of_the_span_is_never_hidden_by_a_merge(
    backend: StorageBackend, buffer: IngestBuffer, tmp_path: Path, project: str, quick_merges: None
) -> None:
    """The copy waits in the buffer, already versioned, while the merge runs."""
    s = _Stack(backend, buffer, tmp_path)
    s.client.post("/v1/traces", content=_traces((project, _SPAN)), headers=_PB)
    backend.write_events(buffer.drain(timeout=0.5)[0])
    buffer.commit()
    v2 = _traces((project, _SPAN), attrs={"gen_ai.request.model": "second"})
    s.client.post("/v1/traces", content=v2, headers=_PB)
    with s.client:  # runs the merger; the span writer is not started yet
        s.post("/v1/logs", _logs(project, *_CONVERSATION))
        _wait(lambda: s.contents(project) == _MERGED)
        s.writer.start()
        _wait(lambda: (o := s.stored(project)) is not None and o.model == "second")
        # Messages that arrive now merge into the newer copy, and stay newest.
        late = ("gen_ai.user.message", {"content": "late"})
        s.post("/v1/logs", _logs(project, late, start=9))
        _wait(lambda: "late" in s.contents(project)[0])
        obs = s.stored(project)
        assert obs is not None and obs.model == "second"


def test_rewrites_stay_between_two_ingested_versions() -> None:
    [span] = parse_traces(_traces(("p", _SPAN)), "application/x-protobuf")
    [v1], [v2] = normalize(span), normalize(span)
    version = v1.event_version
    for _ in range(100):
        version = rewrite_version(version)
        assert v1.event_version < version < v2.event_version


def test_two_workers_merging_one_span_lose_no_message(
    redis_url: str, tmp_path: Path, project: str, quick_merges: None
) -> None:
    dsn = os.environ.get("HFAO_TEST_CLICKHOUSE_DSN")
    if not dsn:
        pytest.skip("HFAO_TEST_CLICKHOUSE_DSN not set")
    from hfao.storage.clickhouse_backend import ClickHouseBackend

    backends = [ClickHouseBackend(dsn), ClickHouseBackend(dsn)]
    backends[0].init_schema()
    with (
        _Stack(backends[0], RedisBuffer(redis_url), tmp_path) as a,
        _Stack(backends[1], RedisBuffer(redis_url), tmp_path) as b,
    ):
        a.post("/v1/traces", _traces((project, _SPAN)))
        expected = [f"m{i:02d}" for i in range(30)]
        for i, text in enumerate(expected):
            worker = (a, b)[i % 2]
            worker.post(
                "/v1/logs", _logs(project, ("gen_ai.user.message", {"content": text}), start=i)
            )
        _wait(lambda: a.contents(project)[0] == expected)
        time.sleep(0.5)
        assert a.contents(project)[0] == expected
    for backend in backends:
        backend.close()


def test_orphan_messages_go_to_the_dlq_without_delaying_spans(
    backend: StorageBackend,
    buffer: IngestBuffer,
    tmp_path: Path,
    project: str,
    quick_merges: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(messages_mod, "_RETRY_DELAYS_S", (0.1, 0.1))
    with _Stack(backend, buffer, tmp_path) as s:
        s.post("/v1/logs", _logs(project, *_CONVERSATION[:2]))
        s.post("/v1/traces", _traces((project, "bb" * 8)))
        _wait(lambda: s.stored(project))
        _wait(lambda: buffer.dlq_size)
        assert buffer.take_messages() == []
        assert not buffer.near_full()


def test_messages_without_ids_are_rejected_and_other_events_warned_about(
    ingest: tuple[TestClient, MemoryBuffer], caplog: pytest.LogCaptureFixture
) -> None:
    client, buf = ingest
    body = _logs("p", ("gen_ai.user.message", "hi"), span="00" * 8)
    r = client.post("/v1/logs", content=body, headers=_PB)
    reply = logs_service_pb2.ExportLogsServiceResponse.FromString(r.content)
    assert reply.partial_success.rejected_log_records == 1
    client.post("/v1/logs", content=_logs("p", ("gen_ai.system.message", "s")), headers=_PB)
    assert "not merged" in caplog.text
    assert _queued(buf) == 0


def test_shutdown_parks_messages_an_in_memory_buffer_would_lose(
    tmp_path: Path, project: str
) -> None:
    db = DuckDBBackend(":memory:")
    db.init_schema()
    buf = MemoryBuffer(dlq_dir=tmp_path / "dead-letter")
    with _Stack(db, buf, tmp_path) as s:
        s.post("/v1/logs", _logs(project, *_CONVERSATION))
    assert buf.dlq_size == len(_CONVERSATION)


def test_redis_messages_of_a_dead_worker_are_taken_over(
    redis_url: str, tmp_path: Path, project: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = DuckDBBackend(":memory:")
    db.init_schema()
    dead = RedisBuffer(redis_url)
    with _Stack(db, dead, tmp_path) as s:
        s.post("/v1/logs", _logs(project, *_CONVERSATION))
    # A clean stop leaves them to the other workers instead of the DLQ.
    assert dead.dlq_size == 0
    import hfao.ingest.buffer as buffer_mod

    monkeypatch.setattr(buffer_mod, "_CLAIM_MIN_IDLE_MS", 0)
    survivor = RedisBuffer(redis_url)
    taken = survivor.take_messages()
    assert len(taken) == len(_CONVERSATION)
    survivor.ack_messages([token for token, _ in taken])
    assert RedisBuffer(redis_url).take_messages() == []


def test_message_backlog_has_a_limit_of_its_own(buffer: IngestBuffer) -> None:
    small = (
        MemoryBuffer(capacity=10)
        if isinstance(buffer, MemoryBuffer)
        else RedisBuffer(os.environ["HFAO_TEST_REDIS_URL"], max_len=10)
    )
    event = MessageEvent(
        project_id="p",
        trace_id="t",
        observation_id="o",
        name="gen_ai.user.message",
        timestamp=_obs(1).start_time,
        message="{}",
    )
    small.put_messages([event] * 8)
    assert small.messages_near_full()
    assert not small.near_full()  # spans the messages wait for still get in
    taken = small.take_messages()
    assert small.messages_near_full()  # taken, still held in memory
    small.ack_messages([token for token, _ in taken])
    assert not small.messages_near_full()


# --------------------------------------------------------------------------
# Q-24 — backpressure metric, worker count
# --------------------------------------------------------------------------


def test_metrics_counts_429s_with_an_escaped_label(tmp_path: Path) -> None:
    buf = MemoryBuffer(capacity=1)
    cfg = HFAOConfig(
        project='a"b\\c\nd',
        bodies_path=str(tmp_path / "b"),
        control_plane_dsn=f"sqlite:///{tmp_path / 'control.db'}",
    )
    client = TestClient(create_app(backend=DuckDBBackend(":memory:"), buffer=buf, config=cfg))
    name = "hfao_ingest_backpressure_total"

    def sample() -> str:
        r = client.get("/metrics")
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/plain; version=0.0.4")
        assert f"# TYPE {name} counter\n" in r.text
        [line] = [x for x in r.text.splitlines() if not x.startswith("#")]
        return line

    labels = '{project_id="a\\"b\\\\c\\nd"}'
    assert sample() == f"{name}{labels} 0"
    buf.put([_obs(1)], [])
    for path, body in _bodies("p"):
        assert client.post(path, content=body, headers=_PB).status_code == 429
    assert sample() == f"{name}{labels} 2"


@pytest.mark.parametrize(
    ("backend_name", "redis", "workers"),
    [
        ("duckdb", None, 1),
        ("duckdb", "redis://r", 1),
        ("clickhouse", None, 1),
        ("clickhouse", "redis://r", 7),
    ],
)
def test_worker_count(
    backend_name: Any, redis: str | None, workers: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    import granian

    started: list[dict[str, Any]] = []

    class _Granian:
        def __init__(self, target: str, **kwargs: Any) -> None:
            started.append(kwargs)

        def serve(self) -> None: ...

    monkeypatch.setattr(granian, "Granian", _Granian)
    monkeypatch.setattr(os, "cpu_count", lambda: 7)
    server_mod.serve(HFAOConfig(backend=backend_name, redis_url=redis))
    assert [kw["workers"] for kw in started] == [workers]


# --------------------------------------------------------------------------
# Q-44 — dead-letter granularity and replay
# --------------------------------------------------------------------------


def _rows(project: str, *, n: int = 40, bad: tuple[int, ...] = (7, 31)) -> list[Observation]:
    return [_obs(i, project=project, tokens=_BAD_TOKENS if i in bad else 1) for i in range(n)]


def _dead(buffer: IngestBuffer, tmp_path: Path) -> list[dict[str, Any]]:
    if isinstance(buffer, MemoryBuffer):
        payloads = [p.read_bytes() for p in (tmp_path / "dead-letter").glob("*.msgpack")]
    else:
        import redis

        client: Any = redis.Redis.from_url(os.environ["HFAO_TEST_REDIS_URL"])
        payloads = [fields[b"payload"] for _, fields in client.xrange("hfao:dlq")]
        client.close()
    return [msgspec.msgpack.decode(p) for p in payloads]


def _run_writer(backend: StorageBackend, buffer: IngestBuffer) -> None:
    writer = IngestWriter(backend=backend, buffer=buffer)
    writer.start()
    writer.stop()


def test_only_the_refused_rows_are_dead_lettered(
    backend: StorageBackend,
    buffer: IngestBuffer,
    project: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(server_mod, "_RETRY_DELAYS_S", (0.0, 0.0, 0.0))
    buffer.put(_rows(project), [_score("s", project=project)])
    _run_writer(backend, buffer)
    stored = {o.observation_id for o in backend.get_trace(project, "t1")}
    assert stored == {f"o{i}" for i in range(40)} - {"o7", "o31"}
    assert [s.name for s in backend.get_scores(project, "t1")] == ["s"]
    [batch] = _dead(buffer, tmp_path)
    assert {o["observation_id"] for o in batch["observations"]} == {"o7", "o31"}
    assert batch["scores"] == []


@pytest.mark.parametrize("error", [ConnectionError, OperationalError, IOException])
def test_connection_failure_dead_letters_the_batch_whole(
    error: type[Exception], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(server_mod, "_RETRY_DELAYS_S", (0.0, 0.0, 0.0))
    db = DuckDBBackend(":memory:")
    db.init_schema()
    calls: list[int] = []

    def down(events: list[Observation]) -> int:
        calls.append(len(events))
        raise error("gone")

    monkeypatch.setattr(db, "write_events", down)
    buf = MemoryBuffer(dlq_dir=tmp_path / "dead-letter")
    buf.put(_rows("p"), [_score("s")])
    _run_writer(db, buf)
    assert calls == [40] * 4
    [batch] = _dead(buf, tmp_path)
    assert (len(batch["observations"]), len(batch["scores"])) == (40, 1)


def test_connection_lost_while_splitting_keeps_every_unstored_row(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(server_mod, "_RETRY_DELAYS_S", ())
    db = DuckDBBackend(":memory:")
    db.init_schema()
    real = db.write_events
    calls = 0

    def flaky(events: list[Observation]) -> int:
        nonlocal calls
        calls += 1
        if calls > 4:
            raise ConnectionError("gone")
        return real(events)

    monkeypatch.setattr(db, "write_events", flaky)
    buf = MemoryBuffer(dlq_dir=tmp_path / "dead-letter")
    buf.put(_rows("p"), [])
    _run_writer(db, buf)
    stored = {o.observation_id for o in db.get_trace("p", "t1")}
    [batch] = _dead(buf, tmp_path)
    dead = {o["observation_id"] for o in batch["observations"]}
    assert calls == 5
    assert stored and not stored & dead
    assert stored | dead == {f"o{i}" for i in range(40)}


@pytest.fixture
def replay(
    backend: StorageBackend,
    buffer: IngestBuffer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[[], tuple[int, str]]:
    """``hfao ingest replay-dlq`` against the backend and buffer under test."""
    monkeypatch.setenv("HFAO_DUCKDB_PATH", str(tmp_path / "hfao.duckdb"))
    monkeypatch.setenv("HFAO_BODIES_PATH", str(tmp_path / "bodies"))
    monkeypatch.delenv("HFAO_REDIS_URL", raising=False)
    if isinstance(buffer, RedisBuffer):
        monkeypatch.setenv("HFAO_REDIS_URL", os.environ["HFAO_TEST_REDIS_URL"])
    if isinstance(backend, DuckDBBackend):
        monkeypatch.setenv("HFAO_BACKEND", "duckdb")
    else:
        monkeypatch.setenv("HFAO_BACKEND", "clickhouse")
        monkeypatch.setenv("HFAO_CLICKHOUSE_DSN", os.environ["HFAO_TEST_CLICKHOUSE_DSN"])

    def run() -> tuple[int, str]:
        result = CliRunner().invoke(cli_app, ["ingest", "replay-dlq"])
        assert result.exception is None or isinstance(result.exception, SystemExit)
        return result.exit_code, " ".join(result.output.split())

    return run


def test_replay_stores_batches_and_keeps_failing_rows(
    backend: StorageBackend,
    buffer: IngestBuffer,
    replay: Callable[[], tuple[int, str]],
    project: str,
    tmp_path: Path,
) -> None:
    buffer.put_dlq(_rows(project, bad=()), [_score("s", project=project)])
    assert replay()[0] == 0
    assert len(backend.get_trace(project, "t1")) == 40
    assert len(backend.get_scores(project, "t1")) == 1
    assert _dead(buffer, tmp_path) == []

    fresh = [_obs(f"b{i}", project=project, tokens=_BAD_TOKENS if i == 3 else 1) for i in range(9)]
    buffer.put_dlq(fresh, [])
    code, out = replay()
    assert code == 1
    assert "replayed 8 row(s); 1 row(s)" in out
    assert len(backend.get_trace(project, "t1")) == 48
    [left] = _dead(buffer, tmp_path)
    assert [o["observation_id"] for o in left["observations"]] == ["ob3"]
    # What still fails is neither lost nor duplicated by another run.
    assert replay()[0] == 1
    assert _dead(buffer, tmp_path) == [left]


def test_replay_never_overwrites_a_newer_row(
    backend: StorageBackend,
    buffer: IngestBuffer,
    replay: Callable[[], tuple[int, str]],
    project: str,
) -> None:
    old = msgspec.structs.replace(_obs(1, project=project), event_version=16, model="old")
    backend.write_events([msgspec.structs.replace(old, event_version=32, model="new")])
    buffer.put_dlq([old], [])
    assert replay()[0] == 0
    [row] = backend.get_trace(project, "t1")
    assert row.model == "new"


def test_replay_merges_dead_messages_once_their_span_is_stored(
    backend: StorageBackend,
    buffer: IngestBuffer,
    replay: Callable[[], tuple[int, str]],
    project: str,
    tmp_path: Path,
) -> None:
    event = MessageEvent(
        project_id=project,
        trace_id="t1",
        observation_id="o1",
        name="gen_ai.user.message",
        timestamp=_obs(1).start_time,
        message='{"role":"user","content":"hi"}',
    )
    buffer.put_dlq([], [], [event])
    assert replay()[0] == 1
    assert len(_dead(buffer, tmp_path)) == 1
    backend.write_events([_obs(1, project=project)])
    assert replay()[0] == 0
    [row] = backend.get_trace(project, "t1")
    assert json.loads(row.input or "")[0]["content"] == "hi"
    assert _dead(buffer, tmp_path) == []


def test_replay_interrupted_before_the_rows_are_stored_keeps_the_batch(
    backend: StorageBackend,
    buffer: IngestBuffer,
    replay: Callable[[], tuple[int, str]],
    project: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    buffer.put_dlq([_obs(1, project=project)], [_score("s", project=project)])
    before = _dead(buffer, tmp_path)

    def killed(self: StorageBackend, scores: list[Score]) -> int:
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(type(backend), "write_scores", killed)
        CliRunner().invoke(cli_app, ["ingest", "replay-dlq"], catch_exceptions=False)
    assert _dead(buffer, tmp_path) == before
    assert replay()[0] == 0
    assert len(backend.get_scores(project, "t1")) == 1


def test_replay_reports_unreadable_batches_and_goes_on(
    replay: Callable[[], tuple[int, str]],
    buffer: IngestBuffer,
    backend: StorageBackend,
    project: str,
    tmp_path: Path,
) -> None:
    if isinstance(buffer, RedisBuffer):
        import redis

        client: Any = redis.Redis.from_url(os.environ["HFAO_TEST_REDIS_URL"])
        client.xadd("hfao:dlq", {"payload": b"\xc1", "error": "x"})
        client.close()
    else:
        (tmp_path / "dead-letter").mkdir()
        (tmp_path / "dead-letter" / "0-junk.msgpack").write_bytes(b"\xc1")
    buffer.put_dlq([_obs(1, project=project)], [])
    code, out = replay()
    assert code == 1
    assert re.search(r"undecodable dead letter", out)
    assert len(backend.get_trace(project, "t1")) == 1
