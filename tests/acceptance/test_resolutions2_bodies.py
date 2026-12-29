"""Offloaded bodies are read back everywhere (SPEC §6.6, §16 Q-60).

Attribution and the MCP trace tools read at most 1 MiB of large bodies per
trace and mark what was cut. The cockpit serves a whole body as a download to
users who can read the project.
"""

from __future__ import annotations

import asyncio
import html
import importlib
import json
import os
import random
import re
import shutil
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlencode, urlparse

import httpx
import pytest
import zstandard
from hfao.auth import users
from hfao.compute.causal import judge as judge_mod
from hfao.compute.causal.pipeline import attribute_failure
from hfao.compute.causal.static import shares_substring, stage1_static
from hfao.config import HFAOConfig
from hfao.ingest.body_offload import (
    BODY_CUT,
    BODY_UNREADABLE,
    MAX_READ_BACK_BYTES,
    BodyOffloader,
    LocalBodyStore,
    read_back,
    stream_body,
)
from hfao.schema.events import Observation
from hfao.storage.clickhouse_backend import ClickHouseBackend, parse_dsn
from hfao.storage.control_plane import ControlPlane
from hfao.storage.duckdb_backend import DuckDBBackend

CH_DSN = os.environ.get("HFAO_TEST_CLICKHOUSE_DSN")
START = datetime(2026, 12, 1, tzinfo=timezone.utc)
MIB = 1024 * 1024
QUOTE = "the invoice 4711 was refunded twice on the same day"


def _obs(n: int, *, trace: str = "t1", project: str = "pa", **kw: Any) -> Observation:
    kw.setdefault("type", "GENERATION")
    return Observation(
        project_id=project,
        trace_id=trace,
        observation_id=f"o{n}",
        name=f"step {n}",
        start_time=START + timedelta(seconds=n),
        ingested_at=START,
        **kw,
    )


@pytest.fixture
def offload(tmp_path: Path) -> Callable[..., Observation]:
    offloader = BodyOffloader(LocalBodyStore(tmp_path / "bodies"), threshold_bytes=64 * 1024)
    return lambda n, **kw: offloader.offload(_obs(n, **kw))


@pytest.fixture(params=["duckdb", "clickhouse"])
def backend(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Any]:
    b: Any
    if request.param == "duckdb":
        b = DuckDBBackend(str(tmp_path / "hfao.duckdb"))
    else:
        if not CH_DSN:
            pytest.skip("HFAO_TEST_CLICKHOUSE_DSN not set")
        name = f"{parse_dsn(CH_DSN)['database']}_q60"
        admin: Any = ClickHouseBackend(CH_DSN)
        admin._client.command(f"DROP DATABASE IF EXISTS `{name}` SYNC")
        admin._client.command(f"CREATE DATABASE `{name}`")
        admin.close()
        b = ClickHouseBackend(urlparse(CH_DSN)._replace(path=f"/{name}").geturl())
    b.init_schema()
    yield b
    b.close()


# --------------------------------------------------------------------------- #
# The shared helper
# --------------------------------------------------------------------------- #


def _read(observations: Sequence[Observation]) -> int:
    return sum(len((o.input or "").encode()) + len((o.output or "").encode()) for o in observations)


def test_a_trace_within_the_cap_is_read_whole(offload: Callable[..., Observation]) -> None:
    # The first compresses to almost nothing: the order must not go by file size.
    noise = "".join(random.Random(1).choices("abcdefghijklmnop", k=100_000))
    stored = [offload(1, output="é" * 450_000), offload(2, input=noise, output="inline")]
    whole = read_back(stored)
    assert whole[0].output == "é" * 450_000
    assert (whole[1].input, whole[1].output) == (noise, "inline")
    assert all(type(o) is Observation for o in whole)
    # What storage returned is untouched, and nothing is written back.
    assert not stored[0].output and not stored[1].input


def test_a_huge_early_body_leaves_room_for_the_others(offload: Callable[..., Observation]) -> None:
    stored = [offload(0, output="x" * (3 * MIB))]
    stored += [offload(n, input="i" * 70_000, output="o" * 70_000) for n in range(1, 4)]
    got: list[Any] = read_back(stored)
    assert all(o.input == "i" * 70_000 and o.output == "o" * 70_000 for o in got[1:])
    assert got[0].output == "x" * (MAX_READ_BACK_BYTES - 6 * 70_000)
    assert (got[0].input_note, got[0].output_note) == (None, BODY_CUT)

    many = [offload(n, output=f"{n:03d}" + "é" * 40_000) for n in range(100)]
    got = read_back(many)
    assert _read(got) <= MAX_READ_BACK_BYTES
    assert all(o.output.startswith(f"{n:03d}é") and o.output_note for n, o in enumerate(got))
    assert got == read_back(many)


def test_a_missing_or_damaged_body_is_marked(
    offload: Callable[..., Observation], tmp_path: Path
) -> None:
    noise = "".join(random.Random(1).choices("abcdefghijklmnop", k=300_000))
    stored = [offload(n, output=noise) for n in range(4)]
    files = [Path((o.output_ref or "").removeprefix("file://")) for o in stored]
    files[0].unlink()
    files[1].write_bytes(files[1].read_bytes()[:90_000])  # a copy that broke off
    files[2].write_bytes(b"not zstd at all, but long enough")
    got: list[Any] = read_back(stored)
    for o in got[:3]:
        assert (o.output or "", o.output_note) == ("", BODY_UNREADABLE)
    assert got[3].output == noise


# --------------------------------------------------------------------------- #
# Attribution
# --------------------------------------------------------------------------- #


class _Judge(judge_mod.DeterministicJudge):
    """Keeps the prompt a real judge would send."""

    def attribute(
        self, observations: Sequence[Observation], candidates: Sequence[Observation]
    ) -> list[judge_mod.JudgeHypothesis]:
        self.steps = {
            step["observation_id"]: step
            for t in json.loads(judge_mod._render_trace(observations, candidates))["trajectories"]  # pyright: ignore[reportPrivateUsage]
            for step in t["trajectory"]
        }
        return super().attribute(observations, candidates)


def _attribute(backend: Any, observations: list[Observation]) -> tuple[Any, _Judge]:
    backend.write_events(observations)
    judge = _Judge()
    result = attribute_failure(
        backend, project_id="pa", trace_id="t1", config=HFAOConfig(), judge=judge
    )
    assert not result.skipped_judge
    return result, judge


def test_attribution_finds_evidence_in_large_bodies(
    backend: Any, offload: Callable[..., Observation]
) -> None:
    result, judge = _attribute(
        backend,
        [
            offload(1, type="RETRIEVAL", output="a" * 70_000 + QUOTE),
            offload(2, input=f"Context: {QUOTE} " + "b" * 70_000, status="error"),
        ],
    )
    static = [e for e in result.edges if e.method == "STATIC"]
    assert [(e.source_observation_id, e.target_observation_id) for e in static] == [("o1", "o2")]
    assert judge.steps["o2"]["input"].startswith(f"Context: {QUOTE}")
    assert "input_note" not in judge.steps["o2"]
    # Read back for this run only.
    assert all(o.input_ref or o.output_ref for o in backend.get_trace("pa", "t1"))
    assert not any(o.input or o.output for o in backend.get_trace("pa", "t1"))


def test_marks_are_for_the_judge_and_no_evidence(
    backend: Any, offload: Callable[..., Observation], tmp_path: Path
) -> None:
    # Both cut, or both gone: the marks are equal, the bodies are not.
    trace = [
        offload(1, output="a" * (2 * MIB)),
        offload(2, input="b" * (2 * MIB)),
        offload(3, output="c" * 70_000),
        offload(4, input="d" * 70_000, status="error"),
        _obs(5, type="TOOL", input="irrelevant", status="error"),
    ]
    for o in trace[2:4]:
        Path((o.input_ref or o.output_ref or "").removeprefix("file://")).unlink()
    assert len(BODY_CUT) > 32 and len(BODY_UNREADABLE) > 32
    result, judge = _attribute(backend, trace)
    assert [e for e in result.edges if e.method == "STATIC"] == []
    assert judge.steps["o4"]["input_note"] == BODY_UNREADABLE
    assert not judge.steps["o4"]["input"]

    shown = judge_mod._render_trace(read_back(trace), [trace[1]])  # pyright: ignore[reportPrivateUsage]
    assert BODY_CUT not in shown  # the row as stored has no note, only the copy does
    copies = read_back(trace)
    [step] = json.loads(judge_mod._render_trace(copies, [copies[1]]))["trajectories"][0][  # pyright: ignore[reportPrivateUsage]
        "trajectory"
    ]
    assert step["input_note"] == BODY_CUT
    assert step["input"] == "b" * 500


def _records(rng: random.Random, size: int) -> str:
    """Unique ids between equal separators longer than one index block."""
    return "".join(
        f"{rng.randrange(10**15):015d}BOILERPLATE-012345" for _ in range(size // 33)
    )


def _strings(rng: random.Random, size: int) -> str:
    return json.dumps([f"{rng.random():.17f} {rng.random():.17f}" for _ in range(size // 44)])


@pytest.mark.parametrize("text", [_records, _strings])
def test_stage1_stays_fast_with_the_cap_used_up(text: Callable[..., str]) -> None:
    # Before Q-60 no body was over 64 KiB; these took 10 s and more.
    rng = random.Random(7)
    trace = [
        _obs(n, input=text(rng, 2**17), output=text(rng, 2**17)) for n in range(4)
    ]
    started = time.perf_counter()
    assert stage1_static(trace) == []
    assert time.perf_counter() - started < 2.0  # §14.3


def test_the_faster_match_finds_the_same() -> None:
    rng = random.Random(3)
    for _ in range(300):
        a = "".join(rng.choices("ab", k=60))
        b = "".join(rng.choices("ab", k=60))
        for n in (1, 5, 8, 9):
            naive = any(a[i : i + n] in b for i in range(len(a) - n + 1))
            assert shares_substring(a, b, n) is naive


def test_deeply_nested_json_does_not_fail_attribution() -> None:
    deep = "[" * 200_000
    assert stage1_static([_obs(1, output=deep), _obs(2, input=deep)])


# --------------------------------------------------------------------------- #
# MCP
# --------------------------------------------------------------------------- #


@pytest.fixture
def mcp_trace(
    tmp_path: Path, backend: Any, offload: Callable[..., Observation]
) -> Iterator[Any]:
    from hfao.mcp_server.server import build_server

    cp = ControlPlane(f"sqlite:///{tmp_path / 'mcp.db'}")
    cp.init_schema()
    ws = cp.create_workspace(slug="acme", name="Acme")["id"]
    cp.create_project_with_id(workspace_id=ws, slug="pa", name="pa", project_id="pa")
    key, _ = cp.issue_api_key(workspace_id=ws, role="viewer", name="k")
    backend.write_events(
        [
            offload(1, input="i" * 70_000, output="o" * (2 * MIB)),
            offload(2, output="gone" * 20_000),
            _obs(3, output="small"),
        ]
    )
    shutil.rmtree(tmp_path / "bodies" / "pa" / "t1")
    offload(1, input="i" * 70_000, output="o" * (2 * MIB))
    yield build_server(HFAOConfig(), backend, cp), key
    cp.close()


@pytest.fixture
def as_key(monkeypatch: pytest.MonkeyPatch) -> Callable[[str], None]:
    def use(key: str) -> None:
        monkeypatch.setattr(
            "hfao.mcp_server.auth.get_http_headers",
            lambda **_: {"authorization": f"Bearer {key}"},
        )

    return use


@pytest.mark.parametrize("via", ["tool", "resource"])
def test_mcp_returns_large_bodies(
    via: str, mcp_trace: Any, as_key: Callable[[str], None], monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastmcp import Client
    from hfao.mcp_server import tools

    server, key = mcp_trace
    as_key(key)
    threads: list[threading.Thread] = []

    def spy(observations: Sequence[Observation]) -> list[Observation]:
        threads.append(threading.current_thread())
        return read_back(observations)

    monkeypatch.setattr(tools, "read_back", spy)

    async def call() -> dict[str, Any]:
        async with Client(server) as client:
            if via == "tool":
                res = await client.call_tool("get_trace", {"project": "pa", "trace_id": "t1"})
                return res.structured_content or {}
            [content] = await client.read_resource("hfao://traces/pa/t1")
            return json.loads(content.text)  # type: ignore[union-attr]  # a text resource

    got = {o["observation_id"]: o for o in asyncio.run(call())["observations"]}
    assert got["o1"]["input"] == "i" * 70_000
    assert got["o1"]["output"] == "o" * (MAX_READ_BACK_BYTES - 70_000)
    assert (got["o1"]["input_note"], got["o1"]["output_note"]) == (None, BODY_CUT)
    assert (got["o2"]["output"] or "", got["o2"]["output_note"]) == ("", BODY_UNREADABLE)
    assert got["o3"]["output"] == "small" and "output_note" not in got["o3"]
    assert threads and threading.main_thread() not in threads


# --------------------------------------------------------------------------- #
# The cockpit's download
# --------------------------------------------------------------------------- #

BIG = "é" * 300_000 + "\r\nline\n" + "z" * (2 * MIB) + "END"


@pytest.fixture
def cockpit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    monkeypatch.setenv("HFAO_DUCKDB_PATH", str(tmp_path / "hfao.duckdb"))
    monkeypatch.setenv("HFAO_BACKEND", "duckdb")
    monkeypatch.setenv("HFAO_CONTROL_PLANE_DSN", f"sqlite:///{tmp_path / 'control.db'}")
    monkeypatch.setenv("HFAO_PROJECT", "pa")
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    sys.modules.pop("apps.cockpit.cockpit", None)
    yield importlib.import_module("apps.cockpit.cockpit")
    sys.modules.pop("apps.cockpit.cockpit", None)


@pytest.fixture
def traces(tmp_path: Path, offload: Callable[..., Observation]) -> None:
    b = DuckDBBackend(str(tmp_path / "hfao.duckdb"))
    b.init_schema()
    b.write_events(
        [
            offload(1, input="hello", output=BIG),
            _obs(2, output="small"),
            offload(3, trace='t"<2>', input=BIG),
            offload(4, project="pb", trace="t4", output=BIG),
        ]
    )
    b.close()


@pytest.fixture
def server(cockpit: Any, traces: None, tmp_path: Path) -> Iterator[Callable[..., httpx.Client]]:
    """The cockpit with a login; call it for a client, signed in or not."""
    cp = ControlPlane(f"sqlite:///{tmp_path / 'control.db'}")
    cp.init_schema()
    for slug, pid, people in (
        ("acme", "pa", {"alice": "owner", "vera": "viewer"}),
        ("globex", "pb", {"bob": "owner"}),
    ):
        ws = cp.create_workspace(slug=slug, name=slug)["id"]
        cp.create_project_with_id(workspace_id=ws, slug=pid, name=pid, project_id=pid)
        for name, role in people.items():
            users.create(cp, username=name, password=f"pw-{name}", workspace_id=ws, role=role)
    cp.close()
    cockpit.demo.launch(
        prevent_thread_lock=True,
        quiet=True,
        auth=cockpit.launch_auth(),
        app_kwargs=cockpit.app_kwargs(),
    )
    clients: list[httpx.Client] = []

    def client(name: str | None = None) -> httpx.Client:
        c = httpx.Client(base_url=cockpit.demo.local_url, timeout=30)
        clients.append(c)
        if name:
            r = c.post("login", data={"username": name, "password": f"pw-{name}"})
            assert r.status_code == 200
        return c

    try:
        yield client
    finally:
        for c in clients:
            c.close()
        cockpit.demo.close()


def _url(cockpit: Any, **change: str) -> str:
    query = {"project": "pa", "trace_id": "t1", "observation_id": "o1", "field": "output"}
    return f"{cockpit.BODY_ROUTE.lstrip('/')}?{urlencode({**query, **change})}"


def test_download_needs_a_login_and_the_project(
    cockpit: Any, server: Callable[..., httpx.Client]
) -> None:
    url = _url(cockpit)
    r = server("vera").get(url)
    assert r.status_code == 200
    assert r.content == BIG.encode()
    assert r.headers["content-disposition"] == 'attachment; filename="o1.output.txt"'
    assert r.headers["content-type"] == "text/plain; charset=utf-8"
    assert "no-store" in r.headers["cache-control"]

    assert server().get(url).status_code == 401
    bob = server("bob")
    refused = bob.get(url)
    assert refused.status_code == 403 and "z" * 100 not in refused.text
    # Neither an empty project (the configured one) nor a foreign trace helps.
    assert bob.get(_url(cockpit, project="")).status_code == 403
    assert bob.get(_url(cockpit, project="pb")).status_code == 404
    assert bob.get(_url(cockpit, project="pb", trace_id="t4", observation_id="o4")).is_success


def test_download_takes_no_paths(cockpit: Any, server: Callable[..., httpx.Client]) -> None:
    alice = server("alice")
    assert alice.get(_url(cockpit, observation_id="o2")).status_code == 404  # inline body
    assert alice.get(_url(cockpit, field="input")).status_code == 404
    assert alice.get(_url(cockpit, field="output_ref")).status_code == 400
    assert alice.get(cockpit.BODY_ROUTE.lstrip("/")).status_code == 400
    for name in ("observation_id", "trace_id"):
        for value in ("../../etc/passwd", "file:///etc/passwd", ""):
            assert alice.get(_url(cockpit, **{name: value})).status_code == 404


def test_download_reports_a_missing_or_damaged_body(
    cockpit: Any, server: Callable[..., httpx.Client], tmp_path: Path
) -> None:
    alice = server("alice")
    [path] = (tmp_path / "bodies" / "pa" / "t1").iterdir()
    noise = "".join(random.Random(1).choices("abcdefghijklmnop", k=3 * MIB))
    path.write_bytes(zstandard.ZstdCompressor().compress(noise.encode())[: MIB])
    with pytest.raises(httpx.RemoteProtocolError):  # not a short file that looks complete
        alice.get(_url(cockpit))
    path.unlink()
    r = alice.get(_url(cockpit))
    assert r.status_code == 404
    assert "cannot be read here" in r.text and str(tmp_path) not in r.text


def test_a_body_is_streamed_in_chunks(offload: Callable[..., Observation]) -> None:
    ref = offload(1, output=BIG).output_ref
    assert ref is not None
    size, chunks = stream_body(ref)
    parts = list(chunks)
    assert max(map(len, parts)) <= 256 * 1024 < len(b"".join(parts)) == size
    assert b"".join(parts).decode() == BIG


def test_download_without_users_and_after_the_first_one(
    cockpit: Any, traces: None, tmp_path: Path
) -> None:
    cockpit.demo.launch(prevent_thread_lock=True, quiet=True, app_kwargs=cockpit.app_kwargs())
    try:
        url = f"{cockpit.demo.local_url}{_url(cockpit)}"
        assert httpx.get(url).content == BIG.encode()
        cp = ControlPlane(f"sqlite:///{tmp_path / 'control.db'}")
        ws = cp.create_workspace(slug="acme", name="acme")["id"]
        users.create(cp, username="a", password="pw", workspace_id=ws, role="owner")
        cp.close()
        assert httpx.get(url).status_code == 401
    finally:
        cockpit.demo.close()


def test_download_in_a_space_uses_the_hugging_face_login(
    cockpit: Any, traces: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from starlette.requests import Request

    monkeypatch.setattr(cockpit, "IN_SPACE", True)
    cp = ControlPlane(f"sqlite:///{tmp_path / 'control.db'}")
    cp.init_schema()
    ws = cp.create_workspace(slug="acme", name="acme")["id"]
    cp.create_project_with_id(workspace_id=ws, slug="pa", name="pa", project_id="pa")
    users.create(cp, username="alice", password="pw", workspace_id=ws, role="viewer")
    cp.close()

    def status(name: str | None) -> int:
        profile = {"name": name, "preferred_username": name, "profile": "", "picture": ""}
        info = {"userinfo": profile, "expires_at": time.time() + 60}
        scope = {
            "type": "http",
            "headers": [],
            "app": SimpleNamespace(tokens={}, cookie_id="x"),
            "session": {"oauth_info": info} if name else {},
            "query_string": _url(cockpit).split("?")[1].encode(),
        }
        return asyncio.run(cockpit._download_body(Request(scope))).status_code

    assert [status(None), status("stranger"), status("alice")] == [401, 403, 200]


def test_trace_detail_offers_only_offloaded_bodies(
    cockpit: Any, server: Callable[..., httpx.Client], tmp_path: Path
) -> None:
    from gradio_client import Client

    alice = server("alice")
    ui = Client(cockpit.demo.local_url, auth=("alice", "pw-alice"), verbose=False)
    for trace, expected in (("t1", 1), ('t"<2>', 1)):
        page, chat, *_ = ui.predict("pa", trace, api_name="/cockpit.read.trace_detail")
        hrefs = re.findall(r'<a href="([^"]+)" download>', page)
        assert len(hrefs) == expected
        assert alice.get(html.unescape(hrefs[0])).content == BIG.encode()
        assert "Download the whole" in str(chat)
        assert str(tmp_path) not in page + str(chat) and "file:" not in page + str(chat)


def test_hfao_up_serves_the_download(cockpit: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from hfao.cli import app
    from typer.testing import CliRunner

    launched: list[Any] = []
    monkeypatch.setattr(cockpit.demo, "launch", lambda **kw: launched.append(kw))
    monkeypatch.setattr("hfao.services.run_up", lambda _, **kw: kw["start_cockpit"](None))
    assert CliRunner().invoke(app, ["up"]).exit_code == 0
    [route] = launched[0]["app_kwargs"]["routes"]
    assert route.path == cockpit.BODY_ROUTE
