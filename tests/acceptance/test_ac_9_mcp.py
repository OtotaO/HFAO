"""AC §9 acceptance tests — HFAO-as-MCP server.

Covers §9.4:

    - test_mcp_streamable_http_handshake
    - test_list_traces_requires_auth
    - test_score_observation_blocked_in_readonly
    - test_get_causal_attribution_returns_replay_flag
    - test_workspace_isolation_enforced
    - test_mcp_resource_uri_resolves

The tests run a real uvicorn server in a background thread and connect with
``fastmcp.Client`` over Streamable HTTP (§9.1), so per-request ``Authorization``
header propagation and workspace isolation are exercised end-to-end. Async
calls are driven with ``asyncio.run`` to avoid a pytest-async plugin dependency.
"""

from __future__ import annotations

import asyncio
import contextlib
import socket
import threading
import time
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
import uvicorn
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from hfao.config import HFAOConfig
from hfao.mcp_server.server import MCP_PATH, build_asgi_app
from hfao.schema.causal import CausalEdge
from hfao.schema.events import CostBreakdown, Observation, TokenUsage
from hfao.storage.control_plane import ControlPlane
from hfao.storage.duckdb_backend import DuckDBBackend

_NOW = datetime(2026, 4, 1, 12, 0, 0, tzinfo=timezone.utc)


class Env:
    """A configured control plane + backend with two isolated workspaces."""

    def __init__(self) -> None:
        self.control = ControlPlane("sqlite:///:memory:")
        self.control.init_schema()
        ws_a = self.control.create_workspace(slug="acme", name="Acme")
        ws_b = self.control.create_workspace(slug="globex", name="Globex")
        self.project_a = self.control.create_project(
            workspace_id=ws_a["id"], slug="demo", name="Demo"
        )["id"]
        self.project_b = self.control.create_project(
            workspace_id=ws_b["id"], slug="other", name="Other"
        )["id"]
        self.key_a, _ = self.control.issue_api_key(
            workspace_id=ws_a["id"], role="admin", name="a"
        )
        self.key_b, _ = self.control.issue_api_key(
            workspace_id=ws_b["id"], role="admin", name="b"
        )
        self.ws_a_id: str = ws_a["id"]
        self.ws_b_id: str = ws_b["id"]
        self.viewer_key_a, _ = self.control.issue_api_key(
            workspace_id=ws_a["id"], role="viewer", name="a-viewer"
        )
        self.member_key_a, _ = self.control.issue_api_key(
            workspace_id=ws_a["id"], role="member", name="a-member"
        )

        self.backend = DuckDBBackend(":memory:")
        self.backend.init_schema()
        self.backend.write_events(
            [
                Observation(
                    project_id=self.project_a,
                    trace_id="t1",
                    observation_id="o1",
                    name="generate",
                    type="GENERATION",
                    start_time=_NOW,
                    end_time=_NOW + timedelta(milliseconds=5),
                    duration_ms=5,
                    ingested_at=_NOW,
                    status="error",
                    usage=TokenUsage(total_tokens=42),
                    cost=CostBreakdown(total_cost_usd=0.01),
                    event_version=1,
                ),
                # Another tenant's trace with a confidential body: nothing a
                # workspace-A key does may ever surface it.
                Observation(
                    project_id=self.project_b,
                    trace_id="SECRET_B",
                    observation_id="ob1",
                    name="globex-generate",
                    type="GENERATION",
                    start_time=_NOW,
                    end_time=_NOW + timedelta(milliseconds=5),
                    duration_ms=5,
                    ingested_at=_NOW,
                    input="globex confidential prompt: launch code 4711",
                    event_version=1,
                ),
            ]
        )
        self.backend.write_causal_edges(
            [
                CausalEdge(
                    project_id=self.project_a,
                    trace_id="t1",
                    source_observation_id="o1",
                    target_observation_id="o1",
                    edge_type="DECISIVE_ERROR",
                    confidence=0.82,
                    method="LLM_JUDGE",
                    evidence="malformed tool arguments led to the failure",
                    replay_supported=True,
                    judge_model="claude-haiku-4-5",
                    computed_at=_NOW,
                )
            ]
        )


@contextlib.contextmanager
def _running(app: Any) -> Iterator[str]:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 15
    while not server.started and time.time() < deadline:
        time.sleep(0.02)
    if not server.started:
        raise RuntimeError("MCP server did not start in time")
    try:
        yield f"http://127.0.0.1:{port}{MCP_PATH}"
    finally:
        server.should_exit = True
        thread.join(timeout=15)


@pytest.fixture
def env() -> Env:
    return Env()


@pytest.fixture
def server_url(env: Env) -> Iterator[str]:
    app = build_asgi_app(HFAOConfig(), env.backend, env.control)
    with _running(app) as url:
        yield url


def _client(url: str, key: str | None) -> Client:
    headers = {"Authorization": f"Bearer {key}"} if key else None
    return Client(StreamableHttpTransport(url=url, headers=headers))


def _run(coro: Any) -> Any:
    return asyncio.run(coro)


# --------------------------------------------------------------------------- #


def test_mcp_streamable_http_handshake(server_url: str) -> None:
    async def go() -> list[str]:
        async with _client(server_url, None) as client:
            return sorted(t.name for t in await client.list_tools())

    names = _run(go())
    expected = {
        "list_traces",
        "get_trace",
        "search_traces",
        "get_causal_attribution",
        "list_decisive_errors",
        "compare_runs",
        "run_eval",
        "get_prompt",
        "list_prompts",
        "score_observation",
        "get_cost_by",
    }
    assert expected.issubset(set(names))


def test_list_traces_requires_auth(server_url: str, env: Env) -> None:
    async def go() -> None:
        async with _client(server_url, None) as client:
            await client.call_tool("list_traces", {"project": env.project_a})

    with pytest.raises(Exception) as exc:  # noqa: PT011 - fastmcp ToolError
        _run(go())
    assert "authentication" in str(exc.value).lower()


def test_get_causal_attribution_returns_replay_flag(
    server_url: str, env: Env
) -> None:
    async def go() -> dict[str, Any]:
        async with _client(server_url, env.key_a) as client:
            result = await client.call_tool(
                "get_causal_attribution",
                {"project": env.project_a, "trace_id": "t1"},
            )
            return result.data

    data = _run(go())
    assert "hypotheses" in data["disclaimer"].lower()  # "hypotheses, not verdicts"
    top = data["hypotheses"][0]
    assert top["replay_supported"] is True
    assert top["method"] == "LLM_JUDGE"
    assert "confidence" in top


def test_failure_and_comparison_surfaces(server_url: str, env: Env) -> None:
    """§9.2 ``list_decisive_errors``, ``compare_runs`` and ``explain_failure``."""

    async def go() -> tuple[Any, Any, Any, Any]:
        async with _client(server_url, env.key_a) as client:
            window = {"project": env.project_a, "since": "3650d"}
            found = await client.call_tool("list_decisive_errors", window)
            none = await client.call_tool(
                "list_decisive_errors", {**window, "min_confidence": 0.9}
            )
            compared = await client.call_tool(
                "compare_runs",
                {"project": env.project_a, "trace_id_a": "t1", "trace_id_b": "SECRET_B"},
            )
            prompt = await client.get_prompt(
                "explain_failure", {"project": env.project_a, "trace_id": "t1"}
            )
            return (
                found.structured_content,
                none.structured_content,
                compared.structured_content,
                prompt,
            )

    found, none, compared, prompt = _run(go())
    [error] = found["result"]
    assert (error["trace_id"], error["confidence"]) == ("t1", 0.82)
    assert none["result"] == []
    assert compared["a"]["span_count"] == 1
    assert compared["a"]["total_tokens"] == 42
    assert compared["a"]["has_error"] is True
    assert compared["b"]["span_count"] == 0  # another project's trace stays hidden
    text = str(prompt.messages[0].content)
    assert "t1" in text and "hypotheses" in text.lower()


def test_score_observation_blocked_in_readonly(env: Env) -> None:
    read_only = HFAOConfig(mcp_read_only=True)
    app = build_asgi_app(read_only, env.backend, env.control)

    async def go(url: str) -> None:
        async with _client(url, env.key_a) as client:
            await client.call_tool(
                "score_observation",
                {
                    "project": env.project_a,
                    "trace_id": "t1",
                    "observation_id": "o1",
                    "name": "quality",
                    "value": 1.0,
                },
            )

    with _running(app) as url, pytest.raises(Exception) as exc:  # noqa: PT011
        _run(go(url))
    assert "read-only" in str(exc.value).lower()


def test_score_observation_writes_when_writable(server_url: str, env: Env) -> None:
    async def go() -> dict[str, Any]:
        async with _client(server_url, env.key_a) as client:
            result = await client.call_tool(
                "score_observation",
                {
                    "project": env.project_a,
                    "trace_id": "t1",
                    "observation_id": "o1",
                    "name": "quality",
                    "value": 0.5,
                    "comment": "ok",
                },
            )
            return result.data

    data = _run(go())
    assert data["name"] == "quality"
    assert data["source"] == "ANNOTATION"
    persisted = env.backend.get_scores(env.project_a, "t1")
    assert any(s.name == "quality" and s.value == 0.5 for s in persisted)


def test_workspace_isolation_enforced(server_url: str, env: Env) -> None:
    async def go() -> None:
        # key_a belongs to workspace "acme"; project_b belongs to "globex".
        async with _client(server_url, env.key_a) as client:
            await client.call_tool("get_trace", {"project": env.project_b, "trace_id": "t1"})

    with pytest.raises(Exception) as exc:  # noqa: PT011 - fastmcp ToolError
        _run(go())
    assert "not in workspace" in str(exc.value).lower()


def test_mcp_resource_uri_resolves(server_url: str, env: Env) -> None:
    async def go() -> str:
        async with _client(server_url, env.key_a) as client:
            contents = await client.read_resource(
                f"hfao://traces/{env.project_a}/t1"
            )
            return contents[0].text  # type: ignore[union-attr]

    text = _run(go())
    assert "observations" in text
    assert "o1" in text


# --------------------------------------------------------------------------- #
# Regressions beyond the §9.4 minimum (workspace isolation, §9.3).
# --------------------------------------------------------------------------- #

_WHERE_ESCAPES = [
    "1=0) OR (1=1",
    "1=1) /* x */ OR (1=1",
    "1=1) --",
    "trace_id IN (SELECT trace_id FROM main.events)",
    "CAST((SELECT input FROM main.events WHERE trace_id='SECRET_B' LIMIT 1) "
    "AS INTEGER) = 1",
    "CAST((SELECT content FROM read_text('/etc/hostname')) AS INTEGER) = 1",
    "(SELECT count(*) FROM read_blob('/etc/passwd')) > 0",
    "project_id <> ''",
]


def _call_error(url: str, key: str, tool: str, args: dict[str, Any]) -> str:
    async def go() -> None:
        async with _client(url, key) as client:
            await client.call_tool(tool, args)

    with pytest.raises(Exception) as exc:  # noqa: PT011 - fastmcp ToolError
        _run(go())
    return str(exc.value)


@pytest.mark.parametrize("where", _WHERE_ESCAPES)
def test_list_traces_where_cannot_escape_project(
    server_url: str, env: Env, where: str
) -> None:
    hostname = socket.gethostname()
    for key in (env.key_a, env.viewer_key_a):
        message = _call_error(
            server_url, key, "list_traces", {"project": env.project_a, "where": where}
        )
        assert "SECRET_B" not in message.replace(where, "")
        assert "4711" not in message
        assert hostname not in message.replace(where, "")


def _list_traces(url: str, key: str, project: str, where: str) -> list[str]:
    async def go() -> list[str]:
        async with _client(url, key) as client:
            result = await client.call_tool(
                "list_traces", {"project": project, "where": where}
            )
            return [row["trace_id"] for row in result.structured_content["result"]]  # type: ignore[index]  # fastmcp wraps list results

    return _run(go())


def test_list_traces_where_allowed_filters_still_work(
    server_url: str, env: Env
) -> None:
    for where in (
        "1=1",
        "status = 'error'",
        "total_tokens > 10 AND model IS NULL",
        "lower(name) LIKE 'gen%' AND trace_id IN ('t1', 't2')",
    ):
        assert _list_traces(server_url, env.key_a, env.project_a, where) == ["t1"], where


def test_list_traces_engine_error_is_not_echoed(server_url: str, env: Env) -> None:
    # Grammatically allowed but fails at the engine (type mismatch): the raw
    # DuckDB message must not reach the caller.
    message = _call_error(
        server_url,
        env.key_a,
        "list_traces",
        {"project": env.project_a, "where": "start_time = 'not-a-time'"},
    )
    assert "invalid where filter" in message
    assert "Conversion Error" not in message


def test_unknown_and_foreign_project_errors_are_indistinguishable(
    server_url: str, env: Env
) -> None:
    foreign = _call_error(
        server_url, env.key_a, "list_traces", {"project": env.project_b}
    )
    unknown = _call_error(server_url, env.key_a, "list_traces", {"project": "nope"})
    assert "not in workspace" in foreign.lower()
    assert unknown.replace("nope", env.project_b) == foreign


def test_tool_errors_are_clean(server_url: str, env: Env) -> None:
    missing = _call_error(
        server_url, env.key_a, "get_insight", {"project": env.project_a, "insight_id": "x"}
    )
    assert "no insight" in missing
    assert "('" not in missing

    huge = _call_error(
        server_url,
        env.key_a,
        "get_cost_by",
        {"project": env.project_a, "group_by": ["model"], "window": "99999999999w"},
    )
    assert "invalid window" in huge
    near_max = _call_error(
        server_url,
        env.key_a,
        "list_insights",
        {"project": env.project_a, "since": "999999999d"},
    )
    assert "invalid window" in near_max

    for tool, extra in (
        ("list_traces", {}),
        ("search_traces", {"query": "x"}),
        ("list_insights", {}),
    ):
        message = _call_error(
            server_url, env.key_a, tool, {"project": env.project_a, "limit": -1, **extra}
        )
        assert "limit must be >= 0" in message
        assert "Binder Error" not in message


# --------------------------------------------------------------------------- #
# RBAC (§13.2), read-only gate (§9.1) and audit on MCP write tools.
# --------------------------------------------------------------------------- #


def _seed_dataset(env: Env) -> str:
    ds = env.control.create_dataset(project_id=env.project_a, name="ds")
    env.control.add_dataset_item(
        project_id=env.project_a, dataset_id=ds["id"], input="hi", expected_output="hi"
    )
    return str(ds["id"])


def _call_ok(url: str, key: str, tool: str, args: dict[str, Any]) -> Any:
    async def go() -> Any:
        async with _client(url, key) as client:
            return (await client.call_tool(tool, args)).data

    return _run(go())


def _sub_args(env: Env) -> dict[str, Any]:
    return {
        "project": env.project_a,
        "subscriber_kind": "role",
        "subscriber_id": "oncall",
        "channels": ["http://127.0.0.1:9/hook"],
    }


def _score_args(env: Env) -> dict[str, Any]:
    return {
        "project": env.project_a,
        "trace_id": "t1",
        "observation_id": "o1",
        "name": "quality",
        "value": 1.0,
    }


def _eval_scores(env: Env) -> int:
    rows = env.backend.execute_readonly_sql(
        env.project_a, "SELECT count(*) AS n FROM scores WHERE eval_run_id IS NOT NULL"
    )
    return int(rows[0]["n"])


def test_viewer_key_cannot_write_via_mcp(server_url: str, env: Env) -> None:
    dataset = _seed_dataset(env)
    for tool, args in (
        ("score_observation", _score_args(env)),
        ("create_subscription", _sub_args(env)),
        (
            "run_eval",
            {"project": env.project_a, "dataset": dataset, "evaluators": ["exact_match"]},
        ),
    ):
        message = _call_error(server_url, env.viewer_key_a, tool, args)
        assert "lacks permission" in message, tool
    assert env.backend.get_scores(env.project_a, "t1") == []
    assert env.control.list_subscriptions(project_id=env.project_a) == []
    assert _eval_scores(env) == 0
    assert env.control.list_audit(env.ws_a_id) == []
    # Reads still work for a viewer.
    assert _list_traces(server_url, env.viewer_key_a, env.project_a, "1=1") == ["t1"]
    trace = _call_ok(
        server_url, env.viewer_key_a, "get_trace", {"project": env.project_a, "trace_id": "t1"}
    )
    assert trace["trace_id"] == "t1"


def test_member_key_can_score_but_not_subscribe(server_url: str, env: Env) -> None:
    dataset = _seed_dataset(env)
    _call_ok(server_url, env.member_key_a, "score_observation", _score_args(env))
    run = _call_ok(
        server_url,
        env.member_key_a,
        "run_eval",
        {"project": env.project_a, "dataset": dataset, "evaluators": ["exact_match"]},
    )
    assert run["status"] == "done"
    message = _call_error(server_url, env.member_key_a, "create_subscription", _sub_args(env))
    assert "lacks permission" in message
    assert env.control.list_subscriptions(project_id=env.project_a) == []


def test_admin_key_can_create_subscription(
    server_url: str, env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HFAO_WEBHOOK_ALLOW_PRIVATE", "true")  # loopback channel (Q-33)
    sub = _call_ok(server_url, env.key_a, "create_subscription", _sub_args(env))
    assert [s["id"] for s in env.control.list_subscriptions(project_id=env.project_a)] == [
        sub["id"]
    ]


def test_unknown_role_is_denied_not_keyerror(env: Env) -> None:
    from hfao.auth.rbac import Permission
    from hfao.mcp_server.auth import (
        AuthError,
        Identity,
        authorize_project_permission,
        bind_identity,
    )

    odd = Identity(workspace_id=env.ws_a_id, workspace_slug="acme", role="root", key_id="k")
    with bind_identity(odd), pytest.raises(AuthError, match="lacks permission"):
        authorize_project_permission(env.control, env.project_a, Permission.TRACE_READ)


def test_run_eval_blocked_in_readonly(env: Env) -> None:
    dataset = _seed_dataset(env)
    app = build_asgi_app(HFAOConfig(mcp_read_only=True), env.backend, env.control)
    args = {"project": env.project_a, "dataset": dataset, "evaluators": ["exact_match"]}
    with _running(app) as url:
        message = _call_error(url, env.key_a, "run_eval", args)
    assert "read-only" in message.lower()
    assert _eval_scores(env) == 0


def test_mcp_write_tools_record_audit(
    server_url: str, env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HFAO_WEBHOOK_ALLOW_PRIVATE", "true")  # loopback channel (Q-33)
    dataset = _seed_dataset(env)
    sub = _call_ok(server_url, env.key_a, "create_subscription", _sub_args(env))
    run = _call_ok(
        server_url,
        env.key_a,
        "run_eval",
        {"project": env.project_a, "dataset": dataset, "evaluators": ["exact_match"]},
    )
    key_row = env.control.verify_api_key(env.key_a)
    assert key_row is not None
    audit = {a["action"]: a for a in env.control.list_audit(env.ws_a_id)}
    assert {"create_subscription", "run_eval"} <= set(audit)
    assert audit["create_subscription"]["actor"] == key_row["id"]
    assert audit["create_subscription"]["target"].endswith(sub["id"])
    assert audit["run_eval"]["actor"] == key_row["id"]
    assert audit["run_eval"]["target"].endswith(run["id"])
