"""Regression tests for confirmed insight-routing defects (SPEC §16 Q-19).

Each test here failed before its fix and passes after:

  - a raising webhook / agent dispatcher does not skip remaining subscribers
  - ``auto:prompt_owner:<name>`` resolves within the routed project only
  - ``InsightRouter.route(insight) -> list[Delivery]`` exists (Q-19 (b))
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from hfao.compute.routing import Delivery, InsightRouter
from hfao.schema.insights import Insight
from hfao.storage.control_plane import ControlPlane


@pytest.fixture
def control(tmp_path: Path) -> Iterator[ControlPlane]:
    c = ControlPlane(f"sqlite:///{tmp_path / 'cp.db'}")
    c.init_schema()
    yield c
    c.close()


@pytest.fixture
def ws(control: ControlPlane) -> str:
    w = control.create_workspace(slug="acme", name="Acme")
    for pid in ("p1", "p2"):
        control.create_project_with_id(
            project_id=pid, workspace_id=w["id"], slug=pid, name=pid
        )
    return str(w["id"])


class Webhook:
    def __init__(self, *, raise_for: set[str] | None = None) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.raise_for = raise_for or set()

    def __call__(self, url: str, payload: dict[str, Any]) -> tuple[bool, str | None]:
        self.calls.append((url, payload))
        if url in self.raise_for:
            raise RuntimeError("transport exploded")
        return True, None


class Dispatcher:
    def __init__(self, *, raise_for: set[str] | None = None) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.raise_for = raise_for or set()

    def dispatch(self, *, agent_id: str, payload: dict[str, Any]) -> tuple[bool, str | None]:
        self.calls.append((agent_id, payload))
        if agent_id in self.raise_for:
            raise RuntimeError("agent exploded")
        return True, None


def _route(router: InsightRouter, project: str, ws: str) -> Any:
    return router.route_insight(
        project_id=project,
        kind="trend_shift",
        signal_name="error_rate_per_hour",
        severity="warning",
        payload={"k": "v"},
        workspace_id=ws,
    )


def test_router_raising_webhook_does_not_skip_other_subscribers(
    control: ControlPlane, ws: str
) -> None:
    control.upsert_subscription(
        project_id="p1", subscriber_kind="user", subscriber_id="user:a@x",
        channels=["https://boom.example/a"],
    )
    control.upsert_subscription(
        project_id="p1", subscriber_kind="user", subscriber_id="user:b@x",
        channels=["https://ok.example/b"],
    )
    webhook = Webhook(raise_for={"https://boom.example/a"})
    res = _route(InsightRouter(control=control, webhook=webhook), "p1", ws)
    assert "https://ok.example/b" in [c[0] for c in webhook.calls]
    assert len(res.deliveries) == 2
    assert len(res.webhook_failures) == 1
    assert "transport exploded" in res.webhook_failures[0]


def test_router_raising_agent_dispatcher_does_not_skip_other_subscribers(
    control: ControlPlane, ws: str
) -> None:
    control.upsert_subscription(
        project_id="p1", subscriber_kind="agent", subscriber_id="agent:bad",
    )
    control.upsert_subscription(
        project_id="p1", subscriber_kind="agent", subscriber_id="agent:good",
    )
    dispatcher = Dispatcher(raise_for={"agent:bad"})
    res = _route(
        InsightRouter(control=control, webhook=Webhook(), agent_dispatcher=dispatcher),
        "p1",
        ws,
    )
    assert {c[0] for c in dispatcher.calls} == {"agent:bad", "agent:good"}
    assert len(res.deliveries) == 2
    assert len(res.agent_failures) == 1
    assert "agent exploded" in res.agent_failures[0]


def test_auto_prompt_owner_resolves_within_routed_project(
    control: ControlPlane, ws: str
) -> None:
    control.record_audit(
        workspace_id=ws, actor="alice@example.com",
        action="create_prompt_version", target="p1/greet@v1",
    )
    control.record_audit(
        workspace_id=ws, actor="mallory@example.com",
        action="create_prompt_version", target="p2/greet@v1",
    )
    for pid in ("p1", "p2"):
        control.upsert_subscription(
            project_id=pid, subscriber_kind="user",
            subscriber_id="auto:prompt_owner:greet",
            channels=[f"https://hook.example/{pid}"],
        )
    router = InsightRouter(control=control, webhook=Webhook())
    assert [d.subscriber_id for d in _route(router, "p1", ws).deliveries] == [
        "user:alice@example.com"
    ]
    assert [d.subscriber_id for d in _route(router, "p2", ws).deliveries] == [
        "user:mallory@example.com"
    ]


def test_router_route_accepts_insight_struct_and_returns_deliveries(
    control: ControlPlane, ws: str
) -> None:
    user_sub = control.upsert_subscription(
        project_id="p1", subscriber_kind="user", subscriber_id="user:a@x",
        channels=["https://hook.example/a"],
    )
    agent_sub = control.upsert_subscription(
        project_id="p1", subscriber_kind="agent", subscriber_id="agent:bot",
    )
    insight = Insight(
        project_id="p1",
        id="ins_1",
        kind="trend_shift",
        severity="warning",
        signal_name="error_rate_per_hour",
        baseline_value=0.1,
        current_value=0.9,
        observed_at=datetime(2026, 6, 4, 12, tzinfo=timezone.utc),
        evidence_sql="SELECT 1 AS value",
        confidence=0.95,
        summary="spike",
    )
    webhook = Webhook()
    dispatcher = Dispatcher()
    router = InsightRouter(control=control, webhook=webhook, agent_dispatcher=dispatcher)
    deliveries = router.route(insight)
    assert all(isinstance(d, Delivery) for d in deliveries)
    assert {d.subscription_id for d in deliveries} == {user_sub["id"], agent_sub["id"]}
    for payload in (webhook.calls[0][1], dispatcher.calls[0][1]):
        assert payload["insight_id"] == "ins_1"
        assert payload["kind"] == "trend_shift"
        assert payload["signal_name"] == "error_rate_per_hour"
        assert payload["severity"] == "warning"
    direct = router.route_insight(
        project_id="p1", kind="trend_shift", signal_name="error_rate_per_hour",
        severity="warning", payload={},
    )
    assert deliveries == direct.deliveries


def test_auto_prompt_owner_not_matched_by_suffix_project(
    control: ControlPlane, ws: str
) -> None:
    """Project ``demo`` must not resolve ``my-demo``'s prompt author."""
    control.create_project_with_id(
        project_id="my-demo", workspace_id=ws, slug="my-demo", name="my-demo"
    )
    control.create_project_with_id(
        project_id="demo", workspace_id=ws, slug="demo", name="demo"
    )
    control.record_audit(
        workspace_id=ws, actor="mallory@example.com",
        action="create_prompt_version", target="my-demo/greet@v1",
    )
    control.upsert_subscription(
        project_id="demo", subscriber_kind="user",
        subscriber_id="auto:prompt_owner:greet",
        channels=["https://hook.example/demo"],
    )
    router = InsightRouter(control=control, webhook=Webhook())
    assert _route(router, "demo", ws).deliveries == []


def test_auto_prompt_owner_treats_like_wildcards_literally(
    control: ControlPlane, ws: str
) -> None:
    """``_`` / ``%`` in a project id or prompt name are not LIKE wildcards."""
    control.record_audit(
        workspace_id=ws, actor="mallory@example.com",
        action="create_prompt_version", target="p1/greetXv1@v1",
    )
    control.upsert_subscription(
        project_id="p1", subscriber_kind="user",
        subscriber_id="auto:prompt_owner:greet_v1",
        channels=["https://hook.example/p1"],
    )
    router = InsightRouter(control=control, webhook=Webhook())
    assert _route(router, "p1", ws).deliveries == []
    assert (
        control.latest_audit_actor(
            workspace_id=ws, action="create_prompt_version", target_prefix="p%/"
        )
        is None
    )
