"""Regression tests for confirmed monitor-engine defects (SPEC §8.4).

Each test here failed before its fix and passes after:

  - LLMSQLGenerator sends the description to the judge and validates the SQL
  - MonitorWorker cadence honours each monitor's window (``evaluate_due``)
  - one failing monitor / raising webhook does not abort the pass or lose
    the alert record
  - NULL / non-numeric / empty results are "no data", not 0.0
  - keyword templates match whole words, most-specific first; invalid
    windows are rejected at create time
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, get_args

import pytest
from hfao.compute.causal.judge import JudgeHypothesis
from hfao.compute.monitor import (
    LLM_SQL_SYSTEM_PROMPT,
    KeywordTemplateGenerator,
    LLMSQLGenerator,
    MonitorEngine,
    MonitorWorker,
    create_monitor,
)
from hfao.schema.events import CostBreakdown, Observation, ObservationType, TokenUsage
from hfao.storage.control_plane import ControlPlane
from hfao.storage.duckdb_backend import DuckDBBackend


def _obs(obs_id: str, *, status: str = "ok", base_time: datetime | None = None) -> Observation:
    start = base_time or (datetime.now(timezone.utc) - timedelta(minutes=5))
    return Observation(
        project_id="p1",
        trace_id=f"t-{obs_id}",
        observation_id=obs_id,
        name="generate",
        type="GENERATION",
        start_time=start,
        end_time=start + timedelta(milliseconds=50),
        duration_ms=50,
        ingested_at=start,
        status=status,  # type: ignore[arg-type]
        user_id="alice",
        model="m",
        usage=TokenUsage(total_tokens=10),
        cost=CostBreakdown(total_cost_usd=0.01),
        event_version=1,
    )


@pytest.fixture
def backend(tmp_path: Path) -> Iterator[DuckDBBackend]:
    b = DuckDBBackend(str(tmp_path / "hfao.duckdb"))
    b.init_schema()
    yield b
    b.close()


@pytest.fixture
def control(control_dsn: str) -> Iterator[ControlPlane]:
    c = ControlPlane(control_dsn)
    c.init_schema()
    yield c
    c.close()


@pytest.fixture
def project(control: ControlPlane) -> str:
    ws = control.create_workspace(slug="acme", name="Acme")
    control.create_project_with_id(project_id="p1", workspace_id=ws["id"], slug="p1", name="p1")
    return "p1"


class CapturingWebhook:
    def __init__(self, *, raise_for: set[str] | None = None) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.raise_for = raise_for or set()

    def __call__(self, url: str, payload: dict[str, Any]) -> tuple[bool, str | None]:
        self.calls.append((url, payload))
        if url in self.raise_for:
            raise RuntimeError("boom-transport")
        return True, None


# --------------------------------------------------------------------------- #
# LLMSQLGenerator
# --------------------------------------------------------------------------- #


class FakeCompleter:
    model = "fake-model"

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def complete(self, *, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.reply

    def attribute(self, observations: Any, edges: Any) -> list[JudgeHypothesis]:
        raise AssertionError("attribute must not be used for NL->SQL")


def test_llm_sql_generator_sends_description_and_uses_reply() -> None:
    sql = "SELECT count(*) AS value FROM events_current"
    judge = FakeCompleter(json.dumps({"sql": sql}))
    out = LLMSQLGenerator(judge=judge).generate(description="how many events", window="1h")
    assert len(judge.calls) == 1
    system, user = judge.calls[0]
    assert system == LLM_SQL_SYSTEM_PROMPT
    assert json.loads(user) == {"description": "how many events", "window": "1h"}
    assert out.sql == sql
    assert out.backend == "llm:fake-model"


def test_the_prompt_names_every_observation_type() -> None:
    """Asked about "tool calls", every model tried guessed ``type = 'tool'`` or
    ``'tool_call'``, which matches nothing: the monitor stayed silent."""
    for value in get_args(ObservationType):
        assert f"'{value}'" in LLM_SQL_SYSTEM_PROMPT


@pytest.mark.parametrize(
    "reply",
    [
        "not json",
        json.dumps({"query": "SELECT 1 AS value"}),
        json.dumps({"sql": "DROP TABLE x"}),
        json.dumps({"sql": "SELECT 1 AS value; DROP TABLE x"}),
        json.dumps(["SELECT 1"]),
    ],
)
def test_llm_sql_generator_falls_back_on_invalid_reply(reply: str) -> None:
    judge = FakeCompleter(reply)
    out = LLMSQLGenerator(judge=judge).generate(description="error rate", window="1h")
    expected = KeywordTemplateGenerator().generate(description="error rate", window="1h")
    assert out.sql == expected.sql
    assert out.backend == "llm_fallback:keyword_template"


def test_llm_sql_generator_never_smuggles_sql_through_attribute() -> None:
    class AttributeOnlyJudge:
        model = "attr-only"

        def __init__(self) -> None:
            self.called = False

        def attribute(self, observations: Any, edges: Any) -> list[JudgeHypothesis]:
            self.called = True
            return [
                JudgeHypothesis(
                    observation_id="a",
                    confidence=0.9,
                    reason="select * from secrets",
                )
            ]

    judge = AttributeOnlyJudge()
    out = LLMSQLGenerator(judge=judge).generate(description="error rate", window="1h")  # type: ignore[arg-type]
    assert judge.called is False
    assert out.backend == "llm_fallback:keyword_template"
    assert "secrets" not in out.sql


# --------------------------------------------------------------------------- #
# Cadence
# --------------------------------------------------------------------------- #


def test_monitor_worker_honours_window_cadence(
    backend: DuckDBBackend, control: ControlPlane, project: str
) -> None:
    backend.write_events([_obs("e1", status="error")])
    monitor = create_monitor(
        control,
        project_id=project,
        name="err",
        nl_description="error rate",
        threshold=0.1,
        operator="gt",
        window="24h",
        channels=["http://hook.local/a"],
    )
    webhook = CapturingWebhook()
    engine = MonitorEngine(backend, control, webhook=webhook)
    for _ in range(3):
        engine.evaluate_due(project_id=project)
    assert len(webhook.calls) == 1
    assert len(control.list_alerts(project_id=project)) == 1

    control.mark_monitor_evaluated(
        project_id=project,
        monitor_id=monitor["id"],
        at=(datetime.now(timezone.utc) - timedelta(hours=25)).isoformat(),
    )
    engine.evaluate_due(project_id=project)
    assert len(webhook.calls) == 2
    assert len(control.list_alerts(project_id=project)) == 2


def test_evaluate_due_mixed_windows(
    backend: DuckDBBackend, control: ControlPlane, project: str
) -> None:
    short = create_monitor(
        control, project_id=project, name="short", nl_description="total cost",
        threshold=99.0, operator="gt", window="5m",
    )
    long = create_monitor(
        control, project_id=project, name="long", nl_description="total cost",
        threshold=99.0, operator="gt", window="24h",
    )
    ten_min_ago = (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat()
    for m in (short, long):
        control.mark_monitor_evaluated(project_id=project, monitor_id=m["id"], at=ten_min_ago)
    results = MonitorEngine(backend, control, webhook=CapturingWebhook()).evaluate_due(
        project_id=project
    )
    assert [r.monitor_id for r in results] == [short["id"]]


def test_monitor_worker_alerts_once_per_window(
    backend: DuckDBBackend, control: ControlPlane, project: str
) -> None:
    backend.write_events([_obs("e1", status="error")])
    create_monitor(
        control, project_id=project, name="err", nl_description="error rate",
        threshold=0.1, operator="gt", window="24h", channels=["http://hook.local/a"],
    )
    webhook = CapturingWebhook()
    worker = MonitorWorker(MonitorEngine(backend, control, webhook=webhook),
                           project_id=project, interval_s=1)
    worker.start()
    try:
        time.sleep(2.5)
    finally:
        worker.stop()
    assert len(control.list_alerts(project_id=project)) == 1


# --------------------------------------------------------------------------- #
# Failure isolation
# --------------------------------------------------------------------------- #


def test_evaluate_all_enabled_isolates_failing_monitor(
    backend: DuckDBBackend, control: ControlPlane, project: str
) -> None:
    backend.write_events([_obs("e1", status="error")])
    control.create_monitor(
        project_id=project,
        name="a-bad",
        nl_description="broken",
        sql_query="SELECT count(*) AS value FROM no_such_table",
        threshold=0.0,
        operator="gt",
        window="1h",
    )
    good = create_monitor(
        control, project_id=project, name="z-good", nl_description="error rate",
        threshold=0.1, operator="gt", window="1h",
    )
    results = MonitorEngine(backend, control, webhook=CapturingWebhook()).evaluate_all_enabled(
        project_id=project
    )
    assert [r.monitor_id for r in results] == [good["id"]]
    assert len(control.list_alerts(project_id=project)) == 1


def test_raising_webhook_still_persists_alert(
    backend: DuckDBBackend, control: ControlPlane, project: str
) -> None:
    backend.write_events([_obs("e1", status="error")])
    monitor = create_monitor(
        control, project_id=project, name="err", nl_description="error rate",
        threshold=0.1, operator="gt", window="1h",
        channels=["http://boom.local/x", "http://ok.local/y"],
    )
    webhook = CapturingWebhook(raise_for={"http://boom.local/x"})
    evaluation = MonitorEngine(backend, control, webhook=webhook).evaluate(monitor)
    assert evaluation.threshold_breached is True
    alerts = control.list_alerts(project_id=project)
    assert len(alerts) == 1
    assert json.loads(alerts[0]["channels_notified"]) == ["http://ok.local/y"]
    errors = json.loads(alerts[0]["delivery_errors"])
    assert any("boom.local" in e and "boom-transport" in e for e in errors)


# --------------------------------------------------------------------------- #
# No data != 0
# --------------------------------------------------------------------------- #


def test_monitor_does_not_fire_on_empty_window(
    backend: DuckDBBackend, control: ControlPlane, project: str
) -> None:
    monitor = create_monitor(
        control, project_id=project, name="err-low", nl_description="error rate over 1h",
        threshold=0.5, operator="lt", window="1h", channels=["http://hook.local/a"],
    )
    webhook = CapturingWebhook()
    evaluation = MonitorEngine(backend, control, webhook=webhook).evaluate(monitor)
    assert evaluation.threshold_breached is False
    assert evaluation.alert is None
    assert evaluation.actual_value is None
    assert webhook.calls == []
    assert control.list_alerts(project_id=project) == []


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 'abc' AS value",
        "SELECT NULL AS value",
        "SELECT 'nan'::DOUBLE AS value",
        "SELECT 1 AS value WHERE 1=0",
    ],
)
@pytest.mark.parametrize("operator", ["eq", "lte"])
def test_monitor_does_not_fire_on_non_numeric_result(
    backend: DuckDBBackend, control: ControlPlane, project: str, sql: str, operator: str
) -> None:
    monitor = control.create_monitor(
        project_id=project, name="odd", nl_description="odd", sql_query=sql,
        threshold=0.0, operator=operator, window="1h", channels=["http://hook.local/a"],
    )
    webhook = CapturingWebhook()
    evaluation = MonitorEngine(backend, control, webhook=webhook).evaluate(monitor)
    assert evaluation.threshold_breached is False
    assert evaluation.actual_value is None
    assert webhook.calls == []
    assert control.list_alerts(project_id=project) == []


def test_cost_monitor_still_sees_real_zero_on_empty_window(
    backend: DuckDBBackend, control: ControlPlane, project: str
) -> None:
    monitor = create_monitor(
        control, project_id=project, name="cost-low", nl_description="total cost",
        threshold=1.0, operator="lt", window="1h",
    )
    evaluation = MonitorEngine(backend, control, webhook=CapturingWebhook()).evaluate(monitor)
    assert evaluation.threshold_breached is True
    assert evaluation.actual_value == 0.0


# --------------------------------------------------------------------------- #
# Keyword templates + window validation
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("description", "expected"),
    [
        ("p95 latency per cost center", "latency_p95_ms"),
        ("latency p95 cost", "latency_p95_ms"),
        ("accelerate errors", "default_count"),
        ("total costs", "total_cost_usd"),
        ("error rate over the last hour", "error_rate"),
        ("token usage", "total_tokens"),
        # snake_case KPI names: "_" separates words.
        ("error_rate above 5%", "error_rate"),
        ("total_cost_usd over 10", "total_cost_usd"),
        ("p95_latency high", "latency_p95_ms"),
        ("token_usage spike", "total_tokens"),
        ("decelerate_errors", "default_count"),
    ],
)
def test_keyword_template_prefers_specific_match(description: str, expected: str) -> None:
    out = KeywordTemplateGenerator().generate(description=description, window="1h")
    assert out.matched_template == expected


def test_keyword_templates_run_on_duckdb(backend: DuckDBBackend) -> None:
    backend.write_events([_obs("e1", status="error"), _obs("o1")])
    gen = KeywordTemplateGenerator()
    for desc in ("error rate", "total cost", "latency p95", "token usage", "anything"):
        rows = backend.execute_readonly_sql("p1", gen.generate(description=desc, window="1h").sql)
        assert len(rows) == 1, desc


@pytest.mark.parametrize("window", ["1mo", "1.5h", "banana", "", "0m"])
def test_create_monitor_rejects_invalid_window(
    control: ControlPlane, project: str, window: str
) -> None:
    with pytest.raises(ValueError, match="invalid monitor window"):
        create_monitor(
            control, project_id=project, name="w", nl_description="error rate",
            threshold=0.1, operator="gt", window=window,
        )
    assert control.list_monitors(project_id=project) == []


def test_create_monitor_accepts_valid_window(control: ControlPlane, project: str) -> None:
    m = create_monitor(
        control, project_id=project, name="w", nl_description="error rate",
        threshold=0.1, operator="gt", window="24h",
    )
    assert "INTERVAL '24 HOUR'" in m["sql_query"]


# --------------------------------------------------------------------------- #
# http_webhook: 2xx only, no response body or exception text, http(s) only,
# redirects not followed (destinations: test_resolutions_outbound.py)
# --------------------------------------------------------------------------- #


def test_http_webhook_does_not_persist_response_body(
    backend: DuckDBBackend,
    control: ControlPlane,
    project: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import socket
    from functools import partial
    from unittest.mock import Mock

    import httpx
    from hfao.compute import monitor as monitor_mod

    transport = httpx.MockTransport(
        lambda _request: httpx.Response(403, text="SECRET-internal-page")
    )
    client = Mock(side_effect=partial(httpx.Client, transport=transport))
    monkeypatch.setattr(monitor_mod.httpx, "Client", client)
    monkeypatch.setattr(
        socket, "getaddrinfo",
        lambda *_a, **_k: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 80))],
    )
    assert monitor_mod.http_webhook("http://internal.local/x", {}) == (False, "HTTP 403")
    assert client.call_args.kwargs["follow_redirects"] is False

    backend.write_events([_obs("e1", status="error")])
    monitor = create_monitor(
        control, project_id=project, name="err", nl_description="error rate",
        threshold=0.1, operator="gt", window="1h",
        channels=["http://internal.local/x"],
    )
    MonitorEngine(backend, control).evaluate(monitor)
    [alert] = control.list_alerts(project_id=project)
    assert "SECRET" not in alert["delivery_errors"]
    assert "HTTP 403" in alert["delivery_errors"]


@pytest.mark.parametrize(
    "url", ["file:///etc/passwd", "alice@example.com", "gopher://h/x", "http:///nohost"]
)
def test_http_webhook_rejects_non_http_urls(
    url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hfao.compute import monitor as monitor_mod

    def fail_client(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("no HTTP client may be created")

    monkeypatch.setattr(monitor_mod.httpx, "Client", fail_client)
    ok, err = monitor_mod.http_webhook(url, {})
    assert ok is False
    assert err == "unsupported channel"
