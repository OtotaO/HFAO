"""AC §10 — Cockpit (round 1) acceptance tests.

SPEC §10.6, narrowed to the four Week 5 tabs: Home + Traces +
Trace detail + Live tail. The five Week 6 tests (Datasets, Prompts,
Evals, Monitors, Ask HFAO) land alongside those tabs in the Week 6
commit.

The tests drive the cockpit through its handler functions and the
component renderers. Round trips through Gradio itself (gradio_client
against a launched app, Chatbot postprocess, §10.4 export naming,
first-paint loads) live in ``test_regressions_cockpit.py``. The §10.6
``test_cockpit_boots_under_5s`` test asserts the build-blocks step
(the slow path on cold start) finishes inside the budget on the
runner.
"""

from __future__ import annotations

import importlib
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest


@pytest.fixture
def cockpit_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Point the cockpit at a fresh DuckDB + control plane under ``tmp_path``."""
    duck_path = tmp_path / "hfao.duckdb"
    bodies = tmp_path / "bodies"
    control = tmp_path / "control.db"
    monkeypatch.setenv("HFAO_DUCKDB_PATH", str(duck_path))
    monkeypatch.setenv("HFAO_BODIES_PATH", str(bodies))
    monkeypatch.setenv("HFAO_PROJECT", "ac10")
    monkeypatch.setenv("HFAO_BACKEND", "duckdb")
    monkeypatch.setenv("HFAO_CONTROL_PLANE_DSN", f"sqlite:///{control}")
    # The cockpit module reads HFAOConfig.from_env() at import time, so
    # force a fresh import for each test invocation.
    sys.modules.pop("apps.cockpit.cockpit", None)
    yield tmp_path
    sys.modules.pop("apps.cockpit.cockpit", None)


def _seed(
    tmp_path: Path, count: int = 5, *, force_chat: bool = False, fail_first: bool = False
) -> None:
    """Seed the configured backend with `count` synthetic traces.

    When ``force_chat`` is True the first span is forced to a ``chat``
    operation (canonical GENERATION) so the trace-detail badge test
    is deterministic even with seed-dependent op sequences.
    """
    import random

    from hfao.cli import _ingest_one, _open_backend, _synthetic_span
    from hfao.config import HFAOConfig
    from hfao.ingest.body_offload import BodyOffloader, LocalBodyStore
    from hfao.ingest.redact import RedactionConfig, Redactor

    cfg = HFAOConfig.from_env()
    rng = random.Random(1337)
    redactor = Redactor(RedactionConfig())
    offloader = BodyOffloader(
        LocalBodyStore(tmp_path / "bodies"),
        threshold_bytes=cfg.body_offload_threshold_bytes,
    )
    with _open_backend(cfg) as backend:
        for i in range(count):
            operation = "chat" if force_chat and i == 0 else None
            span = _synthetic_span(
                project_id=cfg.project,
                rng=rng,
                operation=operation,
                status_fail=True if fail_first and i == 0 else None,
            )
            _ingest_one(
                span,
                backend=backend,
                redactor=redactor,
                offloader=offloader,
                project_id=cfg.project,
                cost_usd=round(rng.uniform(0.001, 0.05), 6),
            )


def _refresh_cost_rollup() -> float:
    """Run the §8.3 rollup the worker would run; return the raw cost total."""
    from hfao.cli import _open_backend
    from hfao.config import HFAOConfig

    with _open_backend(HFAOConfig.from_env()) as backend:
        backend.refresh_cost_rollup()
        [row] = backend.execute_readonly_sql(
            "ac10", "SELECT sum(total_cost_usd) AS c, count() AS n FROM events_current"
        )
    assert row["n"] > 0
    return float(row["c"])


def _write_tool_trace() -> str:
    """Write one TOOL observation with a tool call; return its trace id."""
    from datetime import datetime, timezone

    from hfao.cli import _open_backend
    from hfao.config import HFAOConfig
    from hfao.schema.events import Observation, ToolCall

    now = datetime.now(timezone.utc)
    trace_id = "ab" * 16
    obs = Observation(
        project_id="ac10",
        trace_id=trace_id,
        observation_id="cd" * 8,
        name="execute_tool",
        type="TOOL",
        start_time=now,
        end_time=now,
        ingested_at=now,
        tool_calls=[
            ToolCall(
                id="call_1",
                name="web_search",
                arguments='{"q": "weather in Paris"}',
                result="sunny, 21C",
            )
        ],
        tool_call_names=["web_search"],
        event_version=1,
    )
    with _open_backend(HFAOConfig.from_env()) as backend:
        backend.write_events([obs])
    return trace_id


def test_cockpit_boots_under_5s(cockpit_env: Path) -> None:
    """`build_blocks()` is the warm-boot budget for the cockpit (§10.6).

    The 5s budget excludes the one-time Gradio import cost — that's
    paid once per process at module load and is the OS / file-system
    bound. We pre-import Gradio (a no-op when it's already cached) so
    the measured value is the cockpit's own build time, which is what
    the user perceives on every restart of `hfao up`.
    """
    import gradio  # noqa: F401 — warm Gradio's import cache

    cockpit = importlib.import_module("apps.cockpit.cockpit")
    started = time.perf_counter()
    blocks = cockpit.build_blocks()
    elapsed = time.perf_counter() - started
    assert blocks is not None
    assert elapsed < 5.0, f"cockpit warm boot exceeded 5s budget: {elapsed:.2f}s"


def test_traces_page_renders_seed_data(cockpit_env: Path) -> None:
    """Seeding N traces must surface N rows in `cockpit_traces_table`."""
    _seed(cockpit_env, count=4)
    cockpit = importlib.import_module("apps.cockpit.cockpit")
    rows = cockpit.cockpit_traces_table("ac10")
    assert len(rows) == 4
    headers_idx = {name: i for i, name in enumerate(cockpit._TRACES_HEADERS)}
    for row in rows:
        assert isinstance(row[headers_idx["trace_id"]], str)
        assert row[headers_idx["spans"]] >= 1
        assert row[headers_idx["status"]] in ("ok", "error")


def test_trace_detail_renders_tool_accordion(cockpit_env: Path) -> None:
    """Trace detail must render span tree HTML + chat messages for a real trace."""
    _seed(cockpit_env, count=4, force_chat=True)
    cockpit = importlib.import_module("apps.cockpit.cockpit")
    rows = cockpit.cockpit_traces_table("ac10")
    assert rows
    # Find a trace whose root observation is a GENERATION (the synthetic
    # ingest emits multiple op kinds; we only need one that maps to the
    # ✨ generation accordion to validate the chat renderer).
    chat_with_badge: list[dict[str, str]] = []
    for row in rows:
        detail = cockpit.cockpit_trace_detail("ac10", row[0])
        assert "hfao-span-tree" in detail["tree_html"]
        if any(
            m["role"] == "assistant" and "✨" in m["content"]
            for m in detail["chat_messages"]
        ):
            chat_with_badge = detail["chat_messages"]
            break
    assert chat_with_badge, "no GENERATION trace found; chat badge missing"

    # §10.3: a TOOL observation renders as a tool accordion with its name,
    # arguments and result.
    tool_trace = _write_tool_trace()
    detail = cockpit.cockpit_trace_detail("ac10", tool_trace)
    tool_msgs = [m["content"] for m in detail["chat_messages"] if "🔧" in m["content"]]
    assert tool_msgs, detail["chat_messages"]
    rendered = "\n".join(tool_msgs)
    assert "web_search" in rendered
    assert "<details" in rendered
    assert "weather in Paris" in rendered
    assert "sunny, 21C" in rendered

    # Empty trace returns the empty-state payload, not a crash.
    empty = cockpit.cockpit_trace_detail("ac10", "deadbeef" * 4)
    assert empty["chat_messages"]


def test_live_tail_updates_on_new_trace(cockpit_env: Path) -> None:
    """Live tail render must reflect newly-seeded traces between polls."""
    cockpit = importlib.import_module("apps.cockpit.cockpit")
    initial = cockpit.cockpit_live_tail("ac10")
    assert "hfao-live-tail" in initial
    assert "no traces in the last poll window" in initial

    _seed(cockpit_env, count=3)
    after = cockpit.cockpit_live_tail("ac10")
    assert "no traces in the last poll window" not in after
    # Each row carries a status pill — count the markup, not the CSS rule.
    assert after.count('class="hfao-pill"') == 3


def test_span_tree_handles_orphans_and_empty() -> None:
    """`span_tree.render` must not crash on edge inputs."""
    from apps.cockpit.components import span_tree

    empty = span_tree.render([])
    assert "hfao-span-tree" in empty
    orphan = span_tree.render(
        [
            {
                "observation_id": "obs-1",
                "parent_observation_id": "missing",
                "name": "orphan",
                "type": "TOOL",
                "status": "ok",
                "start_time": "2026-04-26T12:00:00",
            }
        ]
    )
    assert "orphan" in orphan
    assert "TOOL" in orphan


def test_trace_chat_handles_handoff_and_guardrail() -> None:
    """`trace_chat.build_messages` covers HANDOFF + GUARDRAIL → markdown."""
    from apps.cockpit.components import trace_chat

    msgs = trace_chat.build_messages(
        [
            {
                "observation_id": "1",
                "parent_observation_id": None,
                "type": "AGENT",
                "name": "Triage",
                "start_time": "2026-04-26T12:00:00",
            },
            {
                "observation_id": "2",
                "parent_observation_id": "1",
                "type": "HANDOFF",
                "name": "to_billing",
                "handoff_target_agent_id": "billing-agent",
                "start_time": "2026-04-26T12:00:01",
            },
            {
                "observation_id": "3",
                "parent_observation_id": "1",
                "type": "GUARDRAIL",
                "name": "content_filter",
                "metadata": {"guardrail.triggered": True},
                "start_time": "2026-04-26T12:00:02",
            },
        ]
    )
    rendered = "\n".join(m["content"] for m in msgs if m["role"] == "assistant")
    assert "◆ **agent**" in rendered
    assert "→ **handoff** → `billing-agent`" in rendered
    assert "⛨ **guardrail**: `content_filter` (triggered=True)" in rendered


# ---- Week 6 (round 2) tabs -----------------------------------------------


def test_dataset_add_from_trace_detail(cockpit_env: Path) -> None:
    """Create a dataset and add an item sourced from a real trace (§10.6)."""
    _seed(cockpit_env, count=3)
    cockpit = importlib.import_module("apps.cockpit.cockpit")
    ds = cockpit.cockpit_create_dataset("ac10", "goldens", "from cockpit AC")
    assert ds["id"].startswith("ds_")
    rows = cockpit.cockpit_traces_table("ac10")
    assert rows
    trace_id = rows[0][0]
    item = cockpit.cockpit_add_dataset_item_from_trace("ac10", ds["id"], trace_id)
    assert item["source_trace_id"] == trace_id
    listed = cockpit.cockpit_datasets_list("ac10")
    assert any(r[0] == ds["id"] for r in listed)


def test_prompt_label_move_creates_audit_log(cockpit_env: Path) -> None:
    """Moving a label must persist and emit an audit_log row (§13.5)."""
    cockpit = importlib.import_module("apps.cockpit.cockpit")
    v1 = cockpit.cockpit_create_prompt(
        "ac10", "greeter", "Hi {{name}}", "text", label="staging"
    )
    v2 = cockpit.cockpit_create_prompt(
        "ac10", "greeter", "Hello {{name}}", "text", label="production",
        commit_message="promote v2",
    )
    assert v1["version"] == 1 and v2["version"] == 2
    # Move production back to v1 and confirm it sticks + audit log records it.
    cockpit.cockpit_set_prompt_label("ac10", "greeter", "production", 1)
    with cockpit._open_control_plane() as cp:
        prod = cp.get_prompt(project_id="ac10", name="greeter", label="production")
        assert prod is not None and prod["version"] == 1
        ws = cp.get_workspace_by_slug(cockpit.DEFAULT_WORKSPACE_SLUG)
        assert ws is not None
        audit = cp.list_audit(ws["id"])
    label_moves = [a for a in audit if a["action"] == "set_prompt_label"]
    # Three set_prompt_label entries: v1→staging and v2→production at create
    # time, plus the explicit move of production back to v1.
    assert len(label_moves) == 3
    creates = [a for a in audit if a["action"] == "create_prompt_version"]
    assert len(creates) == 2


def test_eval_launch_returns_run_id(cockpit_env: Path) -> None:
    """§10.2 tab 7: launch an eval from the cockpit; the run id comes back,
    the run shows in the runs list, and a failing gate is highlighted."""
    _seed(cockpit_env, count=3, force_chat=True)
    cockpit = importlib.import_module("apps.cockpit.cockpit")
    ds = cockpit.cockpit_create_dataset("ac10", "launch-ds")
    for row in cockpit.cockpit_traces_table("ac10"):
        cockpit.cockpit_add_dataset_item_from_trace("ac10", ds["id"], row[0])

    run = cockpit.cockpit_launch_eval("ac10", ds["id"], "exact_match", gate="exact_match>=0")
    assert run["id"].startswith("er_")
    assert run["sample_count"] == 3
    assert run["gate_passed"] is True
    listed = {r[0]: r for r in cockpit.cockpit_evals_list("ac10")}
    assert run["id"] in listed
    assert listed[run["id"]][1] > 0  # score count

    # By dataset *name*, with a gate that cannot pass: failure is reported
    # and highlighted.
    failing = cockpit.cockpit_launch_eval(
        "ac10", "launch-ds", ["exact_match"], gate="exact_match>=1.01"
    )
    assert failing["id"] != run["id"]
    assert failing["gate_passed"] is False
    assert "GATE FAILED" in cockpit.format_eval_launch(failing)
    assert "GATE FAILED" not in cockpit.format_eval_launch(run)

    # Bad input is a clean error, not a crash.
    with pytest.raises((ValueError, KeyError)):
        cockpit.cockpit_launch_eval("ac10", "no-such-dataset", "exact_match")
    with pytest.raises(ValueError):
        cockpit.cockpit_launch_eval("ac10", ds["id"], " , ")

    # The Evals tab exposes the launch handler as a §10.4 write endpoint.
    assert "/cockpit.write.launch_eval" in cockpit.demo.get_api_info()["named_endpoints"]

    # Every launch is audited.
    from hfao.storage.control_plane import ControlPlane

    cp = ControlPlane(f"sqlite:///{cockpit_env / 'control.db'}")
    cp.init_schema()
    ws_id = cp.get_project("ac10")["workspace_id"]
    launches = [a for a in cp.list_audit(ws_id) if a["action"] == "launch_eval"]
    assert {a["target"] for a in launches} == {
        f"ac10/{run['id']}",
        f"ac10/{failing['id']}",
    }
    cp.close()


def test_monitor_create_nl_preview(cockpit_env: Path) -> None:  # noqa: ARG001
    """The NL preview routes to the real keyword-template generator."""
    cockpit = importlib.import_module("apps.cockpit.cockpit")
    sql = cockpit.cockpit_monitor_nl_preview("error rate over last hour", "1h")
    # Real generator output: header annotates the backend + matched template,
    # then the SQL itself uses canonical schema names.
    assert "keyword_template" in sql
    assert "matched=error_rate" in sql
    assert "events_current" in sql
    assert "1 HOUR" in sql
    # Defer notice now points at the live engine.
    assert "hfao.compute.monitor" in cockpit.MONITORS_DEFER_NOTICE


def test_ask_hfao_returns_grounded_answer(cockpit_env: Path) -> None:
    """Ask HFAO routes 'failures' to error traces; 'cost' to a cost rollup."""
    _seed(cockpit_env, count=8, fail_first=True)
    _refresh_cost_rollup()
    cockpit = importlib.import_module("apps.cockpit.cockpit")
    headers_idx = {name: i for i, name in enumerate(cockpit._TRACES_HEADERS)}
    error_ids = [
        r[0]
        for r in cockpit.cockpit_traces_table("ac10")
        if r[headers_idx["status"]] == "error"
    ]
    assert error_ids, "seed must contain a failing trace"
    answer = cockpit.cockpit_ask_hfao("ac10", "show me failures")
    assert "failing traces" in answer.lower()
    for tid in error_ids:
        assert tid in answer
    cost_answer = cockpit.cockpit_ask_hfao("ac10", "what's our cost")
    assert cost_answer.startswith("Cost by model")
    assert "$" in cost_answer
    # Empty question gets the full help text back.
    empty = cockpit.cockpit_ask_hfao("ac10", "")
    assert empty == (
        "Ask something like 'recent traces', 'failures', 'cost', or 'trace <id>'."
    )


def test_annotation_queue_create_and_list(cockpit_env: Path) -> None:
    cockpit = importlib.import_module("apps.cockpit.cockpit")
    q = cockpit.cockpit_create_annotation_queue(
        "ac10", "errors", "status = 'error'", "quality,helpfulness"
    )
    assert q["id"].startswith("aq_")
    listed = cockpit.cockpit_annotation_queues_list("ac10")
    assert [r[0] for r in listed] == [q["id"]]


def test_costs_rollup_pivot_renders(cockpit_env: Path) -> None:
    _seed(cockpit_env, count=4)
    total = _refresh_cost_rollup()
    cockpit = importlib.import_module("apps.cockpit.cockpit")
    rows = cockpit.cockpit_cost_rollup("ac10", ["model"], "7d")
    # Each row is [group_value, total_cost_usd, total_tokens, call_count].
    assert rows, "cost pivot is empty after the rollup ran"
    assert all(len(r) == 4 for r in rows)
    assert sum(r[1] for r in rows) == pytest.approx(total)
    assert sum(r[3] for r in rows) == 4
    assert len({r[0] for r in rows}) == len(rows)  # one row per model


def test_settings_payload_redacts_keys(cockpit_env: Path) -> None:
    from hfao.storage.control_plane import ControlPlane

    cp = ControlPlane(f"sqlite:///{cockpit_env / 'control.db'}")
    cp.init_schema()
    ws = cp.create_workspace(slug="keys-ws", name="Keys")
    raw, _ = cp.issue_api_key(workspace_id=ws["id"], role="admin", name="ci")
    cp.close()
    cockpit = importlib.import_module("apps.cockpit.cockpit")
    payload = cockpit.cockpit_settings_payload()
    assert len(payload["api_keys"]) == 1
    assert raw not in repr(payload)
    # Snapshot includes config fields but never a raw key (only metadata).
    for key_meta in payload["api_keys"]:
        assert "key_hash" not in key_meta
        assert key_meta["prefix"].startswith("hfao_pat_")
    assert payload["judge_model"] == "claude-haiku-4-5"
