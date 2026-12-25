"""Regression tests for confirmed cockpit defects (SPEC §10).

Beyond the §14 / §10.6 minimum. Each test failed before its fix.
"""

from __future__ import annotations

import importlib
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from tests.acceptance.test_ac_10_cockpit import _seed


@pytest.fixture
def cockpit_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    duck_path = tmp_path / "hfao.duckdb"
    control = tmp_path / "control.db"
    monkeypatch.setenv("HFAO_DUCKDB_PATH", str(duck_path))
    monkeypatch.setenv("HFAO_BODIES_PATH", str(tmp_path / "bodies"))
    monkeypatch.setenv("HFAO_PROJECT", "ac10")
    monkeypatch.setenv("HFAO_BACKEND", "duckdb")
    monkeypatch.setenv("HFAO_CONTROL_PLANE_DSN", f"sqlite:///{control}")
    sys.modules.pop("apps.cockpit.cockpit", None)
    yield tmp_path
    sys.modules.pop("apps.cockpit.cockpit", None)


# ---- Gradio 6 Chatbot messages format --------------------------------------


def _assert_chatbot_accepts(messages: list[Any]) -> None:
    import gradio as gr

    # Raises gradio.exceptions.Error on the legacy tuple format.
    gr.Chatbot().postprocess(messages)


def test_trace_detail_chat_payload_is_gradio6_messages_format(
    cockpit_env: Path,
) -> None:
    from apps.cockpit.components import trace_chat

    _seed(cockpit_env, count=3, force_chat=True)
    cockpit = importlib.import_module("apps.cockpit.cockpit")
    rows = cockpit.cockpit_traces_table("ac10")
    assert rows
    for row in rows:
        _assert_chatbot_accepts(cockpit.cockpit_trace_detail("ac10", row[0])["chat_messages"])
    _assert_chatbot_accepts(cockpit.cockpit_trace_detail("ac10", "")["chat_messages"])
    _assert_chatbot_accepts(trace_chat.build_messages([]))


def test_ask_hfao_history_is_gradio6_messages_format(cockpit_env: Path) -> None:
    _seed(cockpit_env, count=2)
    cockpit = importlib.import_module("apps.cockpit.cockpit")
    history = cockpit.ask_hfao_history("ac10", "recent traces", None)
    history = cockpit.ask_hfao_history("ac10", "cost", history)
    assert [m["role"] for m in history] == ["user", "assistant", "user", "assistant"]
    _assert_chatbot_accepts(history)


# ---- trace content escaping -------------------------------------------------


def _assistant_text(msgs: list[Any]) -> str:
    return "\n".join(m["content"] for m in msgs if m["role"] == "assistant")


def test_trace_chat_escapes_tool_payloads() -> None:
    from apps.cockpit.components import trace_chat

    msgs = trace_chat.build_messages(
        [
            {
                "observation_id": "t",
                "type": "TOOL",
                "name": "tool",
                "start_time": "2026-04-26T12:00:00",
                "tool_calls": [
                    {
                        "name": "</code></summary></details><img src=x>",
                        "id": "<b>id</b>",
                        "arguments": "{}",
                        "result": "```\n</details>\n# X",
                    }
                ],
            }
        ]
    )
    text = _assistant_text(msgs)
    # The injected ``</details>`` sits inside a fence longer than the ```
    # run it contains, so outside the fences the markup stays balanced.
    outside_fences = re.sub(r"(`{3,})[^\n]*\n.*?\n\1", "", text, flags=re.S)
    assert outside_fences.count("<details>") == 1
    assert outside_fences.count("</details>") == 1
    assert "# X" not in outside_fences
    assert "<img" not in text
    assert "&lt;img" in text
    assert "<b>" not in text
    fence_open = text.index("````\n```\n</details>\n# X\n````")
    assert fence_open > 0


def test_trace_chat_escapes_generation_output_and_model() -> None:
    from apps.cockpit.components import trace_chat

    msgs = trace_chat.build_messages(
        [
            {
                "observation_id": "g",
                "type": "GENERATION",
                "name": "chat",
                "model": "gpt`4",
                "start_time": "2026-04-26T12:00:00",
                "input": "<iframe src=https://evil></iframe>",
                "output": "<img src=https://e/t.png> ![x](https://evil/leak?d=1)",
            }
        ]
    )
    text = _assistant_text(msgs)
    assert "<img" not in text
    assert "![x](" not in text
    # The model badge stays one code span even with a backtick inside.
    assert "``gpt`4``" in text
    user_text = "\n".join(m["content"] for m in msgs if m["role"] == "user")
    assert "<iframe" not in user_text


def test_trace_chat_non_dict_tool_calls_not_empty() -> None:
    from apps.cockpit.components import trace_chat

    msgs = trace_chat.build_messages(
        [
            {
                "observation_id": "t",
                "type": "TOOL",
                "name": "lookup",
                "start_time": "2026-04-26T12:00:00",
                "tool_calls": ["x"],
            }
        ]
    )
    assert msgs[0]["role"] == "assistant"
    assert "lookup" in msgs[0]["content"]


def test_trace_chat_rendered_html_has_balanced_details() -> None:
    from apps.cockpit.components import trace_chat

    msgs = trace_chat.build_messages(
        [
            {
                "observation_id": "r",
                "type": "RETRIEVAL",
                "name": "</summary></details><script>x</script>",
                "start_time": "2026-04-26T12:00:00",
                "output": "``` </details>",
            }
        ]
    )
    text = _assistant_text(msgs)
    assert "<script>" not in text
    outside_fences = re.sub(r"(`{3,})[^\n]*\n.*?\n\1", "", text, flags=re.S)
    assert outside_fences.count("<details>") == outside_fences.count("</details>") == 1


# ---- Traces tab where_sql: project isolation + no file / env reads ----------


def test_traces_where_sql_cannot_escape_project(cockpit_env: Path) -> None:
    from datetime import datetime, timezone

    from hfao.schema.events import Observation
    from hfao.storage.duckdb_backend import DuckDBBackend

    backend = DuckDBBackend(cockpit_env / "hfao.duckdb")
    backend.init_schema()
    now = datetime.now(timezone.utc)
    events = [
        Observation(
            observation_id=f"{proj}-o{i}",
            trace_id=f"{proj}-t{i}",
            project_id=proj,
            type="SPAN",
            name="s",
            start_time=now,
            ingested_at=now,
        )
        for proj in ("ac10", "secret-tenant")
        for i in range(3)
    ]
    backend.write_events(events)
    backend.close()

    cockpit = importlib.import_module("apps.cockpit.cockpit")
    leaked = "1=1) OR (project_id = 'secret-tenant'"
    try:
        rows = cockpit.cockpit_traces_table("ac10", leaked)
    except PermissionError:
        rows = []
    assert all(r[0].startswith("ac10-") for r in rows)
    # A balanced OR is accepted but still cannot see the other project.
    rows = cockpit.cockpit_traces_table("ac10", "1=1 OR project_id = 'secret-tenant'")
    assert sorted(r[0] for r in rows) == ["ac10-t0", "ac10-t1", "ac10-t2"]
    # Literals that merely contain keywords stay usable.
    assert cockpit.cockpit_traces_table("ac10", "name <> 'select -- from'") != []


def _validate_where(fragment: str, tmp_path: Path) -> None:
    """Run a fragment through the real storage-layer where_sql guard."""
    from hfao.storage.duckdb_backend import DuckDBBackend  # noqa: PLC0415

    b = DuckDBBackend(str(tmp_path / "where.duckdb"))
    b.init_schema()
    b.list_traces("p", where_sql=fragment)


@pytest.mark.parametrize(
    "fragment",
    [
        "(SELECT count(*) FROM read_text('/etc/hostname')) > 0",
        "getenv('HOME') LIKE '/%'",
        '"getenv"(\'HOME\') IS NOT NULL',
        "name = $$'$$ OR getenv('HOME') LIKE '/%' OR $$'$$",
        "name = 'a\\'' OR file('x') OR ''",
        "trace_id IN (SELECT trace_id FROM main.events)",
        "main.events.project_id IS NOT NULL",
        "1=1) OR (1=1",
        "1=1 -- trailing",
        "1=1 UNION ALL SELECT 1",
        "url('http://x', 'CSV', 'a String') IS NOT NULL",
    ],
)
def test_where_fragment_rejects_escapes(fragment: str, tmp_path: Path) -> None:
    with pytest.raises(PermissionError):
        _validate_where(fragment, tmp_path)


@pytest.mark.parametrize(
    "fragment",
    [
        "1=1",
        "status = 'error'",
        "status = 'error' AND model LIKE 'gpt-%'",
        "total_cost_usd > 0.5 AND metadata['k'] = 'v'",
        "name IN ('a', 'b''c', 'select from')",
    ],
)
def test_where_fragment_accepts_plain_predicates(fragment: str, tmp_path: Path) -> None:
    _validate_where(fragment, tmp_path)


def test_where_sql_file_read_blocked_end_to_end(cockpit_env: Path) -> None:
    secret = cockpit_env / "secret.txt"
    secret.write_text("TOPSECRET")
    _seed(cockpit_env, count=2)
    cockpit = importlib.import_module("apps.cockpit.cockpit")
    with pytest.raises(PermissionError):
        cockpit.cockpit_traces_table(
            "ac10",
            f"(SELECT count(*) FROM read_text('{secret}') "
            "WHERE content LIKE 'TOPSECRET%') > 0",
        )


# ---- write handlers turn bad input into ValueError (shown as "⚠ ...") -------


def test_set_prompt_label_rejects_unknown_version_prompt_project(
    cockpit_env: Path,
) -> None:
    cockpit = importlib.import_module("apps.cockpit.cockpit")
    cockpit.cockpit_create_prompt("ac10", "pr", "hello", "text")
    with pytest.raises(ValueError, match="no version 99"):
        cockpit.cockpit_set_prompt_label("ac10", "pr", "production", 99)
    with pytest.raises(ValueError, match="unknown prompt"):
        cockpit.cockpit_set_prompt_label("ac10", "nope", "production", 1)
    with pytest.raises(ValueError, match="unknown project"):
        cockpit.cockpit_set_prompt_label("other-project", "pr", "production", 1)
    with cockpit._open_control_plane() as cp:
        assert cp.get_prompt(project_id="ac10", name="pr", label="production") is None
        ws = cp.get_workspace_by_slug(cockpit.DEFAULT_WORKSPACE_SLUG)
        assert ws is not None
        actions = [a["action"] for a in cp.list_audit(ws["id"])]
    assert "set_prompt_label" not in actions


def test_create_monitor_rejects_nan_threshold_and_bad_window(cockpit_env: Path) -> None:
    cockpit = importlib.import_module("apps.cockpit.cockpit")
    with pytest.raises(ValueError, match="finite"):
        cockpit.cockpit_create_monitor("ac10", "m", "error rate", float("nan"))
    with pytest.raises(ValueError, match="invalid window"):
        cockpit.cockpit_create_monitor("ac10", "m", "error rate", 0.1, window="zz")
    assert cockpit.cockpit_monitors_list("ac10") == []
    assert "invalid window" in cockpit.cockpit_monitor_nl_preview("error rate", "zz")


def test_add_dataset_item_unknown_dataset_is_value_error(cockpit_env: Path) -> None:
    _seed(cockpit_env, count=1)
    cockpit = importlib.import_module("apps.cockpit.cockpit")
    tid = cockpit.cockpit_traces_table("ac10")[0][0]
    with pytest.raises(ValueError, match="unknown dataset"):
        cockpit.cockpit_add_dataset_item_from_trace("ac10", "ds_missing", tid)


def test_cost_rollup_huge_window_is_value_error(cockpit_env: Path) -> None:
    cockpit = importlib.import_module("apps.cockpit.cockpit")
    with pytest.raises(ValueError, match="invalid window"):
        cockpit.cockpit_cost_rollup("ac10", ["model"], "99999999999d")


# ---- Ask HFAO router ---------------------------------------------------------


def test_ask_hfao_help_text_complete(cockpit_env: Path) -> None:
    cockpit = importlib.import_module("apps.cockpit.cockpit")
    assert "'trace <id>'" in cockpit.cockpit_ask_hfao("ac10", "")


def _write_trace(path: Path, trace_id: str, statuses: list[str]) -> None:
    from datetime import datetime, timezone

    from hfao.schema.events import CostBreakdown, Observation
    from hfao.storage.duckdb_backend import DuckDBBackend

    now = datetime.now(timezone.utc)
    backend = DuckDBBackend(path / "hfao.duckdb")
    backend.init_schema()
    backend.write_events(
        [
            Observation(
                observation_id=f"{trace_id}-{i}",
                trace_id=trace_id,
                project_id="ac10",
                type="SPAN",
                name="s",
                status=status,  # type: ignore[arg-type]  # str from a test list
                start_time=now,
                ingested_at=now,
                cost=CostBreakdown(total_cost_usd=0.01),
            )
            for i, status in enumerate(statuses)
        ]
    )
    backend.close()


def test_ask_hfao_trace_reference_wins_over_keywords(cockpit_env: Path) -> None:
    _write_trace(cockpit_env, "abc123", ["ok"])
    cockpit = importlib.import_module("apps.cockpit.cockpit")
    for q in ("trace abc123 cost", "show trace abc123", "why did trace abc123 fail?"):
        assert cockpit.cockpit_ask_hfao("ac10", q).startswith("Trace `abc123`"), q


def test_ask_hfao_plain_words_after_trace_are_not_ids(cockpit_env: Path) -> None:
    """'which trace failed?' must reach the failures branch, not look up a
    trace called 'failed' (a plain word is only an id if it exists)."""
    _write_trace(cockpit_env, "failing1", ["error", "ok"])
    cockpit = importlib.import_module("apps.cockpit.cockpit")
    for q in (
        "which trace failed?",
        "why did the last trace fail",
        "most expensive trace today",
        "show the trace tree",
    ):
        answer = cockpit.cockpit_ask_hfao("ac10", q)
        assert not answer.startswith("No trace `"), (q, answer)
    assert "`failing1`" in cockpit.cockpit_ask_hfao("ac10", "which trace failed?")
    assert "`failing1`" in cockpit.cockpit_ask_hfao("ac10", "why did the last trace fail")


def test_ask_hfao_id_like_or_existing_trace_refs_still_resolve(cockpit_env: Path) -> None:
    _write_trace(cockpit_env, "checkout", ["ok"])
    cockpit = importlib.import_module("apps.cockpit.cockpit")
    # an existing all-letters id is still looked up
    assert cockpit.cockpit_ask_hfao("ac10", "show trace checkout").startswith(
        "Trace `checkout`"
    )
    # an id-shaped token that does not exist reports "not found"
    assert cockpit.cockpit_ask_hfao("ac10", "show trace zz-404").startswith(
        "No trace `zz-404`"
    )


def test_ask_hfao_failures_report_whole_trace_spans(cockpit_env: Path) -> None:
    _write_trace(cockpit_env, "failing1", ["error", "ok", "ok"])
    cockpit = importlib.import_module("apps.cockpit.cockpit")
    answer = cockpit.cockpit_ask_hfao("ac10", "failures")
    assert "`failing1` · 3 spans · error · $0.0300" in answer


# ---- Settings / live tail report what is actually used ------------------------


def test_settings_reports_resolved_duckdb_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HFAO_DUCKDB_PATH", raising=False)
    monkeypatch.setenv("HFAO_BACKEND", "duckdb")
    monkeypatch.setenv("HFAO_CONTROL_PLANE_DSN", f"sqlite:///{tmp_path / 'c.db'}")
    monkeypatch.chdir(tmp_path)
    sys.modules.pop("apps.cockpit.cockpit", None)
    try:
        cockpit = importlib.import_module("apps.cockpit.cockpit")
        payload = cockpit.cockpit_settings_payload()
        assert payload["duckdb_path"] == str(tmp_path / "hfao.duckdb")
    finally:
        sys.modules.pop("apps.cockpit.cockpit", None)


def test_settings_redacts_dsn_password(cockpit_env: Path) -> None:
    cockpit = importlib.import_module("apps.cockpit.cockpit")
    redacted = cockpit._redact_dsn("clickhouse://u:secret@h:8123/db")
    assert redacted == "clickhouse://u:***@h:8123/db"


def test_live_tail_truncates_before_escaping() -> None:
    import html as _html

    from apps.cockpit.components import live_tail

    row = live_tail._row(  # pyright: ignore[reportPrivateUsage]
        {"trace_id": "abcdefghijklmn&&&&", "session_id": "a" + "<" * 30}
    )
    assert f'<span class="hfao-session">{_html.escape("a" + "<" * 23)}</span>' in row
    tid_cell = row.split('class="hfao-tid">', 1)[1].split("</span>", 1)[0]
    assert re.search(r"&(?!amp;|lt;|gt;|quot;|#x27;)", tid_cell) is None


# ---- span tree: cycles, deep chains, orphans next to a real root ------------


def _span(oid: str, parent: str | None, name: str, t: int = 0) -> dict[str, Any]:
    return {
        "observation_id": oid,
        "parent_observation_id": parent,
        "name": name,
        "type": "SPAN",
        "status": "ok",
        "start_time": f"2026-04-26T12:{t // 60:02d}:{t % 60:02d}",
    }


def test_span_tree_self_parent_and_cycle_render() -> None:
    from apps.cockpit.components import span_tree

    assert "SELFPARENT" in span_tree.render([_span("a", "a", "SELFPARENT")])
    html_out = span_tree.render([_span("a", "b", "CYC_A"), _span("b", "a", "CYC_B", 1)])
    assert html_out.count("CYC_A") == 1
    assert html_out.count("CYC_B") == 1


def test_span_tree_deep_chain_no_recursion_error() -> None:
    from apps.cockpit.components import span_tree

    chain = [_span("n0", None, "N0")] + [
        _span(f"n{i}", f"n{i - 1}", f"N{i}", i) for i in range(1, 2000)
    ]
    out = span_tree.render(chain)
    assert "N1999<" in out
    assert out.count("<details") == out.count("</details>") == 1999


def test_span_tree_orphan_beside_real_root_rendered_once() -> None:
    from apps.cockpit.components import span_tree

    out = span_tree.render(
        [
            _span("r", None, "ROOT"),
            _span("c", "r", "CHILD", 1),
            _span("o", "missing", "ORPHAN", 2),
        ]
    )
    for name in ("ROOT", "CHILD", "ORPHAN"):
        assert out.count(f">{name}<") == 1, name
    # The child is nested under an expandable root node.
    assert out.index("<details") < out.index(">CHILD<")


# ---- §10.4 export naming, first-paint loads, live Gradio round-trips --------

_EXPORT_RE = re.compile(r"^/cockpit\.(read|write)\.[a-z_]+$")


def test_only_prefixed_endpoints_are_exported(cockpit_env: Path) -> None:
    from gradio.mcp import GradioMCPServer

    cockpit = importlib.import_module("apps.cockpit.cockpit")
    named = set(cockpit.demo.get_api_info()["named_endpoints"])
    assert named, "no endpoints exported"
    assert all(_EXPORT_RE.match(n) for n in named), sorted(named)
    assert "/_render" not in named
    for expected in (
        "/cockpit.read.trace_detail",
        "/cockpit.read.ask_hfao",
        "/cockpit.write.add_dataset_item_from_trace",
        "/cockpit.write.rerun_attribution",
        "/cockpit.read.subscriptions",
    ):
        assert expected in named
    tools = set(GradioMCPServer(cockpit.demo).tool_to_endpoint)
    assert tools, "no MCP tools"
    assert all(re.match(r"^cockpit_(read|write)_[a-z_]+$", t) for t in tools), sorted(tools)


def test_data_tabs_load_on_first_paint_without_build_time_io(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    control = tmp_path / "control.db"
    monkeypatch.setenv("HFAO_DUCKDB_PATH", str(tmp_path / "h.duckdb"))
    monkeypatch.setenv("HFAO_CONTROL_PLANE_DSN", f"sqlite:///{control}")
    monkeypatch.setenv("HFAO_BACKEND", "duckdb")
    monkeypatch.chdir(tmp_path)
    sys.modules.pop("apps.cockpit.cockpit", None)
    try:
        cockpit = importlib.import_module("apps.cockpit.cockpit")
        cockpit.build_blocks()
        # Importing / building the UI does no DB I/O (no control.db side effect).
        assert not control.exists()
        assert not (tmp_path / "h.duckdb").exists()
        config = cockpit.demo.get_config_file()
        load_outputs: list[set[int]] = [
            set(dep["outputs"])
            for dep in config["dependencies"]
            if any(t[1] == "load" for t in dep["targets"])
        ]
        labels = {
            c["id"]: (c.get("props") or {}).get("label") for c in config["components"]
        }
        loaded_labels = {labels.get(i) for outs in load_outputs for i in outs}
        assert "Traces (24h)" in loaded_labels  # Home cards
        assert "Recent activity" in loaded_labels
        # One load per data tab: Home, Traces, Datasets, Prompts, Evals,
        # Annotations, Monitors (+alerts), Costs, Insights, Settings (+subs),
        # plus the workspace selector.
        assert len(load_outputs) >= 12
    finally:
        sys.modules.pop("apps.cockpit.cockpit", None)


def test_costs_endpoint_carries_headers(cockpit_env: Path) -> None:
    _seed(cockpit_env, count=2)
    cockpit = importlib.import_module("apps.cockpit.cockpit")
    fn = next(
        bf.fn for bf in cockpit.demo.fns.values() if bf.api_name == "cockpit.read.costs"
    )
    table, chart = fn("ac10", "model", "7d")
    assert table["headers"] == ["model", "total_cost_usd", "total_tokens", "call_count"]
    assert "hfao-cost-chart" in chart


def test_traces_row_select_opens_trace_detail(cockpit_env: Path) -> None:
    import gradio as gr

    _seed(cockpit_env, count=2)
    cockpit = importlib.import_module("apps.cockpit.cockpit")
    tid = cockpit.cockpit_traces_table("ac10")[0][0]
    demo = cockpit.demo
    select_fns = [
        bf
        for bf in demo.fns.values()
        if any(t[1] == "select" for t in bf.targets)
        and getattr(bf.fn, "__name__", "") == "_open_selected"
    ]
    assert len(select_fns) == 1
    evt = gr.SelectData(None, {"index": [0, 0], "value": tid, "row_value": [tid]})
    out = select_fns[0].fn("ac10", evt)
    assert out[0] == tid
    assert "hfao-span-tree" in out[1] and "No observations" not in out[1]
    gr.Chatbot().postprocess(out[2])


@pytest.fixture
def live_client(cockpit_env: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    from gradio_client import Client

    _seed(cockpit_env, count=3, force_chat=True)
    cockpit = importlib.import_module("apps.cockpit.cockpit")
    cockpit.demo.launch(prevent_thread_lock=True, server_port=None, quiet=True)
    try:
        yield cockpit, Client(cockpit.demo.local_url, verbose=False)
    finally:
        cockpit.demo.close()


def test_trace_detail_and_ask_hfao_through_gradio(live_client: Any) -> None:
    cockpit, client = live_client
    tid = cockpit.cockpit_traces_table("ac10")[0][0]
    tree, chat, _summary, _scores, _edges = client.predict(
        "ac10", tid, api_name="/cockpit.read.trace_detail"
    )
    assert "hfao-span-tree" in tree
    assert chat
    empty = client.predict("ac10", "", api_name="/cockpit.read.trace_detail")
    assert empty[1]
    _msg, history = client.predict(
        "recent traces", [], "ac10", api_name="/cockpit.read.ask_hfao"
    )
    assert len(history) == 2


def test_ask_hfao_renders_ingested_text_literally(
    cockpit_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Model names and judge evidence come from spans; a backtick closed the
    code span and let a remote image through to the chat's markdown."""
    from datetime import datetime, timezone

    from hfao.schema.causal import CausalEdge
    from hfao.schema.events import Observation
    from hfao.storage.duckdb_backend import DuckDBBackend

    image = "![x](https://evil.example/p.png)"
    now = datetime.now(timezone.utc)
    backend = DuckDBBackend(str(cockpit_env / "hfao.duckdb"))
    backend.init_schema()
    backend.write_events(
        [
            Observation(
                project_id="ac10",
                trace_id="t1",
                observation_id=o,
                name="n",
                type="GENERATION",
                status="error",
                model=f"m`{image}`",
                start_time=now,
                ingested_at=now,
            )
            for o in ("a", "b")
        ]
    )
    backend.write_causal_edges(
        [
            CausalEdge(
                project_id="ac10",
                trace_id="t1",
                source_observation_id="a",
                target_observation_id="b",
                edge_type="DECISIVE_ERROR",
                confidence=0.6,
                method="LLM_JUDGE",
                evidence=f"boom\n{image}",
                replay_supported=False,
                computed_at=now,
            )
        ]
    )
    backend.refresh_cost_rollup()
    backend.close()
    cockpit = importlib.import_module("apps.cockpit.cockpit")
    cost = cockpit.cockpit_ask_hfao("ac10", "cost by model")
    assert f"`` m`{image}` ``" in cost  # one code span with a longer delimiter
    trace = cockpit.cockpit_ask_hfao("ac10", "explain trace t1")
    assert "boom" in trace
    assert image not in trace
