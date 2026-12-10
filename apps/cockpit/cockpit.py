"""HFAO Cockpit — Gradio 6 single-file UI.

SPEC §10. All 12 §10.2 tabs ship in Week 6:

    Home · Traces · Trace detail · Live tail · Datasets · Prompts · Evals ·
    Annotations · Monitors · Costs · Settings · Ask HFAO

Imports from ``hfao.*`` only — no SQL leaks outside ``packages/hfao/storage``
(Appendix C rule 4).

Launch:

    python -m hfao.cli up
    # → apps.cockpit.cockpit:demo.launch(mcp_server=True, server_port=7860)

Every read-side handler is registered with ``api_name="cockpit.read.*"`` so it
auto-exports as a Gradio MCP tool when ``mcp_server=True`` (§10.4). Write-side
handlers use ``cockpit.write.*``.

Deferrals (§16 Q-17) are surfaced honestly in the UI:

- **Evals** tab renders past eval runs read-only from the ``scores`` table
  (grouped by ``eval_run_id``); runs are launched via the MCP ``run_eval``
  tool or ``hfao eval run``.
- **Monitors** tab lists monitors and creates them through the §8.4
  ``hfao.compute.monitor`` engine; the NL→SQL preview uses the deterministic
  keyword-template generator (the LLM generator is opt-in).

Neither tab silently fakes engine output.
"""

from __future__ import annotations

import contextlib
import json
import math
import re
from collections.abc import Iterable, Iterator
from typing import Any, cast

import gradio as gr
import msgspec
from hfao.config import HFAOConfig
from hfao.schema.events import Observation
from hfao.storage import StorageBackend
from hfao.storage.clickhouse_backend import ClickHouseBackend
from hfao.storage.control_plane import ControlPlane
from hfao.storage.duckdb_backend import DuckDBBackend

from apps.cockpit.components import live_tail, span_tree, trace_chat

CONFIG = HFAOConfig.from_env()
DEFAULT_PROJECT = CONFIG.project
COCKPIT_ACTOR = "cockpit"
DEFAULT_WORKSPACE_SLUG = "default"


# ---- backend lifecycle ---------------------------------------------------


@contextlib.contextmanager
def _open_backend() -> Iterator[StorageBackend]:
    """Open the configured backend for a single handler invocation.

    Per Appendix A: ``HFAO_BACKEND=duckdb`` (default) → DuckDB at
    ``HFAO_DUCKDB_PATH``; ``HFAO_BACKEND=clickhouse`` → ClickHouse via
    ``HFAO_CLICKHOUSE_DSN``.
    """
    if CONFIG.backend == "clickhouse":
        if not CONFIG.clickhouse_dsn:
            raise RuntimeError("HFAO_BACKEND=clickhouse requires HFAO_CLICKHOUSE_DSN")
        backend = ClickHouseBackend(CONFIG.clickhouse_dsn)
        backend.init_schema()
        try:
            yield backend
        finally:
            backend.close()
        return
    duck = DuckDBBackend(_resolved_duckdb_path())
    duck.init_schema()
    try:
        yield duck
    finally:
        duck.close()


def _resolved_duckdb_path() -> str:
    """The DuckDB file the cockpit actually opens.

    The Appendix A default ``/data/hfao.duckdb`` needs root, so (like
    ``hfao.cli``) an unset ``HFAO_DUCKDB_PATH`` falls back to
    ``./hfao.duckdb`` in the working directory. The env default itself is
    unchanged; Settings reports this resolved path.
    """
    from pathlib import Path

    path = CONFIG.duckdb_path
    if path == "/data/hfao.duckdb":
        return str(Path.cwd() / "hfao.duckdb")
    return path


def _redact_dsn(dsn: str | None) -> str:
    """Drop the password from a DSN before showing it in the UI."""
    if not dsn:
        return ""
    from urllib.parse import urlsplit, urlunsplit

    parts = urlsplit(dsn)
    if parts.password is None:
        return dsn
    host = parts.hostname or ""
    if parts.port is not None:
        host = f"{host}:{parts.port}"
    netloc = f"{parts.username or ''}:***@{host}"
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


# ---- read handlers (api_name="cockpit.read.*") ---------------------------


def cockpit_recent_traces(project: str, limit: int = 20) -> list[dict[str, Any]]:
    """Most-recent N traces for the project, list_traces shape."""
    project = project or DEFAULT_PROJECT
    with _open_backend() as backend:
        return backend.list_traces(project, limit=limit)


def cockpit_quick_stats(project: str) -> dict[str, Any]:
    """Home tab quick-stats card payload."""
    project = project or DEFAULT_PROJECT
    with _open_backend() as backend:
        recent = backend.list_traces(project, limit=200)
    span_count = sum(int(r.get("span_count") or 0) for r in recent)
    error_count = sum(1 for r in recent if r.get("has_error"))
    cost = sum(float(r.get("total_cost_usd") or 0.0) for r in recent)
    return {
        "trace_count": len(recent),
        "span_count": span_count,
        "error_rate": (error_count / len(recent)) if recent else 0.0,
        "total_cost_usd": cost,
    }


def cockpit_traces_table(
    project: str,
    where_sql: str = "1=1",
    limit: int = 200,
) -> list[list[Any]]:
    """Traces tab dataframe rows (capped at 5K per §10.2)."""
    project = project or DEFAULT_PROJECT
    capped = min(limit, 5000)
    with _open_backend() as backend:
        rows = backend.list_traces(project, where_sql=where_sql or "1=1", limit=capped)
    return [
        [
            str(r.get("trace_id", "")),
            int(r.get("span_count") or 0),
            "error" if r.get("has_error") else "ok",
            int(r.get("total_tokens") or 0),
            f"${float(r.get('total_cost_usd') or 0.0):.4f}",
            str(r.get("session_id") or ""),
            str(r.get("first_start") or ""),
            str(r.get("last_end") or ""),
        ]
        for r in rows
    ]


def cockpit_trace_detail(project: str, trace_id: str) -> dict[str, Any]:
    """Trace detail payload: span tree + chat messages + scores + edges."""
    project = project or DEFAULT_PROJECT
    if not trace_id:
        return _empty_trace_payload()
    with _open_backend() as backend:
        observations = backend.get_trace(project, trace_id)
        scores = backend.get_scores(project, trace_id)
        edges = backend.get_causal_edges(project, trace_id)
    obs_dicts = [_obs_to_dict(o) for o in observations]
    return {
        "tree_html": span_tree.render(obs_dicts),
        "chat_messages": trace_chat.build_messages(obs_dicts),
        "scores_table": [
            [s.name, s.value, s.string_value or "", s.source, s.judge_model or ""]
            for s in scores
        ],
        "edges_table": [
            [
                e.source_observation_id,
                e.target_observation_id,
                e.edge_type,
                f"{e.confidence:.2f}",
                e.method,
                "yes" if e.replay_supported else "no",
            ]
            for e in edges
        ],
        "summary": _trace_summary(obs_dicts),
    }


def cockpit_live_tail(project: str) -> str:
    """Live tail tab HTML — last 20 traces, status pills."""
    project = project or DEFAULT_PROJECT
    with _open_backend() as backend:
        rows = backend.list_traces(project, limit=20)
    return live_tail.render(rows)


# ---- control-plane lifecycle ---------------------------------------------


@contextlib.contextmanager
def _open_control_plane() -> Iterator[ControlPlane]:
    """Open the control plane for a single handler invocation."""
    cp = ControlPlane(CONFIG.control_plane_dsn)
    cp.init_schema()
    try:
        yield cp
    finally:
        cp.close()


def _ensure_project(cp: ControlPlane, project: str) -> str:
    """Resolve ``project`` to a control-plane ``projects.id``.

    The Home/Traces tabs accept any string as a project label and pass it
    straight to the backend (events store the project_id as a free string).
    The Week-6 control-plane tabs (Datasets/Prompts/Annotations) need a real
    ``projects`` row because the FK is enforced by the SQLite DDL. To keep the
    single-binary UX seamless this helper:

      1. Returns the ``projects.id`` if a row already exists with that id.
      2. Otherwise creates a ``default`` workspace if missing and a project
         whose ``id`` equals the given string (so subsequent backend rows
         keyed on that same string stay joined). Returns the id.

    Idempotent on repeat calls.
    """
    try:
        cp.get_project(project)
        return project
    except KeyError:
        pass
    ws_row = cp.get_workspace_by_slug(DEFAULT_WORKSPACE_SLUG)
    if ws_row is None:
        ws_row = cp.create_workspace(slug=DEFAULT_WORKSPACE_SLUG, name="Default")
    # Insert with the caller's id literally so events written under that same
    # project string remain referentially intact across cockpit lifetimes.
    cp.create_project_with_id(
        project_id=project, workspace_id=ws_row["id"], slug=project, name=project
    )
    return project


# ---- Week 6 tab handlers --------------------------------------------------
# Datasets (§10.2 tab 5)


def cockpit_datasets_list(project: str) -> list[list[Any]]:
    """Rows for the Datasets tab table."""
    project = project or DEFAULT_PROJECT
    with _open_control_plane() as cp:
        try:
            cp.get_project(project)
        except KeyError:
            return []
        rows = cp.list_datasets(project_id=project)
    return [[r["id"], r["name"], r.get("description") or "", r["created_at"]] for r in rows]


def cockpit_create_dataset(
    project: str, name: str, description: str = ""
) -> dict[str, Any]:
    """Create a dataset under ``project``. Idempotent project bootstrap."""
    project = project or DEFAULT_PROJECT
    name = (name or "").strip()
    if not name:
        raise ValueError("dataset name is required")
    with _open_control_plane() as cp:
        pid = _ensure_project(cp, project)
        ds = cp.create_dataset(
            project_id=pid, name=name, description=description or None
        )
        cp.record_audit(
            workspace_id=cp.get_project(pid)["workspace_id"],
            actor=COCKPIT_ACTOR,
            action="create_dataset",
            target=f"{pid}/{ds['id']}",
            details=json.dumps({"name": name}),
        )
    return ds


def cockpit_add_dataset_item_from_trace(
    project: str,
    dataset_id: str,
    trace_id: str,
    observation_id: str | None = None,
) -> dict[str, Any]:
    """"Add to dataset" wired from Trace detail (§10.2 tab 5)."""
    project = project or DEFAULT_PROJECT
    trace_id = (trace_id or "").strip()
    if not trace_id:
        raise ValueError("trace_id is required")
    with _open_backend() as backend:
        observations = backend.get_trace(project, trace_id)
    if not observations:
        raise ValueError(f"trace not found: {trace_id}")
    chosen = _pick_observation(observations, observation_id)
    payload_input = chosen.input or ""
    payload_output = chosen.output or ""
    metadata = {
        "trace_id": trace_id,
        "observation_id": chosen.observation_id,
        "model": chosen.model or "",
        "name": chosen.name,
    }
    with _open_control_plane() as cp:
        try:
            cp.get_project(project)
            cp.get_dataset(project_id=project, dataset_id=dataset_id)
        except KeyError:
            raise ValueError(
                f"unknown dataset {dataset_id!r} in project {project!r}"
            ) from None
        item = cp.add_dataset_item(
            project_id=project,
            dataset_id=dataset_id,
            input=payload_input,
            expected_output=payload_output or None,
            metadata=metadata,
            source_trace_id=trace_id,
            source_observation_id=chosen.observation_id,
        )
        cp.record_audit(
            workspace_id=cp.get_project(project)["workspace_id"],
            actor=COCKPIT_ACTOR,
            action="add_dataset_item",
            target=f"{project}/{dataset_id}/{item['id']}",
            details=json.dumps({"trace_id": trace_id}),
        )
    return item


def _pick_observation(
    observations: list[Observation], observation_id: str | None
) -> Observation:
    if observation_id:
        for o in observations:
            if o.observation_id == observation_id:
                return o
        raise ValueError(f"observation {observation_id} not in trace")
    for o in observations:
        if o.parent_observation_id is None:
            return o
    return observations[0]


# Prompts (§10.2 tab 6)


def cockpit_prompts_list(project: str) -> list[list[Any]]:
    """Latest version of every prompt in the project."""
    project = project or DEFAULT_PROJECT
    with _open_control_plane() as cp:
        try:
            cp.get_project(project)
        except KeyError:
            return []
        rows = cp.list_prompts(project_id=project)
    return [
        [r["name"], int(r["version"]), r["type"], r["created_by"], r["created_at"]]
        for r in rows
    ]


def cockpit_create_prompt(
    project: str,
    name: str,
    content: str,
    type: str = "text",  # noqa: A002 — matches §4.1 PromptVersion.type
    label: str = "",
    created_by: str = COCKPIT_ACTOR,
    commit_message: str = "",
) -> dict[str, Any]:
    """Create a new prompt version; optionally move ``label`` to it."""
    project = project or DEFAULT_PROJECT
    name = (name or "").strip()
    if not name:
        raise ValueError("prompt name is required")
    if type not in ("text", "chat"):
        raise ValueError("type must be 'text' or 'chat'")
    with _open_control_plane() as cp:
        pid = _ensure_project(cp, project)
        version = cp.create_prompt_version(
            project_id=pid,
            name=name,
            type=type,
            content=content,
            created_by=created_by,
            commit_message=commit_message or None,
        )
        workspace_id = cp.get_project(pid)["workspace_id"]
        cp.record_audit(
            workspace_id=workspace_id,
            actor=created_by,
            action="create_prompt_version",
            target=f"{pid}/{name}@v{version['version']}",
            details=json.dumps({"commit_message": commit_message}),
        )
        if label:
            cp.set_prompt_label(
                project_id=pid, name=name, label=label, version=version["version"]
            )
            cp.record_audit(
                workspace_id=workspace_id,
                actor=created_by,
                action="set_prompt_label",
                target=f"{pid}/{name}/{label}",
                details=json.dumps({"version": version["version"]}),
            )
    return version


def cockpit_set_prompt_label(
    project: str, name: str, label: str, version: int, actor: str = COCKPIT_ACTOR
) -> dict[str, Any]:
    """Move ``label`` to ``version``. Records an audit-log entry (§13.5)."""
    project = project or DEFAULT_PROJECT
    name = (name or "").strip()
    label = (label or "").strip()
    if not (name and label):
        raise ValueError("prompt name and label are required")
    with _open_control_plane() as cp:
        try:
            cp.get_project(project)
        except KeyError:
            raise ValueError(f"unknown project {project!r}") from None
        versions = cp.list_prompt_versions(project_id=project, name=name)
        if not versions:
            raise ValueError(f"unknown prompt {name!r}")
        if int(version) not in {int(v["version"]) for v in versions}:
            raise ValueError(f"prompt {name!r} has no version {int(version)}")
        cp.set_prompt_label(
            project_id=project, name=name, label=label, version=int(version)
        )
        workspace_id = cp.get_project(project)["workspace_id"]
        cp.record_audit(
            workspace_id=workspace_id,
            actor=actor,
            action="set_prompt_label",
            target=f"{project}/{name}/{label}",
            details=json.dumps({"version": int(version)}),
        )
        prompt = cp.get_prompt(project_id=project, name=name, label=label)
    if prompt is None:
        raise ValueError(f"prompt {name!r} has no version {version}")
    return prompt


# Evals (§10.2 tab 7) — read-only over scores until Week 8 runner lands.


def cockpit_evals_list(project: str) -> list[list[Any]]:
    """Past eval runs grouped from ``scores.eval_run_id``."""
    project = project or DEFAULT_PROJECT
    with _open_backend() as backend:
        try:
            rows = backend.execute_readonly_sql(
                project,
                "SELECT eval_run_id, "
                "       count() AS scores, "
                "       avg(value) AS mean_value, "
                "       min(timestamp) AS started_at, "
                "       max(timestamp) AS finished_at "
                "FROM scores "
                "WHERE eval_run_id IS NOT NULL AND eval_run_id <> '' "
                "GROUP BY eval_run_id "
                "ORDER BY started_at DESC",
            )
        except Exception:  # noqa: BLE001 — backend not ready / empty
            rows = []
    return [
        [
            r["eval_run_id"],
            int(r["scores"]),
            float(r.get("mean_value") or 0.0),
            str(r["started_at"]),
            str(r["finished_at"]),
        ]
        for r in rows
    ]


EVALS_DEFER_NOTICE = (
    "Past eval runs are grouped here from the `scores` table by `eval_run_id`. "
    "Launch new runs via the MCP `run_eval` tool or `hfao eval run` (CLI). "
    "Multi-variant experiment tournaments (§16 Q-10) land in **Week 8**."
)


# Annotations (§10.2 tab 8)


def cockpit_annotation_queues_list(project: str) -> list[list[Any]]:
    project = project or DEFAULT_PROJECT
    with _open_control_plane() as cp:
        try:
            cp.get_project(project)
        except KeyError:
            return []
        queues = cp.list_annotation_queues(project_id=project)
    return [[q["id"], q["name"], q["filter_query"], q["created_at"]] for q in queues]


def cockpit_create_annotation_queue(
    project: str,
    name: str,
    filter_query: str = "1=1",
    score_schema: str = "",
) -> dict[str, Any]:
    """Create an annotation queue. ``score_schema`` is comma-separated names."""
    project = project or DEFAULT_PROJECT
    name = (name or "").strip()
    if not name:
        raise ValueError("queue name is required")
    schema = [s.strip() for s in score_schema.split(",") if s.strip()]
    with _open_control_plane() as cp:
        pid = _ensure_project(cp, project)
        queue = cp.create_annotation_queue(
            project_id=pid, name=name, filter_query=filter_query, score_schema=schema
        )
        cp.record_audit(
            workspace_id=cp.get_project(pid)["workspace_id"],
            actor=COCKPIT_ACTOR,
            action="create_annotation_queue",
            target=f"{pid}/{queue['id']}",
            details=json.dumps({"filter_query": filter_query, "schema": schema}),
        )
    return queue


# Monitors (§10.2 tab 9) — backed by hfao.compute.monitor (Week 7).


def cockpit_monitors_list(project: str) -> list[list[Any]]:
    """Rows for the Monitors tab table."""
    project = project or DEFAULT_PROJECT
    with _open_control_plane() as cp:
        try:
            cp.get_project(project)
        except KeyError:
            return []
        monitors = cp.list_monitors(project_id=project)
    return [
        [
            m["id"],
            m["name"],
            m["window"],
            f"{float(m['threshold']):.4f}",
            "yes" if m["enabled"] else "no",
        ]
        for m in monitors
    ]


def cockpit_create_monitor(
    project: str,
    name: str,
    nl_description: str,
    threshold: float,
    operator: str = "gt",
    window: str = "1h",
    channels: str = "",
) -> dict[str, Any]:
    """Create a monitor: NL → SQL via the keyword template generator, persist."""
    from hfao.compute.monitor import create_monitor

    project = project or DEFAULT_PROJECT
    name = (name or "").strip()
    if not name:
        raise ValueError("monitor name is required")
    _validate_monitor_window(window)
    if not math.isfinite(float(threshold)):
        raise ValueError("threshold must be a finite number")
    parsed_channels = [c.strip() for c in (channels or "").split(",") if c.strip()]
    with _open_control_plane() as cp:
        pid = _ensure_project(cp, project)
        monitor = create_monitor(
            cp,
            project_id=pid,
            name=name,
            nl_description=nl_description,
            threshold=float(threshold),
            operator=operator,
            window=window,
            channels=parsed_channels,
        )
        cp.record_audit(
            workspace_id=cp.get_project(pid)["workspace_id"],
            actor=COCKPIT_ACTOR,
            action="create_monitor",
            target=f"{pid}/{monitor['id']}",
            details=json.dumps(
                {"window": window, "operator": operator, "threshold": float(threshold)}
            ),
        )
    return monitor


_MONITOR_WINDOW_RE = re.compile(r"^\s*\d+\s*[smhdw]\s*$", re.IGNORECASE)


def _validate_monitor_window(window: str) -> None:
    """Reject windows the §8.4 generator would silently replace with 1h."""
    if not _MONITOR_WINDOW_RE.match(window or ""):
        raise ValueError(
            f"invalid window {window!r}: use <number><s|m|h|d|w>, e.g. 5m, 1h, 24h"
        )


def cockpit_monitor_nl_preview(nl: str, window: str = "1h") -> str:
    """NL→SQL preview using the production keyword-template generator."""
    from hfao.compute.monitor import KeywordTemplateGenerator

    try:
        _validate_monitor_window(window)
    except ValueError as exc:
        return f"-- ⚠ {exc}"
    result = KeywordTemplateGenerator().generate(description=nl or "", window=window)
    return f"-- {result.backend} (matched={result.matched_template})\n{result.sql}"


# Insights (§16 Q-18) — anomaly engine + replay-verified Q-20 edges.


_INSIGHTS_HEADERS = [
    "id",
    "kind",
    "severity",
    "signal_name",
    "current",
    "baseline",
    "confidence",
    "observed_at",
    "summary",
]


def cockpit_insights_list(
    project: str, since: str = "7d", min_severity: str = "info"
) -> list[list[Any]]:
    """Rows for the Insights tab table. Honest empty-list when no project row."""
    from datetime import datetime, timedelta, timezone

    project = project or DEFAULT_PROJECT
    with _open_control_plane() as cp:
        try:
            cp.get_project(project)
        except KeyError:
            return []
        since_text = since.strip().lower()
        unit = since_text[-1:] if since_text else "d"
        try:
            qty = int(since_text[:-1] or "7")
        except ValueError:
            qty = 7
        delta_map = {"s": 1, "m": 60, "h": 3600, "d": 86_400, "w": 604_800}
        seconds = qty * delta_map.get(unit, 86_400)
        since_iso = (
            datetime.now(timezone.utc) - timedelta(seconds=seconds)
        ).isoformat()
        try:
            rows = cp.list_insights(
                project_id=project,
                since=since_iso,
                min_severity=min_severity,
                limit=100,
            )
        except (ValueError, KeyError):
            return []
    return [
        [
            r["id"],
            r["kind"],
            r["severity"],
            r["signal_name"],
            f"{float(r['current_value']):.4f}",
            f"{float(r['baseline_value']):.4f}",
            f"{float(r['confidence']):.2f}",
            r["observed_at"],
            r["summary"] or "",
        ]
        for r in rows
    ]


def cockpit_insight_detail(project: str, insight_id: str) -> dict[str, Any]:
    """One insight, fully expanded — used by the detail panel."""
    project = project or DEFAULT_PROJECT
    with _open_control_plane() as cp:
        try:
            return cp.get_insight(project_id=project, insight_id=insight_id)
        except KeyError:
            return {}


INSIGHTS_NOTICE = (
    "Anomalies HFAO surfaces **without** being told to watch them (§16 Q-18). "
    "Plus replay-verified decisive errors lifted from Stage-2 "
    "`COUNTERFACTUAL_REPLAY` edges (§16 Q-20). All rows are append-only; the "
    "table dedups by `(signal_name, kind, day)` so a single day's drift "
    "doesn't multiply across worker ticks."
)


MONITORS_DEFER_NOTICE = (
    "Monitors are backed by `hfao.compute.monitor` (SPEC §8.4). The "
    "**keyword-template** SQL generator runs deterministically below; the "
    "LLM-driven generator (`HFAO_JUDGE_PROVIDER`) is opt-in. SQL is frozen on "
    "create — re-running NL→SQL on every tick would silently change "
    "semantics and is explicitly not the contract."
)


# Costs (§10.2 tab 10)


def cockpit_cost_rollup(
    project: str, group_by: list[str] | None = None, window: str = "7d"
) -> list[list[Any]]:
    """Pivot table rows for the Costs tab."""
    from datetime import datetime, timezone

    project = project or DEFAULT_PROJECT
    group_by = group_by or ["model"]
    now = datetime.now(timezone.utc)
    delta = _parse_cockpit_window(window)
    with _open_backend() as backend:
        rows = backend.cost_rollup(
            project, date_from=now - delta, date_to=now, group_by=group_by
        )
    header_cols = list(group_by)
    out: list[list[Any]] = []
    for r in rows:
        row: list[Any] = [r.get(c, "") for c in header_cols]
        row.extend(
            [
                float(r.get("total_cost_usd") or 0.0),
                int(r.get("total_tokens") or 0),
                int(r.get("call_count") or 0),
            ]
        )
        out.append(row)
    return out


def _parse_cockpit_window(window: str):  # type: ignore[no-untyped-def]
    """Local copy of the MCP window parser to keep cockpit self-contained."""
    from datetime import timedelta

    units = {"s": "seconds", "m": "minutes", "h": "hours", "d": "days", "w": "weeks"}
    text = (window or "7d").strip().lower()
    if not text or text[-1] not in units:
        raise ValueError(f"invalid window: {window!r}")
    try:
        return timedelta(**{units[text[-1]]: int(text[:-1])})
    except (ValueError, OverflowError):
        raise ValueError(f"invalid window: {window!r}") from None


# Settings (§10.2 tab 11)


def cockpit_settings_payload() -> dict[str, Any]:
    """Snapshot of effective config + control-plane keys for the Settings tab."""
    keys: list[dict[str, Any]] = []
    with _open_control_plane() as cp:
        for ws in cp.list_workspaces():
            keys.extend(cp.list_api_keys(workspace_id=ws["id"]))
    return {
        "project": CONFIG.project,
        "environment": CONFIG.environment,
        "backend": CONFIG.backend,
        "duckdb_path": _resolved_duckdb_path() if CONFIG.backend == "duckdb" else None,
        "clickhouse_dsn": (
            _redact_dsn(CONFIG.clickhouse_dsn) if CONFIG.backend == "clickhouse" else None
        ),
        "control_plane_dsn": _redact_dsn(CONFIG.control_plane_dsn),
        "redaction_profile": CONFIG.redaction_profile,
        "judge_provider": CONFIG.judge_provider,
        "judge_model": CONFIG.judge_model,
        "mcp_read_only": CONFIG.mcp_read_only,
        "api_keys": [
            {
                "id": k["id"],
                "prefix": k["prefix"],
                "role": k["role"],
                "name": k["name"],
                "created_at": k["created_at"],
                "revoked": k.get("revoked_at") is not None,
            }
            for k in keys
        ],
    }


def cockpit_change_setting(
    project: str,
    *,
    actor_role: str,
    actor_key_id: str | None,
    setting: str,
    value: str,
) -> dict[str, Any]:
    """Apply a settings change with RBAC + audit (§13.2, §13.5).

    Used by the AC §13 tests and the Settings tab's "change redaction
    profile" / "change judge model" forms. Persistence of the new value
    lives in the control plane's workspace settings (future); for now we
    enforce the gate and record the audit so the contract is exercised
    end-to-end. The Week 7 settings store will add the persistence side.
    """
    from hfao.auth.rbac import Permission, Role, require_permission

    permission = _SETTING_PERMISSIONS.get(setting, Permission.SETTINGS_WRITE)
    require_permission(cast(Role, actor_role), permission)
    project = project or DEFAULT_PROJECT
    with _open_control_plane() as cp:
        _ensure_project(cp, project)
        workspace_id = cp.get_project(project)["workspace_id"]
        cp.record_audit(
            workspace_id=workspace_id,
            actor=actor_key_id or COCKPIT_ACTOR,
            action=f"settings:{setting}",
            target=f"{project}/{setting}",
            details=json.dumps({"value": value}),
        )
    return {"setting": setting, "value": value, "actor_role": actor_role}


_SETTING_PERMISSIONS: dict[str, Any] = {}


def _init_setting_permissions() -> None:
    from hfao.auth.rbac import Permission

    _SETTING_PERMISSIONS.update(
        {
            "redaction_profile": Permission.REDACTION_CONFIG_WRITE,
            "sso_config": Permission.SSO_CONFIG_WRITE,
            "judge_model": Permission.SETTINGS_WRITE,
            "judge_provider": Permission.SETTINGS_WRITE,
        }
    )


_init_setting_permissions()


# Ask HFAO (§10.2 tab 12) — local copilot router over the §9 MCP surface.


_ASK_HELP = "Ask something like 'recent traces', 'failures', 'cost', or 'trace <id>'."
_TRACE_REF_RE = re.compile(
    r"\btrace\s+(?:id\s+)?`?([0-9A-Za-z][0-9A-Za-z_\-]*)`?", re.IGNORECASE
)
_TRACE_REF_STOPWORDS = frozenset(
    {
        "with", "for", "of", "the", "a", "an", "that", "which", "where", "id",
        "ids", "cost", "costs", "failures", "failure", "errors", "error", "is",
        "in", "and",
    }
)


def _trace_ref(text: str) -> str | None:
    """Return the trace id named by ``trace <id>`` anywhere in ``text``."""
    for m in _TRACE_REF_RE.finditer(text):
        candidate = m.group(1)
        if candidate.lower() not in _TRACE_REF_STOPWORDS:
            return candidate
    return None


def cockpit_ask_hfao(project: str, question: str) -> str:
    """Answer a question about the project's traces from real storage reads.

    A deterministic intent router for v1: every answer is *grounded* in the
    same storage reads the §9.2 read tools use (trace list, trace detail,
    causal edges, cost rollup). A judge-model-driven orchestrator can
    replace this body later without breaking the cockpit API.
    """
    project = project or DEFAULT_PROJECT
    text = (question or "").strip()
    if not text:
        return _ASK_HELP
    lower = text.lower()
    try:
        with _open_backend() as backend:
            trace_id = _trace_ref(text)
            if trace_id is not None:
                return _ask_trace(backend, project, trace_id)
            if any(k in lower for k in ("fail", "error", "decisive")):
                return _ask_failures(backend, project)
            if "cost" in lower:
                return _ask_cost(project)
            # Default: list recent traces
            rows = backend.list_traces(project, limit=10)
            if not rows:
                return f"No traces yet in **{project}**."
            return _format_trace_rows(f"Most recent traces in **{project}**:", rows)
    except Exception as exc:  # noqa: BLE001 - return a chat-friendly error
        return f"Sorry, that lookup failed: `{exc!s}`"


def _ask_trace(backend: StorageBackend, project: str, trace_id: str) -> str:
    observations = backend.get_trace(project, trace_id)
    if not observations:
        return f"No trace `{trace_id}` in **{project}**."
    edges = backend.get_causal_edges(project, trace_id)
    has_err = any(o.status == "error" for o in observations)
    lines = [
        f"Trace `{trace_id}` in **{project}**: "
        f"{len(observations)} spans, "
        f"status={'error' if has_err else 'ok'}.",
    ]
    if edges:
        lines.append("Causal hypotheses (not verdicts — weigh by confidence):")
        for e in sorted(edges, key=lambda e: e.confidence, reverse=True)[:5]:
            lines.append(
                f"- {e.edge_type} (conf={e.confidence:.2f}, "
                f"method={e.method}, replay={'yes' if e.replay_supported else 'no'}): "
                f"{e.evidence}"
            )
    return "\n".join(lines)


def _ask_failures(backend: StorageBackend, project: str) -> str:
    """List failing traces with whole-trace span counts and cost.

    ``list_traces(where_sql=...)`` filters *spans* before grouping, so its
    aggregates only cover the error spans; re-read each trace for totals.
    """
    error_rows = backend.list_traces(project, where_sql="status = 'error'", limit=10)
    if not error_rows:
        return f"No error traces found in **{project}** in the recent window."
    rows: list[dict[str, Any]] = []
    for r in error_rows:
        tid = str(r.get("trace_id", ""))
        obs_dicts = [_obs_to_dict(o) for o in backend.get_trace(project, tid)]
        rows.append(
            {
                "trace_id": tid,
                "span_count": len(obs_dicts),
                "has_error": True,
                "total_cost_usd": _sum_cost(obs_dicts),
            }
        )
    return _format_trace_rows(f"Most recent failing traces in **{project}**:", rows)


def _ask_cost(project: str) -> str:
    pivot = cockpit_cost_rollup(project, ["model"], "7d")
    if not pivot:
        return (
            f"No cost rollup rows for **{project}** in the last 7d. The rollup "
            "is refreshed by the cost-rollup worker, so recent traces may not "
            "be counted yet (the Home tab shows raw trace cost)."
        )
    lines = ["Cost by model (last 7d):"]
    for row in pivot:
        model, cost, tokens, calls = row[0], row[1], row[2], row[3]
        lines.append(f"- `{model or '∅'}`: ${cost:.4f} · {tokens} tok · {calls} calls")
    return "\n".join(lines)


def ask_hfao_history(
    project: str, message: str, history: list[dict[str, Any]] | None
) -> list[dict[str, Any]]:
    """Append one Ask HFAO exchange to a Gradio 6 messages-format history."""
    answer = cockpit_ask_hfao(project, message or "")
    return [
        *(history or []),
        {"role": "user", "content": message or ""},
        {"role": "assistant", "content": answer},
    ]


def _format_trace_rows(header: str, rows: list[dict[str, Any]]) -> str:
    lines = [header]
    for r in rows[:10]:
        tid = r.get("trace_id", "")
        spans = int(r.get("span_count") or 0)
        cost = float(r.get("total_cost_usd") or 0.0)
        status = "error" if r.get("has_error") else "ok"
        lines.append(f"- `{tid}` · {spans} spans · {status} · ${cost:.4f}")
    return "\n".join(lines)


# ---- helpers --------------------------------------------------------------


def _obs_to_dict(obs: Observation) -> dict[str, Any]:
    return cast("dict[str, Any]", msgspec.to_builtins(obs))


def _empty_trace_payload() -> dict[str, Any]:
    return {
        "tree_html": span_tree.render([]),
        "chat_messages": [
            trace_chat.assistant("_(select a trace from the Traces tab)_")
        ],
        "scores_table": [],
        "edges_table": [],
        "summary": "no trace selected",
    }


def _num(payload: object, key: str) -> float:
    """Read a numeric field from a JSON-shaped sub-dict (0 when absent)."""
    if not isinstance(payload, dict):
        return 0.0
    value: object = cast("dict[str, Any]", payload).get(key)
    return float(value) if isinstance(value, (int, float)) else 0.0


def _sum_cost(observations: Iterable[dict[str, Any]]) -> float:
    return sum(_num(o.get("cost"), "total_cost_usd") for o in observations)


def _trace_summary(observations: Iterable[dict[str, Any]]) -> str:
    obs_list = list(observations)
    if not obs_list:
        return "no observations"
    spans = len(obs_list)
    total_tokens = int(sum(_num(o.get("usage"), "total_tokens") for o in obs_list))
    total_cost = _sum_cost(obs_list)
    return f"{spans} spans · {total_tokens} tokens · ${total_cost:.4f}"


# ---- UI -------------------------------------------------------------------


_TRACES_HEADERS = [
    "trace_id",
    "spans",
    "status",
    "tokens",
    "cost",
    "session",
    "first_start",
    "last_end",
]


def build_blocks() -> gr.Blocks:
    """Construct the cockpit ``gr.Blocks`` UI.

    Theme is supplied at ``launch()`` time per Gradio 6.0 API.
    """
    with gr.Blocks(title="HFAO Cockpit") as demo:
        gr.Markdown("# HFAO Observatory")
        with gr.Row():
            project = gr.Dropdown(
                choices=[DEFAULT_PROJECT],
                value=DEFAULT_PROJECT,
                label="Project",
                allow_custom_value=True,
                scale=2,
            )
            refresh_btn = gr.Button("Refresh", scale=1)

        with gr.Tabs():
            with gr.Tab("Home"):
                _build_home_tab(project, refresh_btn)
            with gr.Tab("Traces"):
                _build_traces_tab(project, refresh_btn)
            with gr.Tab("Trace detail") as trace_detail_tab:
                _build_trace_detail_tab(project, trace_detail_tab)
            with gr.Tab("Live tail"):
                _build_live_tail_tab(project)
            with gr.Tab("Datasets"):
                _build_datasets_tab(project, refresh_btn)
            with gr.Tab("Prompts"):
                _build_prompts_tab(project, refresh_btn)
            with gr.Tab("Evals"):
                _build_evals_tab(project, refresh_btn)
            with gr.Tab("Annotations"):
                _build_annotations_tab(project, refresh_btn)
            with gr.Tab("Monitors"):
                _build_monitors_tab(project, refresh_btn)
            with gr.Tab("Costs"):
                _build_costs_tab(project, refresh_btn)
            with gr.Tab("Insights"):
                _build_insights_tab(project, refresh_btn)
            with gr.Tab("Settings"):
                _build_settings_tab(refresh_btn)
            with gr.Tab("Ask HFAO"):
                _build_ask_hfao_tab(project)

    return demo



def _build_home_tab(project: gr.Dropdown, refresh_btn: gr.Button) -> None:
    with gr.Row():
        traces_card = gr.Number(label="Traces (last 200)", value=0, interactive=False)
        spans_card = gr.Number(label="Spans (last 200)", value=0, interactive=False)
        error_rate_card = gr.Number(
            label="Error rate", value=0.0, precision=3, interactive=False
        )
        cost_card = gr.Number(
            label="Total cost USD", value=0.0, precision=4, interactive=False
        )
    recent_html = gr.HTML(label="Recent activity")

    def _home_payload(p: str) -> tuple[int, int, float, float, str]:
        stats = cockpit_quick_stats(p)
        traces = cockpit_recent_traces(p, limit=20)
        return (
            stats["trace_count"],
            stats["span_count"],
            stats["error_rate"],
            stats["total_cost_usd"],
            live_tail.render(traces, max_rows=20),
        )

    project.change(
        _home_payload,
        inputs=[project],
        outputs=[traces_card, spans_card, error_rate_card, cost_card, recent_html],
        api_name="cockpit.read.home",
    )
    refresh_btn.click(
        _home_payload,
        inputs=[project],
        outputs=[traces_card, spans_card, error_rate_card, cost_card, recent_html],
    )


def _build_traces_tab(project: gr.Dropdown, refresh_btn: gr.Button) -> None:
    with gr.Row():
        where_box = gr.Textbox(
            label="WHERE filter (optional SQL fragment)",
            value="1=1",
            scale=3,
            placeholder="status = 'error' AND model LIKE 'gpt-%'",
        )
        limit = gr.Slider(
            minimum=10,
            maximum=5000,
            value=200,
            step=10,
            label="Row limit (≤ 5000)",
            scale=2,
        )
    table = gr.Dataframe(
        headers=_TRACES_HEADERS,
        wrap=False,
        interactive=False,
    )

    def _load(p: str, w: str, n: float) -> list[list[Any]]:
        return cockpit_traces_table(p, w or "1=1", limit=int(n))

    project.change(_load, inputs=[project, where_box, limit], outputs=[table])
    where_box.submit(
        _load,
        inputs=[project, where_box, limit],
        outputs=[table],
        api_name="cockpit.read.traces",
    )
    refresh_btn.click(_load, inputs=[project, where_box, limit], outputs=[table])
    limit.release(_load, inputs=[project, where_box, limit], outputs=[table])


def _build_trace_detail_tab(project: gr.Dropdown, _tab: gr.Tab) -> None:
    with gr.Row():
        trace_id_box = gr.Textbox(
            label="Trace ID",
            placeholder="paste a trace_id from the Traces tab",
            scale=4,
        )
        load_btn = gr.Button("Load", variant="primary", scale=1)
    summary = gr.Markdown("_(no trace selected)_")
    with gr.Row():
        with gr.Column(scale=2):
            tree_html = gr.HTML(span_tree.render([]))
        with gr.Column(scale=3):
            chat = gr.Chatbot(label="Trace as chat", height=520)
    with gr.Accordion("Scores", open=False):
        scores_table = gr.Dataframe(
            headers=["name", "value", "string_value", "source", "judge_model"],
            interactive=False,
        )
    with gr.Accordion("Causal edges", open=False):
        edges_table = gr.Dataframe(
            headers=[
                "source",
                "target",
                "edge_type",
                "confidence",
                "method",
                "replay_supported",
            ],
            interactive=False,
        )

    def _load(p: str, tid: str) -> tuple[str, list[trace_chat.ChatTurn], str, list[Any], list[Any]]:
        payload = cockpit_trace_detail(p, tid.strip())
        return (
            payload["tree_html"],
            payload["chat_messages"],
            payload["summary"],
            payload["scores_table"],
            payload["edges_table"],
        )

    load_btn.click(
        _load,
        inputs=[project, trace_id_box],
        outputs=[tree_html, chat, summary, scores_table, edges_table],
        api_name="cockpit.read.trace_detail",
    )
    trace_id_box.submit(
        _load,
        inputs=[project, trace_id_box],
        outputs=[tree_html, chat, summary, scores_table, edges_table],
    )


def _build_live_tail_tab(project: gr.Dropdown) -> None:
    panel = gr.HTML(live_tail.render([]))
    timer = gr.Timer(value=1.0)

    def _tick(p: str) -> str:
        return cockpit_live_tail(p)

    timer.tick(_tick, inputs=[project], outputs=[panel])
    project.change(
        _tick,
        inputs=[project],
        outputs=[panel],
        api_name="cockpit.read.live_tail",
    )


# ---- Week 6 tabs ----------------------------------------------------------


_DATASETS_HEADERS = ["id", "name", "description", "created_at"]


def _build_datasets_tab(project: gr.Dropdown, refresh_btn: gr.Button) -> None:
    with gr.Row():
        new_name = gr.Textbox(label="New dataset name", scale=2)
        new_desc = gr.Textbox(label="Description (optional)", scale=3)
        create_btn = gr.Button("Create dataset", variant="primary", scale=1)
    create_msg = gr.Markdown()
    table = gr.Dataframe(headers=_DATASETS_HEADERS, interactive=False)

    def _list(p: str) -> list[list[Any]]:
        return cockpit_datasets_list(p)

    def _create(p: str, name: str, desc: str) -> tuple[str, list[list[Any]]]:
        try:
            ds = cockpit_create_dataset(p, name, desc)
            return f"Created dataset `{ds['id']}` ({ds['name']}).", cockpit_datasets_list(p)
        except (ValueError, KeyError) as exc:
            return f"⚠ {exc}", cockpit_datasets_list(p)

    project.change(_list, inputs=[project], outputs=[table],
                   api_name="cockpit.read.datasets")
    refresh_btn.click(_list, inputs=[project], outputs=[table])
    create_btn.click(
        _create,
        inputs=[project, new_name, new_desc],
        outputs=[create_msg, table],
        api_name="cockpit.write.create_dataset",
    )


_PROMPTS_HEADERS = ["name", "latest_version", "type", "created_by", "created_at"]


def _build_prompts_tab(project: gr.Dropdown, refresh_btn: gr.Button) -> None:
    with gr.Row():
        name_box = gr.Textbox(label="Prompt name", scale=2)
        type_dd = gr.Dropdown(choices=["text", "chat"], value="text",
                              label="Type", scale=1)
        label_box = gr.Textbox(label="Set label (optional)", value="production",
                               scale=1)
    content_box = gr.Code(label="Content", language="markdown", lines=4)
    commit_box = gr.Textbox(label="Commit message (optional)")
    with gr.Row():
        create_btn = gr.Button("Create version", variant="primary", scale=1)
    create_msg = gr.Markdown()
    table = gr.Dataframe(headers=_PROMPTS_HEADERS, interactive=False)

    with gr.Accordion("Move a label to a version", open=False):
        with gr.Row():
            move_name = gr.Textbox(label="Prompt name", scale=2)
            move_label = gr.Textbox(label="Label", value="production", scale=1)
            move_version = gr.Number(label="Version", value=1, precision=0, scale=1)
            move_btn = gr.Button("Move label", scale=1)
        move_msg = gr.Markdown()

    def _list(p: str) -> list[list[Any]]:
        return cockpit_prompts_list(p)

    def _create(
        p: str, name: str, typ: str, content: str, label: str, commit: str
    ) -> tuple[str, list[list[Any]]]:
        try:
            v = cockpit_create_prompt(
                p, name, content or "", typ, label or "", commit_message=commit or ""
            )
            return (
                f"Created `{v['name']}` v{v['version']}"
                + (f" → label `{label}`" if label else ""),
                cockpit_prompts_list(p),
            )
        except (ValueError, KeyError) as exc:
            return f"⚠ {exc}", cockpit_prompts_list(p)

    def _move(p: str, name: str, label: str, version: float) -> tuple[str, list[list[Any]]]:
        try:
            prompt = cockpit_set_prompt_label(p, name, label, int(version))
            msg = f"`{prompt['name']}` label `{label}` → v{prompt['version']}"
            return msg, cockpit_prompts_list(p)
        except (ValueError, KeyError) as exc:
            return f"⚠ {exc}", cockpit_prompts_list(p)

    project.change(_list, inputs=[project], outputs=[table],
                   api_name="cockpit.read.prompts")
    refresh_btn.click(_list, inputs=[project], outputs=[table])
    create_btn.click(
        _create,
        inputs=[project, name_box, type_dd, content_box, label_box, commit_box],
        outputs=[create_msg, table],
        api_name="cockpit.write.create_prompt",
    )
    move_btn.click(
        _move,
        inputs=[project, move_name, move_label, move_version],
        outputs=[move_msg, table],
        api_name="cockpit.write.move_prompt_label",
    )


_EVALS_HEADERS = ["eval_run_id", "score_count", "mean_value", "started_at", "finished_at"]


def _build_evals_tab(project: gr.Dropdown, refresh_btn: gr.Button) -> None:
    gr.Markdown(EVALS_DEFER_NOTICE)
    table = gr.Dataframe(headers=_EVALS_HEADERS, interactive=False)

    def _list(p: str) -> list[list[Any]]:
        return cockpit_evals_list(p)

    project.change(_list, inputs=[project], outputs=[table],
                   api_name="cockpit.read.evals")
    refresh_btn.click(_list, inputs=[project], outputs=[table])


_ANNOTATIONS_HEADERS = ["id", "name", "filter_query", "created_at"]


def _build_annotations_tab(project: gr.Dropdown, refresh_btn: gr.Button) -> None:
    with gr.Row():
        name_box = gr.Textbox(label="Queue name", scale=2)
        filter_box = gr.Textbox(
            label="Filter (SQL WHERE)", value="status = 'error'", scale=3
        )
        schema_box = gr.Textbox(
            label="Score schema (comma-separated names)",
            value="quality,helpfulness",
            scale=2,
        )
        create_btn = gr.Button("Create queue", variant="primary", scale=1)
    create_msg = gr.Markdown()
    table = gr.Dataframe(headers=_ANNOTATIONS_HEADERS, interactive=False)

    def _list(p: str) -> list[list[Any]]:
        return cockpit_annotation_queues_list(p)

    def _create(p: str, n: str, f: str, s: str) -> tuple[str, list[list[Any]]]:
        try:
            q = cockpit_create_annotation_queue(p, n, f or "1=1", s or "")
            return f"Created queue `{q['id']}` ({q['name']}).", cockpit_annotation_queues_list(p)
        except (ValueError, KeyError) as exc:
            return f"⚠ {exc}", cockpit_annotation_queues_list(p)

    project.change(_list, inputs=[project], outputs=[table],
                   api_name="cockpit.read.annotation_queues")
    refresh_btn.click(_list, inputs=[project], outputs=[table])
    create_btn.click(
        _create,
        inputs=[project, name_box, filter_box, schema_box],
        outputs=[create_msg, table],
        api_name="cockpit.write.create_annotation_queue",
    )


_MONITORS_HEADERS = ["id", "name", "window", "threshold", "enabled"]


def _build_monitors_tab(project: gr.Dropdown, refresh_btn: gr.Button) -> None:
    gr.Markdown(MONITORS_DEFER_NOTICE)
    table = gr.Dataframe(headers=_MONITORS_HEADERS, interactive=False)
    with gr.Row():
        nl_box = gr.Textbox(
            label="Natural-language description",
            value="error rate over the last hour",
            scale=3,
        )
        window_box = gr.Textbox(label="Window (e.g. 5m, 1h, 24h)", value="1h", scale=1)
        preview_btn = gr.Button("Preview SQL", scale=1)
    preview = gr.Code(label="Generated SQL", language="sql")
    with gr.Accordion("Create monitor", open=False):
        with gr.Row():
            name_box = gr.Textbox(label="Monitor name", scale=2)
            operator_dd = gr.Dropdown(
                choices=["gt", "lt", "gte", "lte", "eq"], value="gt",
                label="Operator", scale=1,
            )
            threshold_box = gr.Number(label="Threshold", value=0.05, scale=1)
            channels_box = gr.Textbox(
                label="Channels (comma-separated webhook URLs)", scale=2
            )
            create_btn = gr.Button("Create", variant="primary", scale=1)
        create_msg = gr.Markdown()

    def _list(p: str) -> list[list[Any]]:
        return cockpit_monitors_list(p)

    def _preview(nl: str, window: str) -> str:
        return cockpit_monitor_nl_preview(nl, window)

    def _create(
        p: str, n: str, nl: str, thr: float, op: str, w: str, ch: str
    ) -> tuple[str, list[list[Any]]]:
        try:
            m = cockpit_create_monitor(p, n, nl, float(thr), op, w, ch)
            return f"Created monitor `{m['id']}` ({m['name']}).", cockpit_monitors_list(p)
        except (ValueError, KeyError) as exc:
            return f"⚠ {exc}", cockpit_monitors_list(p)

    project.change(_list, inputs=[project], outputs=[table],
                   api_name="cockpit.read.monitors")
    refresh_btn.click(_list, inputs=[project], outputs=[table])
    preview_btn.click(
        _preview,
        inputs=[nl_box, window_box],
        outputs=[preview],
        api_name="cockpit.read.monitor_preview",
    )
    create_btn.click(
        _create,
        inputs=[
            project, name_box, nl_box, threshold_box, operator_dd, window_box,
            channels_box,
        ],
        outputs=[create_msg, table],
        api_name="cockpit.write.create_monitor",
    )


_COSTS_HEADERS_TAIL = ["total_cost_usd", "total_tokens", "call_count"]


def _build_insights_tab(project: gr.Dropdown, refresh_btn: gr.Button) -> None:
    gr.Markdown(INSIGHTS_NOTICE)
    with gr.Row():
        since_box = gr.Textbox(
            label="Window (e.g. 24h, 7d, 30d)", value="7d", scale=1
        )
        sev_dd = gr.Dropdown(
            choices=["info", "notice", "warning", "critical"],
            value="info",
            label="Min severity",
            scale=1,
        )
    table = gr.Dataframe(headers=_INSIGHTS_HEADERS, interactive=False, wrap=True)
    with gr.Accordion("Inspect insight", open=False):
        with gr.Row():
            iid_box = gr.Textbox(label="Insight id", scale=3)
            inspect_btn = gr.Button("Open", scale=1)
        detail = gr.JSON(label="Insight detail", visible=True)

    def _list(p: str, since: str, sev: str) -> list[list[Any]]:
        return cockpit_insights_list(p, since=since, min_severity=sev)

    def _detail(p: str, iid: str) -> dict[str, Any]:
        return cockpit_insight_detail(p, iid.strip())

    project.change(
        _list,
        inputs=[project, since_box, sev_dd],
        outputs=[table],
        api_name="cockpit.read.insights",
    )
    refresh_btn.click(
        _list, inputs=[project, since_box, sev_dd], outputs=[table]
    )
    since_box.submit(_list, inputs=[project, since_box, sev_dd], outputs=[table])
    sev_dd.change(_list, inputs=[project, since_box, sev_dd], outputs=[table])
    inspect_btn.click(
        _detail,
        inputs=[project, iid_box],
        outputs=[detail],
        api_name="cockpit.read.insight_detail",
    )


def _build_costs_tab(project: gr.Dropdown, refresh_btn: gr.Button) -> None:
    with gr.Row():
        group_dd = gr.Dropdown(
            choices=["model", "user_id", "agent_id", "prompt_name", "date"],
            value="model",
            label="Group by",
            scale=2,
        )
        window_box = gr.Textbox(label="Window", value="7d", scale=1)
    table = gr.Dataframe(interactive=False)

    def _rollup(p: str, group: str, window: str) -> list[list[Any]]:
        try:
            return cockpit_cost_rollup(p, [group], window)
        except (ValueError, KeyError):
            return []

    project.change(
        _rollup,
        inputs=[project, group_dd, window_box],
        outputs=[table],
        api_name="cockpit.read.costs",
    )
    refresh_btn.click(_rollup, inputs=[project, group_dd, window_box], outputs=[table])
    group_dd.change(_rollup, inputs=[project, group_dd, window_box], outputs=[table])
    window_box.submit(_rollup, inputs=[project, group_dd, window_box], outputs=[table])


def _build_settings_tab(refresh_btn: gr.Button) -> None:
    settings_md = gr.Markdown()
    keys_table = gr.Dataframe(
        headers=["id", "prefix", "role", "name", "created_at", "revoked"],
        interactive=False,
    )

    def _render() -> tuple[str, list[list[Any]]]:
        payload = cockpit_settings_payload()
        lines = [
            "### Effective configuration",
            f"- **Project**: `{payload['project']}`",
            f"- **Environment**: `{payload['environment']}`",
            f"- **Backend**: `{payload['backend']}`",
            (
                f"- **DuckDB path**: `{payload['duckdb_path']}`"
                if payload["duckdb_path"] is not None
                else f"- **ClickHouse**: `{payload['clickhouse_dsn']}`"
            ),
            f"- **Control plane**: `{payload['control_plane_dsn']}`",
            f"- **Redaction profile**: `{payload['redaction_profile']}`",
            f"- **Judge**: `{payload['judge_provider']}` / `{payload['judge_model']}`",
            f"- **MCP read-only**: `{payload['mcp_read_only']}`",
            "",
            "### API keys",
        ]
        rows = [
            [k["id"], k["prefix"], k["role"], k["name"], k["created_at"],
             "yes" if k["revoked"] else "no"]
            for k in payload["api_keys"]
        ]
        if not rows:
            lines.append("_No API keys issued yet. Use `hfao keys issue` (Week 6 §13)._")
        return "\n".join(lines), rows

    refresh_btn.click(_render, outputs=[settings_md, keys_table])
    # Render once at build time so the tab isn't empty on first paint.
    initial_md, initial_keys = _render()
    settings_md.value = initial_md
    keys_table.value = initial_keys


def _build_ask_hfao_tab(project: gr.Dropdown) -> None:
    gr.Markdown(
        "Ask grounded questions about your traces. v1 routes the question "
        "through the §9 MCP read tools deterministically — try `recent traces`, "
        "`failures`, `cost`, or `trace <id>`."
    )
    chatbot = gr.Chatbot(height=420)
    msg = gr.Textbox(label="Ask HFAO", placeholder="failures · cost · trace <id>")

    def _respond(
        message: str, history: list[dict[str, Any]] | None, p: str
    ) -> tuple[str, list[dict[str, Any]]]:
        return "", ask_hfao_history(p, message, history)

    msg.submit(
        _respond,
        inputs=[msg, chatbot, project],
        outputs=[msg, chatbot],
        api_name="cockpit.read.ask_hfao",
    )


demo = build_blocks()


if __name__ == "__main__":
    theme = gr.themes.Soft(primary_hue="indigo", secondary_hue="violet")
    demo.launch(mcp_server=True, server_port=7860, theme=theme)
