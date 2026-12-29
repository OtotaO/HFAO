"""HFAO Cockpit — Gradio 6 single-file UI.

SPEC §10. One ``gr.Tab`` per §10.2 page (plus Insights, §16 Q-18):

    Home · Traces · Trace detail · Live tail · Datasets · Prompts · Evals ·
    Annotations · Monitors · Costs · Insights · Settings · Ask HFAO

Not every §10.2 element is built yet (e.g. the Traces structured filters,
the Prompts diff view, the Annotations review mode, Settings forms); see
the tab UIs for what is wired.

Imports from ``hfao.*`` only — no SQL leaks outside ``packages/hfao/storage``
(Appendix C rule 4).

Launch:

    python -m hfao.cli up
    # → apps.cockpit.cockpit:demo.launch(mcp_server=True, server_port=7860,
    #                                     auth=launch_auth(), app_kwargs=app_kwargs())

Every read-side handler is registered once with ``api_name="cockpit.read.*"``
so it auto-exports as a Gradio MCP tool (named ``cockpit_read_*``) when
``mcp_server=True`` (§10.4); write-side handlers use ``cockpit.write.*``.
Every other listener is ``api_visibility="private"`` and is not exported.

Deferrals (§16 Q-17) are surfaced honestly in the UI:

- **Evals** tab launches offline eval runs (echo runtime only; the
  cockpit takes no runtime URL) and lists past runs from the ``scores``
  table (grouped by ``eval_run_id``); a failed gate is highlighted.
- **Monitors** tab lists monitors and creates them through the §8.4
  ``hfao.compute.monitor`` engine; the NL→SQL preview uses the deterministic
  keyword-template generator (the LLM generator is opt-in).

Neither tab silently fakes engine output.
"""

from __future__ import annotations

import asyncio
import contextlib
import html
import json
import math
import os
import re
import secrets
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from datetime import datetime, timedelta, timezone
from typing import Any, NamedTuple, TypeVar, cast
from urllib.parse import urlencode

import gradio as gr
import msgspec
from gradio.context import LocalContext
from gradio.utils import get_space
from hfao.auth import hf_oauth, users
from hfao.auth.rbac import Permission, Role, can, require_permission
from hfao.compute.causal.pipeline import attribute_failure
from hfao.config import HFAOConfig, with_local_paths
from hfao.ingest.body_offload import (
    BODY_CUT,
    BODY_READ_ERRORS,
    read_back,
    read_body,
    stream_body,
)
from hfao.schema.events import Observation
from hfao.storage import StorageBackend
from hfao.storage.clickhouse_backend import ClickHouseBackend
from hfao.storage.control_plane import ControlPlane
from hfao.storage.duckdb_backend import DuckDBBackend
from starlette.requests import Request
from starlette.responses import PlainTextResponse, Response, StreamingResponse
from starlette.routing import Route

from apps.cockpit.components import live_tail, span_tree, trace_chat

CONFIG = HFAOConfig.from_env()
DEFAULT_PROJECT = CONFIG.project
COCKPIT_ACTOR = "cockpit"
DEFAULT_WORKSPACE_SLUG = "default"
# The HF Space shape signs in with gr.LoginButton instead of a password (§10.5).
IN_SPACE = get_space() is not None
# Where the cockpit serves offloaded bodies whole (§6.6, §16 Q-60). Under
# Gradio's API prefix, which its SSR proxy passes on to Python.
BODY_ROUTE = "/gradio_api/hfao/body"
if IN_SPACE:
    hf_oauth.require_sign_in()  # before Gradio builds the login routes below
# The account that owns the Space, set by Hugging Face (§16 Q-50).
SPACE_AUTHOR = os.environ.get("SPACE_AUTHOR_NAME")


# ---- backend lifecycle ---------------------------------------------------


_shared_backend: StorageBackend | None = None


def share_backend(backend: StorageBackend | None) -> None:
    """Make every handler use ``backend`` instead of opening its own.

    ``hfao up`` passes the DuckDB backend that ingest, MCP and the workers of
    this process use too (§16 Q-25). ``None`` undoes it.
    """
    global _shared_backend
    _shared_backend = backend


@contextlib.contextmanager
def _open_backend() -> Iterator[StorageBackend]:
    """The shared backend, or the configured one opened for this call.

    Per Appendix A: ``HFAO_BACKEND=duckdb`` (default) → DuckDB at
    ``HFAO_DUCKDB_PATH``; ``HFAO_BACKEND=clickhouse`` → ClickHouse via
    ``HFAO_CLICKHOUSE_DSN``.
    """
    if _shared_backend is not None:
        yield _shared_backend
        return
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
    """The DuckDB file the cockpit actually opens, as Settings reports it."""
    return with_local_paths(CONFIG).duckdb_path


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


# ---- login (§10.5, §16 Q-39) ----------------------------------------------


class CockpitAuthError(gr.Error):
    """The caller is not signed in, or may not do this.

    ``gr.Error`` is a ``ValueError``, so write handlers show it next to the
    form like any other refused input; elsewhere it becomes a toast.
    """

    def __init__(self, message: str) -> None:
        # Toasts render HTML, and the message may quote a project id.
        super().__init__(
            html.escape(message, quote=False), title="Not allowed", print_exception=False
        )

    def __str__(self) -> str:
        return self.message


def _check_login(username: str, password: str) -> bool:
    with _open_control_plane() as cp:
        return users.authenticate(cp, username, password)


async def _login(username: str, password: str) -> bool:
    # Gradio awaits this on its event loop; scrypt would block every request.
    return await asyncio.to_thread(_check_login, username, password)


def launch_auth() -> Callable[..., Any] | None:
    """``auth=`` for ``demo.launch()``: login is on once one user exists."""
    if IN_SPACE:
        return None
    with _open_control_plane() as cp:
        return _login if cp.has_users() else None


def _request_username() -> str | None:
    """Who sent the Gradio request being handled, UI and API alike."""
    request = LocalContext.request.get(None)
    if not IN_SPACE:
        return getattr(request, "username", None)
    scope = getattr(getattr(request, "request", None), "scope", None) or {}
    info = scope.get("session", {}).get("oauth_info")
    if not info or info.get("expires_at", 0) < time.time():
        return None
    return gr.OAuthProfile(info["userinfo"]).username


def _current_user(cp: ControlPlane) -> dict[str, Any] | None:
    """The signed-in user's row, or ``None`` while login is off.

    Read on every call, so a changed role applies at once. Users added while
    the cockpit runs without a login lock it until it is restarted.
    """
    if not IN_SPACE and not cp.has_users():
        return None
    username = _request_username()
    if username is None:
        raise CockpitAuthError(
            "Sign in with Hugging Face first."
            if IN_SPACE
            else "Sign in first. If the login page does not appear, restart `hfao up`."
        )
    user = cp.get_user(username)
    if user is None and IN_SPACE and username and username == SPACE_AUTHOR:
        user = _create_space_owner(cp, username)
    if user is None:
        raise CockpitAuthError(f"{username} is not a user of this HFAO instance.")
    return user


def _create_space_owner(cp: ControlPlane, username: str) -> dict[str, Any] | None:
    """The Space's author signed in for the first time (§16 Q-50).

    ``username`` must come from the verified OAuth profile. The row's password
    is random and unknown: a Space does not use it.
    """
    # Several requests of the first page load may get here at once.
    with contextlib.suppress(ValueError):
        users.create(
            cp,
            username=username,
            password=secrets.token_urlsafe(32),
            workspace_id=cp.ensure_default_workspace()["id"],
            role="owner",
            actor=username,
        )
    return cp.get_user(username)


def _actor(cp: ControlPlane) -> str:
    """Audit-log actor: the signed-in user, else ``cockpit``."""
    user = _current_user(cp)
    return user["username"] if user else COCKPIT_ACTOR


def _authorize(project: str, permission: Permission = Permission.TRACE_READ) -> str:
    """Resolve the project and check the signed-in user may use it (§13.1, §13.2).

    Every handler starts here. A project id without a ``projects`` row belongs
    to the default workspace, which is where ``_ensure_project`` registers it;
    writing to one therefore also needs ``project:create``.
    """
    project = project or DEFAULT_PROJECT
    with _open_control_plane() as cp:
        user = _current_user(cp)
        if user is None:
            return project
        needed = [permission]
        try:
            workspace_id = cp.get_project(project)["workspace_id"]
        except KeyError:
            default = cp.get_workspace_by_slug(DEFAULT_WORKSPACE_SLUG)
            workspace_id = default["id"] if default else None
            if permission is not Permission.TRACE_READ:
                needed.append(Permission.PROJECT_CREATE)
    if workspace_id != user["workspace_id"]:
        raise CockpitAuthError(f"Project {project} is not in your workspace.")
    for p in needed:
        if not can(cast(Role, user["role"]), p):
            raise CockpitAuthError(f"Role {user['role']} lacks permission {p.value}.")
    return project


# ---- read handlers (api_name="cockpit.read.*") ---------------------------


def cockpit_recent_traces(project: str, limit: int = 20) -> list[dict[str, Any]]:
    """Most-recent N traces for the project, list_traces shape."""
    project = _authorize(project)
    with _open_backend() as backend:
        return backend.list_traces(project, limit=limit)


def cockpit_quick_stats(project: str) -> dict[str, Any]:
    """Home tab quick-stats card payload."""
    project = _authorize(project)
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
    project = _authorize(project)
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


def _trace_dicts(observations: list[Observation]) -> list[dict[str, Any]]:
    """The observations as shown, with offloaded bodies up to the §6.6 cap."""
    shown: list[dict[str, Any]] = []
    for obs in read_back(observations):
        d = _obs_to_dict(obs)
        for field in ("input", "output"):
            note = d.pop(f"{field}_note", None)
            if note == BODY_CUT:
                note += f" Download the whole {field} from the list above the span tree."
            if note:
                d[field] = f"{d[field] or ''}\n[{note}]"
        shown.append(d)
    return shown


def _whole_body(obs: Observation, field: str) -> str:
    """The complete body, for a copy that must not be shorter than the original."""
    text, ref = getattr(obs, field), getattr(obs, f"{field}_ref")
    if text or not ref:
        return text or ""
    try:
        return read_body(ref)
    except BODY_READ_ERRORS as e:
        raise ValueError(
            f"the {field} of observation {obs.observation_id} is stored outside the "
            "database and cannot be read here"
        ) from e


def _body_links_html(project: str, observations: list[Observation]) -> str:
    """A download link for each offloaded body of a trace (§16 Q-60)."""
    links: list[str] = []
    for obs in observations:
        for field in ("input", "output"):
            if getattr(obs, field) or not getattr(obs, f"{field}_ref"):
                continue
            query = urlencode(
                {
                    "project": project,
                    "trace_id": obs.trace_id,
                    "observation_id": obs.observation_id,
                    "field": field,
                }
            )
            # Relative, so that it also works behind a proxy that adds a path.
            href = html.escape(f"{BODY_ROUTE.lstrip('/')}?{query}")
            links.append(
                f'<li><a href="{href}" download>Download {field}</a> of '
                f"{html.escape(obs.name)} <code>{html.escape(obs.observation_id)}</code></li>"
            )
    if not links:
        return ""
    return (
        "<strong>Large bodies</strong>"
        f'<ul style="max-height:240px;overflow-y:auto">{"".join(links)}</ul>'
    )


def _body_response(params: Mapping[str, str]) -> Response:
    """One offloaded body, whole. The caller names the observation, never a file."""

    def refuse(status: int, message: str) -> Response:
        return PlainTextResponse(message, status, headers=headers)

    headers = {"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"}
    field = params.get("field", "")
    observation_id = params.get("observation_id", "")
    if field not in ("input", "output"):
        return refuse(400, "field must be input or output")
    try:
        project = _authorize(params.get("project", ""))
    except CockpitAuthError as exc:
        return refuse(403 if _request_username() else 401, str(exc))
    with _open_backend() as backend:
        observations = backend.get_trace(project, params.get("trace_id", ""))
    obs = next((o for o in observations if o.observation_id == observation_id), None)
    ref = None if obs is None or getattr(obs, field) else getattr(obs, f"{field}_ref")
    if not ref:
        return refuse(404, "no such large body")
    try:
        size, chunks = stream_body(ref)
    except BODY_READ_ERRORS:
        return refuse(404, f"this {field} is not in the database and cannot be read here")
    if size is not None:  # makes the browser notice a download that breaks off
        headers["Content-Length"] = str(size)
    name = re.sub(r"[^A-Za-z0-9_-]", "_", observation_id)[:64]
    headers["Content-Disposition"] = f'attachment; filename="{name}.{field}.txt"'
    return StreamingResponse(chunks, media_type="text/plain", headers=headers)


async def _download_body(request: Request) -> Response:
    """Serve :data:`BODY_ROUTE` to whoever is signed in to Gradio."""
    app = request.app
    username = None
    for cookie in ("access-token", "access-token-unsecure"):
        username = username or app.tokens.get(request.cookies.get(f"{cookie}-{app.cookie_id}"))
    # _authorize reads the user from here, as in every Gradio handler. The
    # context, and so this value, is this HTTP request's own.
    LocalContext.request.set(gr.Request(request=request, username=username))
    # Storage and files would block the event loop.
    return await asyncio.to_thread(_body_response, request.query_params)


def app_kwargs() -> dict[str, Any]:
    """``app_kwargs=`` for ``demo.launch()``: the routes beside Gradio's own."""
    return {"routes": [Route(BODY_ROUTE, _download_body, methods=["GET"])]}


def cockpit_trace_detail(project: str, trace_id: str) -> dict[str, Any]:
    """Trace detail payload: span tree + chat messages + scores + edges."""
    project = _authorize(project)
    if not trace_id:
        return _empty_trace_payload()
    with _open_backend() as backend:
        observations = backend.get_trace(project, trace_id)
        scores = backend.get_scores(project, trace_id)
        edges = backend.get_causal_edges(project, trace_id)
    obs_dicts = _trace_dicts(observations)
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
        "bodies_html": _body_links_html(project, observations),
    }


def cockpit_rerun_attribution(project: str, trace_id: str) -> str:
    """"Re-run causal attribution" from Trace detail (§10.2 tab 3, §16 Q-31).

    Runs the pipeline whatever the trace's status, and replaces the stored
    edges of the stages that ran. Needs the ``member`` role, like an eval run:
    both may call the judge model. Returns what happened, as Markdown.
    """
    project = _authorize(project, Permission.EVAL_RUN)
    trace_id = (trace_id or "").strip()
    if not trace_id:
        raise ValueError("trace_id is required")
    with _open_backend() as backend:
        if not backend.get_trace(project, trace_id):
            raise ValueError(f"trace not found: {trace_id}")
        result = attribute_failure(
            backend, project_id=project, trace_id=trace_id, config=CONFIG, force=True
        )
    with _open_control_plane() as cp:
        pid = _ensure_project(cp, project)
        cp.record_audit(
            workspace_id=cp.get_project(pid)["workspace_id"],
            actor=_actor(cp),
            action="rerun_causal_attribution",
            target=f"{pid}/{trace_id}",
            details=json.dumps({"edges": len(result.edges)}),
        )
    judge = (
        "The LLM judge did not run (no usable provider, or its call failed; see "
        "the log), so earlier judge hypotheses are kept."
        if result.skipped_judge
        else f"{result.judge_edge_count} judge hypotheses."
    )
    return (
        f"Attribution re-run: {result.static_edge_count} static edges, "
        f"{result.stage2_flipped} replay-verified. {judge}"
    )


def cockpit_live_tail(project: str) -> str:
    """Live tail tab HTML — last 20 traces, status pills."""
    project = _authorize(project)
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
    """Give ``project`` a control-plane row; returns its id.

    The Home/Traces tabs accept any string as a project label and pass it
    straight to the backend (events store the project_id as a free string).
    The Week-6 control-plane tabs (Datasets/Prompts/Annotations) need a real
    ``projects`` row because the DDL enforces the foreign key.
    """
    cp.ensure_project(project)
    return project


# ---- Week 6 tab handlers --------------------------------------------------
# Datasets (§10.2 tab 5)


def cockpit_datasets_list(project: str) -> list[list[Any]]:
    """Rows for the Datasets tab table."""
    project = _authorize(project)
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
    project = _authorize(project, Permission.DATASET_WRITE)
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
            actor=_actor(cp),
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
    project = _authorize(project, Permission.DATASET_WRITE)
    trace_id = (trace_id or "").strip()
    if not trace_id:
        raise ValueError("trace_id is required")
    with _open_backend() as backend:
        observations = backend.get_trace(project, trace_id)
    if not observations:
        raise ValueError(f"trace not found: {trace_id}")
    chosen = _pick_observation(observations, observation_id)
    payload_input = _whole_body(chosen, "input")
    payload_output = _whole_body(chosen, "output")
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
            actor=_actor(cp),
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
    project = _authorize(project)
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
    created_by: str | None = None,
    commit_message: str = "",
) -> dict[str, Any]:
    """Create a new prompt version; optionally move ``label`` to it."""
    project = _authorize(project, Permission.PROMPT_WRITE)
    name = (name or "").strip()
    if not name:
        raise ValueError("prompt name is required")
    if type not in ("text", "chat"):
        raise ValueError("type must be 'text' or 'chat'")
    with _open_control_plane() as cp:
        created_by = created_by or _actor(cp)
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
    project: str, name: str, label: str, version: int, actor: str | None = None
) -> dict[str, Any]:
    """Move ``label`` to ``version``. Records an audit-log entry (§13.5)."""
    project = _authorize(project, Permission.PROMPT_WRITE)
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
            actor=actor or _actor(cp),
            action="set_prompt_label",
            target=f"{project}/{name}/{label}",
            details=json.dumps({"version": int(version)}),
        )
        prompt = cp.get_prompt(project_id=project, name=name, label=label)
    if prompt is None:
        raise ValueError(f"prompt {name!r} has no version {version}")
    return prompt


# Evals (§10.2 tab 7) — launch offline runs; list past runs from scores.


def cockpit_evals_list(project: str) -> list[list[Any]]:
    """Past eval runs grouped from ``scores.eval_run_id``."""
    project = _authorize(project)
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
    "Launch an offline eval run over a dataset below (echo runtime; runs "
    "against a live agent runtime go through `hfao eval run --runtime` or "
    "the MCP `run_eval` tool). Past runs are grouped from the "
    "`scores` table by `eval_run_id`."
)


def cockpit_launch_eval(
    project: str,
    dataset: str,
    evaluators: str | list[str],
    gate: str = "",
) -> dict[str, Any]:
    """Launch an offline eval run (§10.2 tab 7) and return the run dict.

    ``evaluators`` is a list or a comma-separated string; ``gate`` an
    optional §8.2 gate expression (e.g. ``exact_match>=0.9``). The run uses
    the runner's echo runtime. Runs against a live runtime go through
    ``hfao eval run --runtime`` or the MCP ``run_eval`` tool (§16 Q-32).
    Raises ``ValueError`` / ``KeyError`` on bad input.
    """
    from hfao.compute.eval.runner import run_eval

    project = _authorize(project, Permission.EVAL_RUN)
    dataset = (dataset or "").strip()
    if not dataset:
        raise ValueError("dataset is required")
    raw = evaluators.split(",") if isinstance(evaluators, str) else list(evaluators)
    names = [e.strip() for e in raw if e and e.strip()]
    if not names:
        raise ValueError("at least one evaluator is required")
    gate_expr = (gate or "").strip() or None
    with _open_backend() as backend, _open_control_plane() as cp:
        pid = _ensure_project(cp, project)
        run = run_eval(
            project=pid,
            dataset=dataset,
            evaluators=names,
            runtime_url=None,
            backend=backend,
            control=cp,
            gate_expression=gate_expr,
        )
        cp.record_audit(
            workspace_id=cp.get_project(pid)["workspace_id"],
            actor=_actor(cp),
            action="launch_eval",
            target=f"{pid}/{run['id']}",
            details=json.dumps(
                {"dataset": dataset, "evaluators": names, "gate": gate_expr}
            ),
        )
    return run


def format_eval_launch(run: dict[str, Any]) -> str:
    """Markdown summary of a launched run; a failed gate is highlighted."""
    summary = ", ".join(
        f"{html.escape(str(k))}={float(v):.3f}"
        for k, v in sorted(dict(run.get("summary") or {}).items())
        if isinstance(v, int | float)
    )
    head = (
        f"Run `{run['id']}` — status **{html.escape(str(run.get('status')))}**, "
        f"{int(run.get('sample_count') or 0)} sample(s)"
    )
    if summary:
        head += f" — {summary}"
    if run.get("gate_expression"):
        gate = html.escape(str(run["gate_expression"]))
        if run.get("gate_passed") is False:
            head += f"\n\n**❌ GATE FAILED:** `{gate}`"
        else:
            head += f"\n\n✅ Gate passed: `{gate}`"
    return head


# Annotations (§10.2 tab 8)


def cockpit_annotation_queues_list(project: str) -> list[list[Any]]:
    project = _authorize(project)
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
    project = _authorize(project, Permission.ANNOTATION_WRITE)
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
            actor=_actor(cp),
            action="create_annotation_queue",
            target=f"{pid}/{queue['id']}",
            details=json.dumps({"filter_query": filter_query, "schema": schema}),
        )
    return queue


# Monitors (§10.2 tab 9) — backed by hfao.compute.monitor (Week 7).


def cockpit_monitors_list(project: str) -> list[list[Any]]:
    """Rows for the Monitors tab table."""
    project = _authorize(project)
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

    project = _authorize(project, Permission.MONITOR_WRITE)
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
            actor=_actor(cp),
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

    project = _authorize(project)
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
    project = _authorize(project)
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

    project = _authorize(project)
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


def cockpit_unpriced_calls(project: str, window: str = "7d") -> int:
    """Model calls in the window stored without a cost (§16 Q-43)."""
    from datetime import datetime, timezone

    project = _authorize(project)
    now = datetime.now(timezone.utc)
    with _open_backend() as backend:
        return backend.unpriced_calls(
            project,
            date_from=now - _parse_cockpit_window(window),
            date_to=now,
        )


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
        for ws in _visible_workspaces(cp):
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
    permission = _SETTING_PERMISSIONS.get(setting, Permission.SETTINGS_WRITE)
    require_permission(cast(Role, actor_role), permission)
    project = _authorize(project, permission)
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


def _trace_ref_candidates(text: str) -> list[str]:
    """Return the tokens following ``trace`` in ``text`` (stopwords removed)."""
    return [
        m.group(1)
        for m in _TRACE_REF_RE.finditer(text)
        if m.group(1).lower() not in _TRACE_REF_STOPWORDS
    ]


def _looks_like_trace_id(token: str) -> bool:
    """An id-shaped token: contains a digit, hyphen or underscore.

    Plain words ('failed', 'today', 'tree') are ordinary English after
    "trace" far more often than they are trace ids.
    """
    return any(ch.isdigit() or ch in "-_" for ch in token)


def _trace_ref(backend: StorageBackend, project: str, text: str) -> str | None:
    """Return the trace id named by ``trace <id>`` anywhere in ``text``.

    A candidate that exists in the project always wins. Otherwise only an
    id-shaped candidate is treated as a lookup (so a typo'd id still gets
    "No trace ..."); plain words fall through to the keyword intents.
    """
    candidates = _trace_ref_candidates(text)
    for candidate in candidates:
        if backend.get_trace(project, candidate):
            return candidate
    for candidate in candidates:
        if _looks_like_trace_id(candidate):
            return candidate
    return None


def cockpit_ask_hfao(project: str, question: str) -> str:
    """Answer a question about the project's traces from real storage reads.

    A deterministic intent router for v1: every answer is *grounded* in the
    same storage reads the §9.2 read tools use (trace list, trace detail,
    causal edges, cost rollup). A judge-model-driven orchestrator can
    replace this body later without breaking the cockpit API.
    """
    project = _authorize(project)
    text = (question or "").strip()
    if not text:
        return _ASK_HELP
    lower = text.lower()
    try:
        with _open_backend() as backend:
            trace_id = _trace_ref(backend, project, text)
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
        return f"Sorry, that lookup failed: {trace_chat.inline_code(str(exc))}"


def _ask_trace(backend: StorageBackend, project: str, trace_id: str) -> str:
    observations = backend.get_trace(project, trace_id)
    if not observations:
        return f"No trace {trace_chat.inline_code(trace_id)} in **{project}**."
    edges = backend.get_causal_edges(project, trace_id)
    has_err = any(o.status == "error" for o in observations)
    lines = [
        f"Trace {trace_chat.inline_code(trace_id)} in **{project}**: "
        f"{len(observations)} spans, "
        f"status={'error' if has_err else 'ok'}.",
    ]
    if edges:
        lines.append("Causal hypotheses (not verdicts — weigh by confidence):")
        for e in sorted(edges, key=lambda e: e.confidence, reverse=True)[:5]:
            lines.append(
                f"- {e.edge_type} (conf={e.confidence:.2f}, "
                f"method={e.method}, replay={'yes' if e.replay_supported else 'no'}): "
                f"{trace_chat.literal(' '.join(e.evidence.split()))}"
            )
    return "\n".join(lines)


def _ask_failures(backend: StorageBackend, project: str) -> str:
    """List failing traces with whole-trace span counts and cost."""
    rows = backend.list_traces(project, where_sql="status = 'error'", limit=10)
    if not rows:
        return f"No error traces found in **{project}** in the recent window."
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
        name = trace_chat.inline_code(str(model or "∅"))
        lines.append(f"- {name}: ${cost:.4f} · {tokens} tok · {calls} calls")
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
        ref = trace_chat.inline_code(str(tid))
        lines.append(f"- {ref} · {spans} spans · {status} · ${cost:.4f}")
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
        "bodies_html": "",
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


# ---- extra read handlers used by the UI wiring -----------------------------

_STATS_WINDOW_HOURS = 24
_STATS_SCAN_LIMIT = 5000


def _as_utc(value: object) -> datetime | None:
    if not isinstance(value, datetime):
        return None
    return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)


def cockpit_quick_stats_24h(project: str) -> dict[str, Any]:
    """Home tab quick stats over the last 24h (§10.2 tab 1).

    Computed from ``list_traces`` rows (newest first, at most
    ``_STATS_SCAN_LIMIT`` traces) whose latest span falls in the window.
    """
    project = _authorize(project)
    since = datetime.now(timezone.utc) - timedelta(hours=_STATS_WINDOW_HOURS)
    with _open_backend() as backend:
        rows = backend.list_traces(project, limit=_STATS_SCAN_LIMIT)
    recent: list[dict[str, Any]] = []
    for r in rows:
        last = _as_utc(r.get("last_end")) or _as_utc(r.get("first_start"))
        if last is not None and last >= since:
            recent.append(r)
    errors = sum(1 for r in recent if r.get("has_error"))
    return {
        "trace_count": len(recent),
        "span_count": sum(int(r.get("span_count") or 0) for r in recent),
        "error_rate": (errors / len(recent)) if recent else 0.0,
        "total_cost_usd": sum(float(r.get("total_cost_usd") or 0.0) for r in recent),
        "truncated": len(rows) >= _STATS_SCAN_LIMIT,
    }


def _visible_workspaces(cp: ControlPlane) -> list[dict[str, Any]]:
    """Every workspace while login is off, else the signed-in user's own."""
    user = _current_user(cp)
    return [cp.get_workspace(user["workspace_id"])] if user else cp.list_workspaces()


def cockpit_workspaces() -> list[tuple[str, str]]:
    """(label, workspace id) pairs for the Home workspace selector."""
    with _open_control_plane() as cp:
        return [(f"{w['name']} ({w['slug']})", w["id"]) for w in _visible_workspaces(cp)]


def cockpit_workspace_projects(workspace_id: str) -> list[str]:
    """Project ids in a workspace (Home project selector)."""
    if not workspace_id:
        return []
    with _open_control_plane() as cp:
        if workspace_id not in {w["id"] for w in _visible_workspaces(cp)}:
            return []
        return [p["id"] for p in cp.list_projects(workspace_id)]


def cockpit_dataset_items(project: str, dataset_id: str) -> list[list[Any]]:
    """Items table for the selected dataset (§10.2 tab 5)."""
    project = _authorize(project)
    dataset_id = (dataset_id or "").strip()
    if not dataset_id:
        return []
    with _open_control_plane() as cp:
        try:
            cp.get_dataset(project_id=project, dataset_id=dataset_id)
        except KeyError:
            return []
        rows = cp.list_dataset_items(project_id=project, dataset_id=dataset_id)
    return [
        [
            r["id"],
            _clip(r.get("input")),
            _clip(r.get("expected_output")),
            r.get("source_trace_id") or "",
            r.get("source_observation_id") or "",
            r["created_at"],
        ]
        for r in rows
    ]


def cockpit_monitor_alerts(project: str, limit: int = 100) -> list[list[Any]]:
    """Alert history for the Monitors tab (§10.2 tab 9)."""
    project = _authorize(project)
    with _open_control_plane() as cp:
        try:
            cp.get_project(project)
        except KeyError:
            return []
        rows = cp.list_alerts(project_id=project, limit=limit)
    return [
        [
            r["fired_at"],
            r["monitor_id"],
            f"{float(r['actual_value']):.4f}",
            r["operator"],
            f"{float(r['threshold']):.4f}",
            r["message"],
            r.get("delivery_errors") or "[]",
        ]
        for r in rows
    ]


def cockpit_subscriptions(project: str) -> list[list[Any]]:
    """Insight-routing subscriptions (§16 Q-19 (g)), read-only listing."""
    project = _authorize(project)
    with _open_control_plane() as cp:
        try:
            cp.get_project(project)
        except KeyError:
            return []
        rows = cp.list_subscriptions(project_id=project)
    return [
        [
            r["id"],
            r["subscriber_kind"],
            r["subscriber_id"],
            r["match_kind"],
            r["match_signal_name"],
            r["match_min_severity"],
            ", ".join(_json_list(r.get("channels"))),
            "yes" if r.get("enabled") else "no",
        ]
        for r in rows
    ]


def cockpit_cost_chart_html(rows: list[list[Any]], group: str) -> str:
    """Horizontal bar chart (pure HTML/CSS) of cost per group (§10.2 tab 10)."""
    if not rows:
        return '<div class="hfao-cost-chart"><em>No cost rollup rows in this window.</em></div>'
    top = sorted(rows, key=lambda r: float(r[1] or 0.0), reverse=True)[:20]
    peak = max(float(r[1] or 0.0) for r in top) or 1.0
    bars: list[str] = []
    for r in top:
        label = html.escape(str(r[0]) if r[0] not in (None, "") else "∅")
        cost = float(r[1] or 0.0)
        pct = max(1.0, 100.0 * cost / peak)
        bars.append(
            '<div style="display:flex;gap:8px;align-items:center;margin:2px 0">'
            f'<span style="width:180px;overflow:hidden;text-overflow:ellipsis">{label}</span>'
            f'<span style="flex:1"><span style="display:block;height:12px;width:{pct:.1f}%;'
            'background:#6366f1;border-radius:2px"></span></span>'
            f'<span style="width:90px;text-align:right">${cost:.4f}</span></div>'
        )
    title = html.escape(f"Cost by {group}")
    return f'<div class="hfao-cost-chart"><strong>{title}</strong>{"".join(bars)}</div>'


def cockpit_unpriced_notice_html(count: int) -> str:
    """Says how many calls the totals below leave out, if any (§16 Q-43)."""
    if not count:
        return ""
    calls = "1 model call is" if count == 1 else f"{count} model calls are"
    return (
        f'<div class="hfao-unpriced"><strong>{calls} unpriced</strong> in this window: '
        "tokens were recorded but no cost, so the totals leave them out. Prices come "
        "from the JSON file named by <code>HFAO_PRICES_PATH</code> on the ingest "
        "server and apply to new calls only.</div>"
    )


def _clip(value: object, n: int = 200) -> str:
    text = "" if value is None else str(value)
    return text if len(text) <= n else text[: n - 1] + "…"


def _json_list(raw: object) -> list[str]:
    if isinstance(raw, str):
        try:
            decoded: object = json.loads(raw)
        except ValueError:
            return [raw]
        raw = decoded
    if isinstance(raw, list):
        return [str(x) for x in cast("list[object]", raw)]
    return []


# ---- UI -------------------------------------------------------------------

_F = TypeVar("_F", bound=Callable[..., Any])

# Listeners that are not a canonical cockpit.read.* / cockpit.write.*
# endpoint stay out of the Gradio API and MCP export (§10.4).
_PRIVATE: dict[str, Any] = {"api_visibility": "private"}


def _exported(fn: _F, api_name: str, doc: str) -> _F:
    """Name ``fn`` after its §10.4 ``api_name`` so the MCP tool matches it.

    Gradio derives MCP tool names from the Python function name, not the
    ``api_name``; renaming the (private, per-build) closure keeps the two
    in step (``cockpit.read.home`` → tool ``cockpit_read_home``).
    """
    name = api_name.replace(".", "_")
    setattr(fn, "__name__", name)  # noqa: B010 — Callable has no typed __name__ setter
    setattr(fn, "__qualname__", name)  # noqa: B010
    fn.__doc__ = doc
    return fn


def _quiet(fn: Callable[..., Any]) -> Callable[..., Any]:
    """``fn`` for events nobody clicked: leave the page as it is when refused.

    The page opens on the configured project, which may be another workspace's;
    the workspace selector then moves it to one of the user's own.
    """

    def run(*args: Any) -> Any:  # noqa: ANN401 — whatever fn takes and returns
        try:
            return fn(*args)
        except CockpitAuthError:
            return gr.skip()

    return run


class _Loader(NamedTuple):
    """A handler to run on page load (``demo.load``)."""

    fn: Callable[..., Any]
    inputs: list[Any]
    outputs: list[Any]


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

    Theme is supplied at ``launch()`` time per Gradio 6.0 API. Building
    the blocks does no storage or control-plane I/O: every data tab is
    filled by a ``demo.load`` handler when a browser session opens.
    """
    loaders: list[_Loader] = []
    with gr.Blocks(title="HFAO Cockpit") as demo:
        gr.Markdown("# HFAO Observatory")
        with gr.Row():
            workspace = gr.Dropdown(
                choices=[], value=None, label="Workspace", scale=2
            )
            project = gr.Dropdown(
                choices=[DEFAULT_PROJECT],
                value=DEFAULT_PROJECT,
                label="Project",
                allow_custom_value=True,
                scale=2,
            )
            refresh_btn = gr.Button("Refresh", scale=1)
            if IN_SPACE:
                gr.LoginButton(scale=1)

        with gr.Tabs() as tabs:
            with gr.Tab("Home", id="home"):
                loaders.append(_build_home_tab(project, refresh_btn))
            with gr.Tab("Traces", id="traces"):
                traces_table, traces_loader = _build_traces_tab(project, refresh_btn)
                loaders.append(traces_loader)
            with gr.Tab("Trace detail", id="trace_detail"):
                detail = _build_trace_detail_tab(project)
            with gr.Tab("Live tail", id="live_tail"):
                _build_live_tail_tab(project)
            with gr.Tab("Datasets", id="datasets"):
                loaders.extend(_build_datasets_tab(project, refresh_btn))
            with gr.Tab("Prompts", id="prompts"):
                loaders.append(_build_prompts_tab(project, refresh_btn))
            with gr.Tab("Evals", id="evals"):
                loaders.append(_build_evals_tab(project, refresh_btn))
            with gr.Tab("Annotations", id="annotations"):
                loaders.append(_build_annotations_tab(project, refresh_btn))
            with gr.Tab("Monitors", id="monitors"):
                loaders.extend(_build_monitors_tab(project, refresh_btn))
            with gr.Tab("Costs", id="costs"):
                loaders.append(_build_costs_tab(project, refresh_btn))
            with gr.Tab("Insights", id="insights"):
                loaders.append(_build_insights_tab(project, refresh_btn))
            with gr.Tab("Settings", id="settings"):
                loaders.extend(_build_settings_tab(project, refresh_btn))
            with gr.Tab("Ask HFAO", id="ask_hfao"):
                _build_ask_hfao_tab(project)

        # Home: workspace + project selector (§10.2 tab 1).
        def _load_workspaces() -> Any:  # noqa: ANN401 — gr.update payload
            choices = cockpit_workspaces()
            return gr.update(choices=choices, value=choices[0][1] if choices else None)

        def _workspace_projects(ws: str, current: str) -> Any:  # noqa: ANN401
            projects = cockpit_workspace_projects(ws)
            if not projects:
                return gr.update()
            value = current if current in projects else projects[0]
            return gr.update(choices=projects, value=value)

        demo.load(_load_workspaces, outputs=[workspace], **_PRIVATE)
        workspace.change(
            _workspace_projects, inputs=[workspace, project], outputs=[project], **_PRIVATE
        )

        # Traces row-click opens Trace detail (§10.2 tab 2).
        def _open_selected(p: str, evt: gr.SelectData) -> tuple[Any, ...]:
            row = cast("list[Any] | None", evt.row_value)
            tid = str(row[0]) if row else ""
            return (tid, *detail.load(p, tid), gr.Tabs(selected="trace_detail"))

        traces_table.select(
            _open_selected,
            inputs=[project],
            outputs=[detail.trace_id_box, *detail.outputs, tabs],
            **_PRIVATE,
        )

        for loader in loaders:
            demo.load(_quiet(loader.fn), inputs=loader.inputs, outputs=loader.outputs, **_PRIVATE)

    return demo


def _build_home_tab(project: gr.Dropdown, refresh_btn: gr.Button) -> _Loader:
    with gr.Row():
        traces_card = gr.Number(label="Traces (24h)", value=0, interactive=False)
        spans_card = gr.Number(label="Spans (24h)", value=0, interactive=False)
        error_rate_card = gr.Number(
            label="Error rate (24h)", value=0.0, precision=3, interactive=False
        )
        cost_card = gr.Number(
            label="Total cost USD (24h)", value=0.0, precision=4, interactive=False
        )
    recent_html = gr.HTML(label="Recent activity")
    outputs = [traces_card, spans_card, error_rate_card, cost_card, recent_html]

    def _home_payload(p: str) -> tuple[int, int, float, float, str]:
        stats = cockpit_quick_stats_24h(p)
        traces = cockpit_recent_traces(p, limit=20)
        return (
            stats["trace_count"],
            stats["span_count"],
            stats["error_rate"],
            stats["total_cost_usd"],
            live_tail.render(traces, max_rows=20),
        )

    fn = _exported(
        _home_payload,
        "cockpit.read.home",
        "Home tab: 24h trace/span counts, error rate, cost and recent activity.",
    )
    project.change(fn, inputs=[project], outputs=outputs, api_name="cockpit.read.home")
    refresh_btn.click(fn, inputs=[project], outputs=outputs, **_PRIVATE)
    return _Loader(fn, [project], outputs)


def _build_traces_tab(
    project: gr.Dropdown, refresh_btn: gr.Button
) -> tuple[gr.Dataframe, _Loader]:
    with gr.Row():
        with gr.Column(scale=3):
            where_box = gr.Textbox(
                label="WHERE filter (SQL fragment over span columns)",
                value="1=1",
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
    gr.Markdown("_Click a row to open it in **Trace detail**._")
    table = gr.Dataframe(
        headers=_TRACES_HEADERS,
        wrap=False,
        interactive=False,
    )
    inputs = [project, where_box, limit]

    def _load(p: str, w: str, n: float) -> list[list[Any]]:
        try:
            return cockpit_traces_table(p, w or "1=1", limit=int(n))
        except CockpitAuthError:
            raise
        except PermissionError as exc:
            raise gr.Error(f"Filter rejected: {exc}") from exc
        except Exception as exc:  # noqa: BLE001 — surface engine errors to the user
            raise gr.Error(f"Filter failed: {exc}") from exc

    fn = _exported(
        _load,
        "cockpit.read.traces",
        "Traces tab: trace summaries for a project, filtered by a SQL WHERE "
        "fragment over span columns (≤ 5000 rows).",
    )
    where_box.submit(fn, inputs=inputs, outputs=[table], api_name="cockpit.read.traces")
    project.change(fn, inputs=inputs, outputs=[table], **_PRIVATE)
    refresh_btn.click(fn, inputs=inputs, outputs=[table], **_PRIVATE)
    limit.release(fn, inputs=inputs, outputs=[table], **_PRIVATE)
    return table, _Loader(fn, inputs, [table])


class _TraceDetail(NamedTuple):
    trace_id_box: gr.Textbox
    outputs: list[Any]
    load: Callable[[str, str], tuple[Any, ...]]


def _build_trace_detail_tab(project: gr.Dropdown) -> _TraceDetail:
    with gr.Row():
        trace_id_box = gr.Textbox(
            label="Trace ID",
            placeholder="click a row in the Traces tab, or paste a trace_id",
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
        rerun_btn = gr.Button("Re-run causal attribution")
        rerun_msg = gr.Markdown()
    with gr.Accordion("Add to dataset", open=False):
        with gr.Row():
            dataset_box = gr.Textbox(label="Dataset id (ds_…)", scale=2)
            obs_box = gr.Textbox(
                label="Observation id (optional; default: root span)", scale=2
            )
            add_btn = gr.Button("Add to dataset", scale=1)
        add_msg = gr.Markdown()
    outputs: list[Any] = [tree_html, chat, summary, scores_table, edges_table]

    def _load(p: str, tid: str) -> tuple[str, list[trace_chat.ChatTurn], str, list[Any], list[Any]]:
        payload = cockpit_trace_detail(p, (tid or "").strip())
        return (
            payload["bodies_html"] + payload["tree_html"],
            payload["chat_messages"],
            payload["summary"],
            payload["scores_table"],
            payload["edges_table"],
        )

    def _rerun(p: str, tid: str) -> str:
        try:
            return cockpit_rerun_attribution(p, tid)
        except ValueError as exc:
            return f"⚠ {exc}"

    def _add(p: str, ds: str, tid: str, oid: str) -> str:
        try:
            item = cockpit_add_dataset_item_from_trace(
                p, (ds or "").strip(), tid, (oid or "").strip() or None
            )
        except (ValueError, KeyError) as exc:
            return f"⚠ {exc}"
        return f"Added item `{item['id']}` to dataset `{ds.strip()}`."

    fn = _exported(
        _load,
        "cockpit.read.trace_detail",
        "Trace detail: span tree HTML (after download links for large bodies, if "
        "any), trace-as-chat messages, summary, scores and causal edges "
        "(hypotheses unless replay-verified) for one trace.",
    )
    load_btn.click(
        fn,
        inputs=[project, trace_id_box],
        outputs=outputs,
        api_name="cockpit.read.trace_detail",
    )
    trace_id_box.submit(fn, inputs=[project, trace_id_box], outputs=outputs, **_PRIVATE)
    rerun_btn.click(
        _exported(
            _rerun,
            "cockpit.write.rerun_attribution",
            "Re-run causal attribution on one trace, replacing the edges of the "
            "stages that ran. May call the configured judge model. Edges are "
            "hypotheses unless replay-verified.",
        ),
        inputs=[project, trace_id_box],
        outputs=[rerun_msg],
        api_name="cockpit.write.rerun_attribution",
    ).then(fn, inputs=[project, trace_id_box], outputs=outputs, **_PRIVATE)
    add_btn.click(
        _exported(
            _add,
            "cockpit.write.add_dataset_item_from_trace",
            "Add an observation of a trace (default: its root span) to a dataset.",
        ),
        inputs=[project, dataset_box, trace_id_box, obs_box],
        outputs=[add_msg],
        api_name="cockpit.write.add_dataset_item_from_trace",
    )
    return _TraceDetail(trace_id_box, outputs, fn)


def _build_live_tail_tab(project: gr.Dropdown) -> None:
    panel = gr.HTML(live_tail.render([]))
    timer = gr.Timer(value=1.0)

    def _tick(p: str) -> str:
        return cockpit_live_tail(p)

    fn = _exported(_tick, "cockpit.read.live_tail", "Live tail: latest 20 traces as HTML.")
    timer.tick(_quiet(fn), inputs=[project], outputs=[panel], **_PRIVATE)
    project.change(fn, inputs=[project], outputs=[panel], api_name="cockpit.read.live_tail")


# ---- Week 6 tabs ----------------------------------------------------------


_DATASETS_HEADERS = ["id", "name", "description", "created_at"]
_DATASET_ITEMS_HEADERS = [
    "id",
    "input",
    "expected_output",
    "source_trace_id",
    "source_observation_id",
    "created_at",
]


def _build_datasets_tab(project: gr.Dropdown, refresh_btn: gr.Button) -> list[_Loader]:
    with gr.Row():
        new_name = gr.Textbox(label="New dataset name", scale=2)
        new_desc = gr.Textbox(label="Description (optional)", scale=3)
        create_btn = gr.Button("Create dataset", variant="primary", scale=1)
    create_msg = gr.Markdown()
    table = gr.Dataframe(headers=_DATASETS_HEADERS, interactive=False)
    with gr.Row():
        items_ds = gr.Textbox(
            label="Dataset id (click a dataset row to show its items)", scale=3
        )
        items_btn = gr.Button("Show items", scale=1)
    items_table = gr.Dataframe(headers=_DATASET_ITEMS_HEADERS, interactive=False, wrap=True)

    def _list(p: str) -> list[list[Any]]:
        return cockpit_datasets_list(p)

    def _create(p: str, name: str, desc: str) -> tuple[str, list[list[Any]]]:
        try:
            ds = cockpit_create_dataset(p, name, desc)
            return f"Created dataset `{ds['id']}` ({ds['name']}).", cockpit_datasets_list(p)
        except (ValueError, KeyError) as exc:
            return f"⚠ {exc}", cockpit_datasets_list(p)

    def _items(p: str, ds: str) -> list[list[Any]]:
        return cockpit_dataset_items(p, ds)

    def _select_dataset(p: str, evt: gr.SelectData) -> tuple[str, list[list[Any]]]:
        row = cast("list[Any] | None", evt.row_value)
        ds = str(row[0]) if row else ""
        return ds, cockpit_dataset_items(p, ds)

    list_fn = _exported(_list, "cockpit.read.datasets", "Datasets in a project.")
    project.change(list_fn, inputs=[project], outputs=[table], api_name="cockpit.read.datasets")
    refresh_btn.click(list_fn, inputs=[project], outputs=[table], **_PRIVATE)
    create_btn.click(
        _exported(_create, "cockpit.write.create_dataset", "Create a dataset."),
        inputs=[project, new_name, new_desc],
        outputs=[create_msg, table],
        api_name="cockpit.write.create_dataset",
    )
    items_btn.click(
        _exported(_items, "cockpit.read.dataset_items", "Items of one dataset."),
        inputs=[project, items_ds],
        outputs=[items_table],
        api_name="cockpit.read.dataset_items",
    )
    table.select(
        _select_dataset, inputs=[project], outputs=[items_ds, items_table], **_PRIVATE
    )
    return [_Loader(list_fn, [project], [table])]


_PROMPTS_HEADERS = ["name", "latest_version", "type", "created_by", "created_at"]


def _build_prompts_tab(project: gr.Dropdown, refresh_btn: gr.Button) -> _Loader:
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

    list_fn = _exported(_list, "cockpit.read.prompts", "Latest version of every prompt.")
    project.change(list_fn, inputs=[project], outputs=[table], api_name="cockpit.read.prompts")
    refresh_btn.click(list_fn, inputs=[project], outputs=[table], **_PRIVATE)
    create_btn.click(
        _exported(_create, "cockpit.write.create_prompt", "Create a prompt version."),
        inputs=[project, name_box, type_dd, content_box, label_box, commit_box],
        outputs=[create_msg, table],
        api_name="cockpit.write.create_prompt",
    )
    move_btn.click(
        _exported(
            _move, "cockpit.write.move_prompt_label", "Move a prompt label to a version."
        ),
        inputs=[project, move_name, move_label, move_version],
        outputs=[move_msg, table],
        api_name="cockpit.write.move_prompt_label",
    )
    return _Loader(list_fn, [project], [table])


_EVALS_HEADERS = ["eval_run_id", "score_count", "mean_value", "started_at", "finished_at"]


def _build_evals_tab(project: gr.Dropdown, refresh_btn: gr.Button) -> _Loader:
    gr.Markdown(EVALS_DEFER_NOTICE)
    with gr.Row():
        dataset_box = gr.Textbox(label="Dataset (id or name)", scale=2)
        evaluators_box = gr.Textbox(
            label="Evaluators (comma-separated)", value="exact_match", scale=2
        )
        gate_box = gr.Textbox(label="Gate (optional)", placeholder="exact_match>=0.9", scale=2)
        launch_btn = gr.Button("Launch eval", variant="primary", scale=1)
    launch_msg = gr.Markdown()
    table = gr.Dataframe(headers=_EVALS_HEADERS, interactive=False)

    def _list(p: str) -> list[list[Any]]:
        return cockpit_evals_list(p)

    def _launch(p: str, d: str, e: str, g: str) -> tuple[str, list[list[Any]]]:
        try:
            run = cockpit_launch_eval(p, d, e, g)
            return format_eval_launch(run), cockpit_evals_list(p)
        except (ValueError, KeyError) as exc:
            return f"⚠ {html.escape(str(exc))}", cockpit_evals_list(p)

    list_fn = _exported(_list, "cockpit.read.evals", "Past eval runs from the scores table.")
    project.change(list_fn, inputs=[project], outputs=[table], api_name="cockpit.read.evals")
    refresh_btn.click(list_fn, inputs=[project], outputs=[table], **_PRIVATE)
    launch_btn.click(
        _exported(_launch, "cockpit.write.launch_eval", "Launch an offline eval run."),
        inputs=[project, dataset_box, evaluators_box, gate_box],
        outputs=[launch_msg, table],
        api_name="cockpit.write.launch_eval",
    )
    return _Loader(list_fn, [project], [table])


_ANNOTATIONS_HEADERS = ["id", "name", "filter_query", "created_at"]


def _build_annotations_tab(project: gr.Dropdown, refresh_btn: gr.Button) -> _Loader:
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

    list_fn = _exported(_list, "cockpit.read.annotation_queues", "Annotation queues.")
    project.change(
        list_fn, inputs=[project], outputs=[table], api_name="cockpit.read.annotation_queues"
    )
    refresh_btn.click(list_fn, inputs=[project], outputs=[table], **_PRIVATE)
    create_btn.click(
        _exported(
            _create, "cockpit.write.create_annotation_queue", "Create an annotation queue."
        ),
        inputs=[project, name_box, filter_box, schema_box],
        outputs=[create_msg, table],
        api_name="cockpit.write.create_annotation_queue",
    )
    return _Loader(list_fn, [project], [table])


_MONITORS_HEADERS = ["id", "name", "window", "threshold", "enabled"]
_ALERTS_HEADERS = [
    "fired_at",
    "monitor_id",
    "actual_value",
    "operator",
    "threshold",
    "message",
    "delivery_errors",
]


def _build_monitors_tab(project: gr.Dropdown, refresh_btn: gr.Button) -> list[_Loader]:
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
    gr.Markdown("### Alert history")
    alerts_table = gr.Dataframe(headers=_ALERTS_HEADERS, interactive=False, wrap=True)

    def _list(p: str) -> list[list[Any]]:
        return cockpit_monitors_list(p)

    def _alerts(p: str) -> list[list[Any]]:
        return cockpit_monitor_alerts(p)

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

    list_fn = _exported(_list, "cockpit.read.monitors", "Configured monitors.")
    alerts_fn = _exported(_alerts, "cockpit.read.monitor_alerts", "Monitor alert history.")
    project.change(list_fn, inputs=[project], outputs=[table], api_name="cockpit.read.monitors")
    project.change(
        alerts_fn,
        inputs=[project],
        outputs=[alerts_table],
        api_name="cockpit.read.monitor_alerts",
    )
    refresh_btn.click(list_fn, inputs=[project], outputs=[table], **_PRIVATE)
    refresh_btn.click(alerts_fn, inputs=[project], outputs=[alerts_table], **_PRIVATE)
    preview_btn.click(
        _exported(_preview, "cockpit.read.monitor_preview", "NL → SQL monitor preview."),
        inputs=[nl_box, window_box],
        outputs=[preview],
        api_name="cockpit.read.monitor_preview",
    )
    create_btn.click(
        _exported(_create, "cockpit.write.create_monitor", "Create a monitor (§8.4)."),
        inputs=[
            project, name_box, nl_box, threshold_box, operator_dd, window_box,
            channels_box,
        ],
        outputs=[create_msg, table],
        api_name="cockpit.write.create_monitor",
    )
    return [
        _Loader(list_fn, [project], [table]),
        _Loader(alerts_fn, [project], [alerts_table]),
    ]


_COSTS_HEADERS_TAIL = ["total_cost_usd", "total_tokens", "call_count"]


def _build_insights_tab(project: gr.Dropdown, refresh_btn: gr.Button) -> _Loader:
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
    inputs = [project, since_box, sev_dd]

    def _list(p: str, since: str, sev: str) -> list[list[Any]]:
        return cockpit_insights_list(p, since=since, min_severity=sev)

    def _detail(p: str, iid: str) -> dict[str, Any]:
        return cockpit_insight_detail(p, iid.strip())

    list_fn = _exported(_list, "cockpit.read.insights", "Anomaly insights (§16 Q-18).")
    project.change(list_fn, inputs=inputs, outputs=[table], api_name="cockpit.read.insights")
    refresh_btn.click(list_fn, inputs=inputs, outputs=[table], **_PRIVATE)
    since_box.submit(list_fn, inputs=inputs, outputs=[table], **_PRIVATE)
    sev_dd.change(list_fn, inputs=inputs, outputs=[table], **_PRIVATE)
    inspect_btn.click(
        _exported(_detail, "cockpit.read.insight_detail", "One insight, fully expanded."),
        inputs=[project, iid_box],
        outputs=[detail],
        api_name="cockpit.read.insight_detail",
    )
    return _Loader(list_fn, inputs, [table])


def _build_costs_tab(project: gr.Dropdown, refresh_btn: gr.Button) -> _Loader:
    with gr.Row():
        group_dd = gr.Dropdown(
            choices=["model", "user_id", "agent_id", "prompt_name", "date"],
            value="model",
            label="Group by",
            scale=2,
        )
        window_box = gr.Textbox(label="Window", value="7d", scale=1)
    chart = gr.HTML()
    table = gr.Dataframe(headers=["model", *_COSTS_HEADERS_TAIL], interactive=False)
    inputs = [project, group_dd, window_box]
    outputs = [table, chart]

    def _rollup(p: str, group: str, window: str) -> tuple[dict[str, Any], str]:
        try:
            rows = cockpit_cost_rollup(p, [group], window)
            unpriced = cockpit_unpriced_calls(p, window)
        except CockpitAuthError:
            raise
        except (ValueError, KeyError) as exc:
            raise gr.Error(str(exc)) from exc
        return (
            {"headers": [group, *_COSTS_HEADERS_TAIL], "data": rows},
            cockpit_unpriced_notice_html(unpriced) + cockpit_cost_chart_html(rows, group),
        )

    fn = _exported(
        _rollup, "cockpit.read.costs", "Cost rollup pivot + chart grouped by one dimension."
    )
    project.change(fn, inputs=inputs, outputs=outputs, api_name="cockpit.read.costs")
    refresh_btn.click(fn, inputs=inputs, outputs=outputs, **_PRIVATE)
    group_dd.change(fn, inputs=inputs, outputs=outputs, **_PRIVATE)
    window_box.submit(fn, inputs=inputs, outputs=outputs, **_PRIVATE)
    return _Loader(fn, inputs, outputs)


_SUBSCRIPTIONS_HEADERS = [
    "id",
    "subscriber_kind",
    "subscriber_id",
    "match_kind",
    "match_signal_name",
    "min_severity",
    "channels",
    "enabled",
]


def _build_settings_tab(project: gr.Dropdown, refresh_btn: gr.Button) -> list[_Loader]:
    settings_md = gr.Markdown()
    keys_table = gr.Dataframe(
        headers=["id", "prefix", "role", "name", "created_at", "revoked"],
        interactive=False,
    )
    gr.Markdown("### Subscriptions (insight routing, §16 Q-19)")
    subs_table = gr.Dataframe(headers=_SUBSCRIPTIONS_HEADERS, interactive=False)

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
            lines.append("_No API keys issued yet. Issue one from Python: see `docs/mcp.md`._")
        return "\n".join(lines), rows

    def _subs(p: str) -> list[list[Any]]:
        return cockpit_subscriptions(p)

    render_fn = _exported(
        _render, "cockpit.read.settings", "Effective configuration and API key metadata."
    )
    subs_fn = _exported(
        _subs, "cockpit.read.subscriptions", "Insight-routing subscriptions (§16 Q-19)."
    )
    refresh_btn.click(
        render_fn, outputs=[settings_md, keys_table], api_name="cockpit.read.settings"
    )
    project.change(
        subs_fn, inputs=[project], outputs=[subs_table], api_name="cockpit.read.subscriptions"
    )
    refresh_btn.click(subs_fn, inputs=[project], outputs=[subs_table], **_PRIVATE)
    return [
        _Loader(render_fn, [], [settings_md, keys_table]),
        _Loader(subs_fn, [project], [subs_table]),
    ]


def _build_ask_hfao_tab(project: gr.Dropdown) -> None:
    gr.Markdown(
        "Ask grounded questions about your traces. v1 answers deterministically "
        "from the same storage reads the §9 MCP read tools use — try "
        "`recent traces`, `failures`, `cost`, or `trace <id>`."
    )
    chatbot = gr.Chatbot(height=420)
    msg = gr.Textbox(label="Ask HFAO", placeholder="failures · cost · trace <id>")

    def _respond(
        message: str, history: list[dict[str, Any]] | None, p: str
    ) -> tuple[str, list[dict[str, Any]]]:
        return "", ask_hfao_history(p, message, history)

    msg.submit(
        _exported(
            _respond,
            "cockpit.read.ask_hfao",
            "Ask HFAO: grounded answers about recent traces, failures, cost or one trace.",
        ),
        inputs=[msg, chatbot, project],
        outputs=[msg, chatbot],
        api_name="cockpit.read.ask_hfao",
    )


demo = build_blocks()


if __name__ == "__main__":
    theme = gr.themes.Soft(primary_hue="indigo", secondary_hue="violet")  # pyright: ignore[reportPrivateImportUsage] — gradio re-exports themes lazily
    demo.launch(
        mcp_server=True,
        server_name=None if IN_SPACE else "127.0.0.1",
        server_port=7860,
        # Else GRADIO_SHARE could open a public tunnel; `hfao up --share`
        # does so only once a login exists (§16 Q-49).
        share=False,
        theme=theme,
        auth=launch_auth(),
        app_kwargs=app_kwargs(),
    )
