"""HFAO Cockpit — span tree component.

SPEC §10.3. Wraps ``gr.HTML`` with scoped CSS that renders a hierarchical
span tree from a JSON list of canonical :class:`Observation` rows. The
tree is collapsible (native ``<details>``/``<summary>``, no JS, so it
works in the HF Space iframe sandbox), status-coloured, and rendered
server-side.

Public surface:

- :func:`render` — turns a list of observation dicts into the HTML
  payload the ``Trace detail`` tab plugs into ``gr.HTML``.

The function is pure (no side effects, no IO) so it can be exercised
directly from acceptance tests without spinning up Gradio.
"""

from __future__ import annotations

import html
from typing import Any

# Status badge style keyed by canonical Observation.status (§4.1).
_STATUS_STYLE: dict[str, str] = {
    "ok": "background:#0f5132;color:#d1e7dd",
    "error": "background:#842029;color:#f8d7da",
    "unset": "background:#41464b;color:#cfd1d4",
}

# Observation.type → emoji + colour for quick visual scan.
_TYPE_BADGE: dict[str, tuple[str, str]] = {
    "AGENT": ("◆", "#a78bfa"),
    "GENERATION": ("✨", "#60a5fa"),
    "TOOL": ("⚒", "#f59e0b"),
    "RETRIEVAL": ("⌕", "#34d399"),
    "EMBEDDING": ("∴", "#22d3ee"),
    "EVAL": ("✓", "#facc15"),
    "GUARDRAIL": ("⛨", "#f87171"),
    "HANDOFF": ("→", "#fb7185"),
    "SPAN": ("·", "#94a3b8"),
    "EVENT": ("○", "#94a3b8"),
}


_MAX_INDENT_DEPTH = 40


def render(observations: list[dict[str, Any]]) -> str:
    """Return an HTML fragment rendering the span tree.

    ``observations`` is the JSON-shape list of canonical Observation
    rows (the same shape ``StorageBackend.get_trace`` returns once
    msgspec-decoded). Empty input renders an empty-state message.

    Every observation is rendered exactly once, whatever the parent ids
    say: a span whose parent is missing from the trace, or points at
    itself, is a root, and spans only reachable through a parent cycle
    are rendered as extra roots. The walk is iterative, so arbitrarily
    deep chains cannot exhaust the recursion limit. Nodes with children
    are wrapped in ``<details open>`` for expand/collapse without JS.
    """
    if not observations:
        return _empty_state()
    ids = {str(o.get("observation_id")) for o in observations}
    children_of: dict[str, list[dict[str, Any]]] = {}
    roots: list[dict[str, Any]] = []
    for obs in observations:
        obs_id = str(obs.get("observation_id"))
        parent = obs.get("parent_observation_id")
        parent_id = str(parent) if parent else None
        if parent_id is None or parent_id not in ids or parent_id == obs_id:
            roots.append(obs)
        else:
            children_of.setdefault(parent_id, []).append(obs)
    # Stable sort: oldest first within each parent.
    for siblings in children_of.values():
        siblings.sort(key=_start_key)
    roots.sort(key=_start_key)
    if not roots:
        # Every span sits on a parent cycle; start from the oldest.
        roots = sorted(observations, key=_start_key)[:1]

    out: list[str] = []
    visited: set[str] = set()
    for root in roots:
        _render_subtree(root, children_of, visited, out)
    # Anything left is only reachable through a cycle: render it too.
    for obs in sorted(observations, key=_start_key):
        if str(obs.get("observation_id")) not in visited:
            _render_subtree(obs, children_of, visited, out)
    return f"""<div class="hfao-span-tree">{_styles()}{"".join(out)}</div>"""


def _start_key(obs: dict[str, Any]) -> str:
    return str(obs.get("start_time", ""))


def _render_subtree(
    root: dict[str, Any],
    children_of: dict[str, list[dict[str, Any]]],
    visited: set[str],
    out: list[str],
) -> None:
    """Depth-first, iterative render of ``root`` and its unvisited descendants."""
    # Stack items are either ("open", obs, depth) or ("close", None, 0).
    stack: list[tuple[str, dict[str, Any] | None, int]] = [("open", root, 0)]
    while stack:
        action, obs, depth = stack.pop()
        if action == "close" or obs is None:
            out.append("</details>")
            continue
        obs_id = str(obs.get("observation_id"))
        if obs_id in visited:
            continue
        visited.add(obs_id)
        children = [
            c for c in children_of.get(obs_id, [])
            if str(c.get("observation_id")) not in visited
        ]
        row = _row(obs, depth=depth, has_kids=bool(children))
        if not children:
            out.append(row)
            continue
        out.append(f'<details class="hfao-node" open><summary>{row}</summary>')
        stack.append(("close", None, 0))
        for child in reversed(children):
            stack.append(("open", child, depth + 1))


def _row(obs: dict[str, Any], *, depth: int, has_kids: bool) -> str:
    name = html.escape(str(obs.get("name", "")))
    obs_type = str(obs.get("type", "SPAN"))
    badge_char, badge_color = _TYPE_BADGE.get(obs_type, _TYPE_BADGE["SPAN"])
    status = str(obs.get("status", "unset"))
    status_style = _STATUS_STYLE.get(status, _STATUS_STYLE["unset"])
    duration_ms = obs.get("duration_ms")
    duration_part = (
        f'<span class="hfao-dur">{int(duration_ms)} ms</span>' if duration_ms else ""
    )
    model_part = (
        f'<span class="hfao-model">{html.escape(str(obs["model"]))}</span>'
        if obs.get("model")
        else ""
    )
    chevron = "▾" if has_kids else "·"
    indent_px = min(depth, _MAX_INDENT_DEPTH) * 18
    return (
        f'<div class="hfao-row" style="padding-left:{indent_px}px">'
        f'<span class="hfao-chevron">{chevron}</span>'
        f'<span class="hfao-type" style="color:{badge_color}">'
        f"{badge_char} {html.escape(obs_type)}</span>"
        f'<span class="hfao-name">{name}</span>'
        f'<span class="hfao-status" style="{status_style}">{html.escape(status)}</span>'
        f"{duration_part}{model_part}"
        f"</div>"
    )


def _empty_state() -> str:
    return (
        f'<div class="hfao-span-tree">{_styles()}'
        '<div class="hfao-empty">No observations in this trace.</div>'
        "</div>"
    )


_STYLE_BLOCK = """
<style>
.hfao-span-tree {
  font-family: ui-monospace, Menlo, monospace; font-size: 13px;
  color: #e5e7eb; background:#0b1220; padding:8px; border-radius:6px;
}
.hfao-row {
  display:flex; gap:10px; align-items:center; padding:3px 0;
  border-bottom:1px solid #111827;
}
.hfao-chevron { width:14px; color:#475569; }
.hfao-type { width:110px; font-weight:600; }
.hfao-name { flex:1; color:#f3f4f6; }
.hfao-status {
  padding:1px 6px; border-radius:3px; font-size:11px;
  text-transform:uppercase;
}
.hfao-dur { color:#fbbf24; font-variant-numeric: tabular-nums; }
.hfao-model { color:#67e8f9; }
.hfao-empty { color:#6b7280; padding:24px; text-align:center; }
.hfao-node > summary { list-style:none; cursor:pointer; }
.hfao-node > summary::-webkit-details-marker { display:none; }
.hfao-node:not([open]) > summary .hfao-chevron { transform:rotate(-90deg); }
</style>
""".strip()


def _styles() -> str:
    return _STYLE_BLOCK


__all__ = ["render"]
