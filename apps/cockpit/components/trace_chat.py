"""HFAO Cockpit — trace-as-chat component.

SPEC §10.3. Maps a list of canonical :class:`Observation` rows to the
``gr.Chatbot`` message list Gradio 6 expects (the *messages* format:
one ``{"role": ..., "content": ...}`` dict per bubble; Gradio 6 rejects
the legacy ``(user, assistant)`` tuple format), with HFAO-specific
metadata folded into accordion-friendly markdown so the user can
inspect tool calls, agent transitions, and CoT inline.

Shape returned:

    [{"role": "user" | "assistant", "content": str}, ...]

Trace content is attacker-influenced (agent / tool output can carry a
prompt-injected payload), so every value is escaped before it reaches
the Chatbot's markdown/HTML renderer: values inside raw HTML go through
:func:`html.escape`, payloads go into a code fence longer than any
backtick run they contain, inline names go into a code span with a
long-enough delimiter, and free text is rendered literally.

The mapping deliberately does not require Gradio at import time so
acceptance tests can call :func:`build_messages` directly with a list
of dicts.
"""

from __future__ import annotations

import html
import json
import re
from typing import Any, Literal, TypedDict, cast

# Mapping rules per SPEC §10.3:
#   TOOL  → "🔧 tool_name(args)" assistant turn + accordion result
#   AGENT → "◆ agent_name" assistant turn (badge)
#   HANDOFF → "→ target_agent_id" assistant turn (arrow)
#   GENERATION → assistant turn carrying the model output
#   GUARDRAIL → "⛨ guardrail_name (triggered=…)" assistant turn
#   RETRIEVAL / EMBEDDING / EVAL / SPAN → folded into a small accordion


class ChatTurn(TypedDict):
    """One Gradio 6 ``gr.Chatbot`` message (messages format)."""

    role: Literal["user", "assistant"]
    content: str


def assistant(content: str) -> ChatTurn:
    """Build an assistant-role message."""
    return {"role": "assistant", "content": content}


def user(content: str) -> ChatTurn:
    """Build a user-role message."""
    return {"role": "user", "content": content}


def build_messages(observations: list[dict[str, Any]]) -> list[ChatTurn]:
    """Build the ``gr.Chatbot`` message list from observation rows.

    Sorted by start_time. Only GENERATION observations contribute a user
    turn: their ``input`` becomes one when it reads like a user message
    (a plain string, or a ``{"role": "user", ...}`` JSON object / list).
    Everything else is assistant content.
    """
    if not observations:
        return [assistant("_(no observations in this trace)_")]

    sorted_obs = sorted(observations, key=lambda o: str(o.get("start_time", "")))
    turns: list[ChatTurn] = []
    for obs in sorted_obs:
        user_text, assistant_text = _render_observation(obs)
        if user_text is not None:
            turns.append(user(user_text))
        if assistant_text is not None:
            turns.append(assistant(assistant_text))
    return turns or [assistant("_(no displayable observations)_")]


def _render_observation(obs: dict[str, Any]) -> tuple[str | None, str | None]:
    obs_type = str(obs.get("type", "SPAN"))
    name = str(obs.get("name", ""))
    if obs_type == "GENERATION":
        raw_user = _extract_user_text(obs)
        return (
            None if raw_user is None else literal(raw_user),
            _generation_markdown(obs),
        )
    if obs_type == "TOOL":
        return (None, _tool_markdown(obs))
    if obs_type == "AGENT":
        return (None, f"◆ **agent**: {inline_code(name)}")
    if obs_type == "HANDOFF":
        target = str(obs.get("handoff_target_agent_id") or "?")
        return (None, f"→ **handoff** → {inline_code(target)}")
    if obs_type == "GUARDRAIL":
        return (None, _guardrail_markdown(obs, name))
    if obs_type in ("RETRIEVAL", "EMBEDDING", "EVAL"):
        return (None, _details_accordion(obs_type.lower(), name, _payload(obs)))
    return (None, None)


def _extract_user_text(obs: dict[str, Any]) -> str | None:
    raw = obs.get("input")
    if not raw:
        return None
    return _maybe_extract_user_role(raw)


def _maybe_extract_user_role(raw: object) -> str | None:
    if isinstance(raw, str):
        try:
            decoded: object = json.loads(raw)
        except (TypeError, ValueError):
            return raw
        return _maybe_extract_user_role(decoded)
    items = _as_list(raw)
    if items:
        for item in items:
            content: object = _as_dict(item).get("content")
            if _as_dict(item).get("role") == "user" and isinstance(content, str):
                return content
        return None
    payload = _as_dict(raw)
    content = payload.get("content")
    if payload.get("role") == "user" and isinstance(content, str):
        return content
    return None


def _as_dict(value: object) -> dict[str, Any]:
    """Narrow a JSON payload value to a dict (empty when it is not one)."""
    return cast("dict[str, Any]", value) if isinstance(value, dict) else {}


def _as_list(value: object) -> list[object]:
    """Narrow a JSON payload value to a list (empty when it is not one)."""
    return cast("list[object]", value) if isinstance(value, list) else []


def _generation_markdown(obs: dict[str, Any]) -> str:
    model = str(obs.get("model") or "?")
    out: object = obs.get("output")
    total_tokens: object = _as_dict(obs.get("usage")).get("total_tokens")
    cost_total: object = _as_dict(obs.get("cost")).get("total_cost_usd")
    badge = inline_code(model)
    if isinstance(total_tokens, (int, float)) and total_tokens:
        badge += f" · {int(total_tokens)} tok"
    if isinstance(cost_total, (int, float)) and cost_total:
        badge += f" · ${float(cost_total):.4f}"
    if not out:
        return f"✨ {badge}\n\n_(no output)_"
    body = out if isinstance(out, str) else json.dumps(out)
    return f"✨ {badge}\n\n{literal(body)}"


def _tool_markdown(obs: dict[str, Any]) -> str:
    tool_calls = _as_list(obs.get("tool_calls"))
    name = obs.get("name") or "tool"
    fallback = f"🔧 <code>{_safe(name)}</code>"
    if tool_calls:
        parts: list[str] = []
        for call in tool_calls:
            call_d = _as_dict(call)
            if not call_d:
                continue
            args = call_d.get("arguments")
            args_pretty = (
                _pretty(args) if isinstance(args, str) else json.dumps(args, indent=2)
            )
            result = call_d.get("result")
            error = call_d.get("error")
            parts.append(
                f"<details><summary>🔧 <code>{_safe(call_d.get('name'))}</code> "
                f"<small>id={_safe(call_d.get('id'))}</small></summary>\n\n"
                f"**args**\n{_fence(args_pretty, 'json')}\n"
                + (f"**result**\n{_fence(_raw(result))}\n" if result else "")
                + (f"**error**\n{_fence(_raw(error))}\n" if error else "")
                + "</details>"
            )
        if parts:
            return "\n\n".join(parts)
    return fallback


def _guardrail_markdown(obs: dict[str, Any], name: str) -> str:
    triggered: object = _as_dict(obs.get("metadata")).get("guardrail.triggered")
    suffix = "" if triggered is None else f" (triggered={literal(str(triggered))})"
    return f"⛨ **guardrail**: {inline_code(name)}{suffix}"


def _details_accordion(kind: str, name: str, payload: str) -> str:
    return (
        f"<details><summary><strong>{_safe(kind)}</strong>: {_safe(name)}</summary>\n\n"
        f"{_fence(payload, 'json')}\n</details>"
    )


def _payload(obs: dict[str, Any]) -> str:
    raw = obs.get("output") or obs.get("input") or "{}"
    return _pretty(raw if isinstance(raw, str) else json.dumps(raw))


def _pretty(raw: str) -> str:
    try:
        return json.dumps(json.loads(raw), indent=2, ensure_ascii=False)
    except (TypeError, ValueError):
        return raw


# ---- escaping ---------------------------------------------------------------

_BACKTICK_RUN = re.compile(r"`+")
# CommonMark lets any ASCII punctuation be backslash-escaped. ``<``, ``>``
# and ``&`` become entities instead so no raw HTML survives either.
_MD_PUNCT = re.compile(r"""([!"#$%'()*+,\-./:;=?@\[\\\]^_`{|}~])""")


def _longest_backtick_run(text: str) -> int:
    return max((len(m.group(0)) for m in _BACKTICK_RUN.finditer(text)), default=0)


def _safe(value: object) -> str:
    """Escape a value placed inside raw HTML (``<code>``, ``<summary>``…)."""
    return "" if value is None else html.escape(str(value), quote=True)


def _raw(value: object) -> str:
    return "" if value is None else str(value)


def _fence(body: str, lang: str = "") -> str:
    """Wrap ``body`` in a code fence no backtick run inside it can close."""
    fence = "`" * max(3, _longest_backtick_run(body) + 1)
    return f"{fence}{lang}\n{body}\n{fence}"


def inline_code(value: str) -> str:
    """Render ``value`` as one markdown code span, whatever it contains."""
    text = " ".join(value.splitlines()) or "?"
    delim = "`" * (_longest_backtick_run(text) + 1)
    pad = " " if (text.startswith("`") or text.endswith("`")) else ""
    return f"{delim}{pad}{text}{pad}{delim}"


def literal(text: str) -> str:
    """Render free text literally: no HTML, links, images or markdown markup."""
    escaped = html.escape(text, quote=False)
    # ``html.escape`` produced ``&lt;`` etc.; escape the remaining markdown
    # punctuation but leave the entity syntax (``&`` and ``;``) intact.
    out: list[str] = []
    for chunk in re.split(r"(&(?:amp|lt|gt);)", escaped):
        if chunk in ("&amp;", "&lt;", "&gt;"):
            out.append(chunk)
        else:
            out.append(_MD_PUNCT.sub(r"\\\1", chunk))
    return "".join(out)


__all__ = ["build_messages", "ChatTurn", "assistant", "inline_code", "literal", "user"]
