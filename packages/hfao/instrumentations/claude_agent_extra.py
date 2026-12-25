"""Claude Agent SDK → HFAO hooks extra.

SPEC §12.2. The Claude Agent SDK exposes a hook system
(``PreToolUse``, ``PostToolUse``, ``UserPromptSubmit``, ``Stop``,
``Notification``, ``SessionStart``, ``SessionEnd``, …). This module
supplies a ready-made hook bundle that adds a span event to the
currently-active OTel span before and after each tool call. The
normalizer does not read those events yet: ``tool_calls`` comes from the
spans of ``openinference-instrumentation-claude-agent-sdk``.

Usage (per §12.2):

    import hfao
    from claude_agent_sdk import ClaudeAgentOptions
    from hfao.instrumentations import claude_agent_extra

    hfao.init(project="my-agent")
    opts = ClaudeAgentOptions(hooks=claude_agent_extra.build_hooks())

Merging with user-owned hooks::

    user_hooks = {"PreToolUse": [HookMatcher(hooks=[my_cb])]}
    opts = ClaudeAgentOptions(
        hooks=claude_agent_extra.build_hooks(extra_hooks=user_hooks),
    )

Each hook also puts the session id the SDK passes it on that span as
``claude_agent_sdk.session_id``. The normalizer copies it into ``metadata``,
where :class:`ClaudeAgentReplayDriver` below reads it (SPEC §16 Q-42).
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from opentelemetry import trace

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from hfao.compute.causal.counterfactual import ReplayOutcome
    from hfao.schema.events import Observation


def _stamp_session_id(span: trace.Span, input_data: dict[str, Any]) -> None:
    session_id = input_data.get("session_id")
    if session_id:
        span.set_attribute("claude_agent_sdk.session_id", str(session_id))


async def _hfao_pre_tool_use(
    input_data: dict[str, Any],
    tool_use_id: str | None,
    context: Any,  # noqa: ARG001, ANN401 — SDK callback
) -> dict[str, Any]:
    span = trace.get_current_span()
    if span.is_recording():
        tool_name = str(input_data.get("tool_name", ""))
        _stamp_session_id(span, input_data)
        tool_input = input_data.get("tool_input")
        span.add_event(
            name="claude_agent.pre_tool_use",
            attributes={
                "tool.name": tool_name,
                "tool.call_id": tool_use_id or "",
                "tool.arguments": _serialize(tool_input),
            },
        )
    return {}


async def _hfao_post_tool_use(
    input_data: dict[str, Any],
    tool_use_id: str | None,
    context: Any,  # noqa: ARG001, ANN401 — SDK callback
) -> dict[str, Any]:
    span = trace.get_current_span()
    if span.is_recording():
        tool_name = str(input_data.get("tool_name", ""))
        _stamp_session_id(span, input_data)
        tool_response = input_data.get("tool_response")
        span.add_event(
            name="claude_agent.post_tool_use",
            attributes={
                "tool.name": tool_name,
                "tool.call_id": tool_use_id or "",
                "tool.result": _serialize(tool_response),
            },
        )
    return {}


async def _hfao_session_start(
    input_data: dict[str, Any],
    tool_use_id: str | None,  # noqa: ARG001
    context: Any,  # noqa: ARG001, ANN401 — SDK callback
) -> dict[str, Any]:
    span = trace.get_current_span()
    if span.is_recording():
        _stamp_session_id(span, input_data)
        span.set_attribute("claude_agent.session.source", str(input_data.get("source", "")))
    return {}


_HOOK_TABLE: dict[str, Any] = {
    "PreToolUse": _hfao_pre_tool_use,
    "PostToolUse": _hfao_post_tool_use,
    "SessionStart": _hfao_session_start,
}


def build_hooks(
    extra_hooks: dict[str, list[Any]] | None = None,
) -> dict[str, list[Any]]:
    """Build a hooks dict for :class:`ClaudeAgentOptions`.

    Returns a mapping of hook-event name → list of ``HookMatcher``
    instances. When ``claude_agent_sdk`` is not importable, falls back
    to raw callables (the SDK accepts both forms). ``extra_hooks`` is
    merged alongside HFAO's entries; user callbacks run after HFAO's,
    so HFAO's attributes are never clobbered by third-party hooks.
    """
    matcher_cls: Any = _import_hook_matcher()
    out: dict[str, list[Any]] = {}
    for event, callback in _HOOK_TABLE.items():
        matcher: Any = matcher_cls(hooks=[callback]) if matcher_cls is not None else callback
        out[event] = [matcher]

    if extra_hooks:
        for event, matchers in extra_hooks.items():
            out.setdefault(event, []).extend(matchers)
    return out


def _import_hook_matcher() -> Any:  # noqa: ANN401 — SDK boundary
    # claude_agent_sdk ships its own stubs; pyright can't see them when
    # the package isn't installed. Silence the missing-import and let
    # the callable return Any so build_hooks() stays strict-clean.
    try:
        from claude_agent_sdk import HookMatcher  # type: ignore[import-not-found, import-untyped]  # noqa: I001
    except ImportError:
        return None
    return HookMatcher  # type: ignore[no-any-return]


def _serialize(value: Any) -> str:  # noqa: ANN401 — SDK payload boundary
    try:
        return json.dumps(value, default=str, ensure_ascii=False)
    except (TypeError, ValueError):
        return repr(value)


class ClaudeAgentReplayDriver:
    """Stage-2 replay driver for the Claude Agent SDK (SPEC §16 Q-20).

    Resumes via the SDK's ``resume_from(session_id)`` entry point. The
    session id lives on the failing observation's
    ``metadata['claude_agent_sdk.session_id']``. The driver delegates the
    actual SDK call to a caller-supplied ``resume_from`` callable.
    """

    framework: str = "claude_agent_sdk"

    def __init__(
        self,
        *,
        resume_from: Callable[[str], Any] | None = None,
    ) -> None:
        self._resume_from = resume_from

    def can_replay(self, observation: Observation) -> bool:
        md = observation.metadata or {}
        return bool(md.get("claude_agent_sdk.session_id"))

    def replay(
        self, *, trace: Sequence[Observation], candidate: Observation
    ) -> ReplayOutcome:
        from hfao.compute.causal.counterfactual import ReplayOutcome

        if self._resume_from is None:
            return ReplayOutcome(
                framework=self.framework,
                observation_id=candidate.observation_id,
                flipped=False,
                new_status=candidate.status,
                evidence="ClaudeAgentReplayDriver: no resume_from callable wired",
                driver_error="missing_resume_from",
            )
        session_id = (candidate.metadata or {}).get("claude_agent_sdk.session_id")
        if not session_id:
            return ReplayOutcome(
                framework=self.framework,
                observation_id=candidate.observation_id,
                flipped=False,
                new_status=candidate.status,
                evidence="ClaudeAgentReplayDriver: candidate missing session_id",
                driver_error="missing_session_id",
            )
        try:
            result = self._resume_from(session_id)
        except Exception as exc:  # noqa: BLE001
            return ReplayOutcome(
                framework=self.framework,
                observation_id=candidate.observation_id,
                flipped=False,
                new_status=candidate.status,
                evidence=f"Claude Agent SDK resume raised: {exc!s}",
                driver_error=str(exc),
            )
        flipped = _claude_agent_result_flipped(result)
        del trace
        return ReplayOutcome(
            framework=self.framework,
            observation_id=candidate.observation_id,
            flipped=flipped,
            new_status="ok" if flipped else "error",
            evidence=(
                f"Claude Agent SDK resume_from session_id={session_id!r} "
                f"flipped={flipped}"
            ),
        )


def _claude_agent_result_flipped(result: Any) -> bool:
    from typing import cast as _cast

    if result is None:
        return False
    if isinstance(result, dict):
        d = _cast("dict[str, Any]", result)
        if d.get("error"):
            return False
        return d.get("status") in (None, "ok", "completed", "success")
    status = getattr(result, "status", None)
    if status is not None:
        return status in ("ok", "completed", "success")
    return getattr(result, "error", None) is None


def install_replay_driver(
    *, resume_from: Callable[[str], Any] | None = None,
) -> ClaudeAgentReplayDriver:
    """Convenience: construct + register the Claude Agent SDK replay driver."""
    from hfao.compute.causal.counterfactual import register_driver

    driver = ClaudeAgentReplayDriver(resume_from=resume_from)
    register_driver(driver)
    return driver


__all__ = [
    "ClaudeAgentReplayDriver",
    "build_hooks",
    "install_replay_driver",
]
