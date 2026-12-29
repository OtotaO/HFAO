"""HFAO SDK user-facing context helpers.

SPEC §12.1. ``HFAOContext`` is the object returned by :func:`hfao.init` and
also exposes the module-level helpers ``hfao.session`` and ``hfao.prompt``.

Session identity propagation works in two layers:

1. The :func:`session` context manager opens a parent span and stores the
   session / user ids under *private* OTel context keys. They are
   deliberately not W3C baggage: the default propagator would serialise
   baggage into outbound HTTP / MCP requests and leak ``user.id`` to
   third parties.
2. :class:`HFAOBaggageSpanProcessor`, registered by :func:`hfao.init`,
   reads those context keys at span-start time and stamps
   ``session.id`` / ``user.id`` / ``gen_ai.conversation.id`` as
   attributes on every descendant span. This is what makes
   ``with hfao.session(user_id="alice"): agent.run(...)`` tag every
   LLM / tool / chain span produced by auto-instrumented frameworks,
   not just the ``hfao.session`` root span.

The normalizer in ``hfao.ingest.normalize`` then lifts
``session.id`` / ``user.id`` into canonical ``session_id`` / ``user_id``
per §5.2 (OTel GenAI) and §5.3 (OpenInference). MCP tool calls are the
exception to "in-process": §5.4 sends the session id (never the user id) in
``_meta``, see :func:`mcp_client_meta`. :func:`prompt` tags
``hfao.prompt.{name,version,label}`` on the current span (§4.1).
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, cast

from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor
from opentelemetry.sdk.trace import Span as SDKSpan
from opentelemetry.trace import Span, Tracer
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping
    from types import TracebackType

    from opentelemetry.context import Context
    from opentelemetry.sdk.trace import TracerProvider

    from hfao.config import HFAOConfig
    from hfao.sdk.decorators import ObserveKind
    from hfao.sdk.score import ScoreSource


_TRACER_NAME = "hfao.sdk"

# Span attribute names stamped on every span inside a session. We set
# both OpenInference (session.id / user.id) and OTel GenAI
# (gen_ai.conversation.id) so the normalizer resolves session_id
# regardless of which mapper it takes per §0 reader contract.
_BAGGAGE_SESSION_ID = "session.id"
_BAGGAGE_USER_ID = "user.id"
_BAGGAGE_CONVERSATION_ID = "gen_ai.conversation.id"

# Private, in-process OTel context keys. Propagators never serialise
# these, so session identity does not leave the process.
_CTX_SESSION_ID = otel_context.create_key("hfao.session_id")
_CTX_USER_ID = otel_context.create_key("hfao.user_id")
# Attributes naming the session / project of the MCP caller being served.
_CTX_MCP_CALLER = otel_context.create_key("hfao.mcp_caller")
_MCP_CALLER_KEYS = ("hfao.session_id", "hfao.project_id")
_W3C = TraceContextTextMapPropagator()


class _SessionState:
    __slots__ = ("session_id", "user_id")

    def __init__(self, *, session_id: str | None, user_id: str | None) -> None:
        self.session_id = session_id
        self.user_id = user_id


_current_session: ContextVar[_SessionState | None] = ContextVar(
    "hfao_current_session", default=None
)


class HFAOBaggageSpanProcessor(SpanProcessor):
    """Copy the HFAO session identity onto every starting span.

    Registered by ``hfao.init()`` so descendants of a :func:`session`
    block — including spans produced by auto-instrumented OpenInference
    packages — carry the session attributes the normalizer expects.
    (The name is kept for API stability; the ids live in private context
    keys, not W3C baggage.)
    """

    def on_start(self, span: SDKSpan, parent_context: Context | None = None) -> None:
        session_id = otel_context.get_value(_CTX_SESSION_ID, parent_context)
        if session_id is not None:
            span.set_attribute(_BAGGAGE_SESSION_ID, str(session_id))
            span.set_attribute(_BAGGAGE_CONVERSATION_ID, str(session_id))
        user_id = otel_context.get_value(_CTX_USER_ID, parent_context)
        if user_id is not None:
            span.set_attribute(_BAGGAGE_USER_ID, str(user_id))
        caller = otel_context.get_value(_CTX_MCP_CALLER, parent_context)
        if caller is not None:
            span.set_attributes(cast("dict[str, str]", caller))

    def on_end(self, span: ReadableSpan) -> None:
        return

    def shutdown(self) -> None:
        return

    def force_flush(self, timeout_millis: int = 30_000) -> bool:  # noqa: ARG002
        return True


def mcp_client_meta(meta: Mapping[str, Any] | None, *, project: str) -> dict[str, Any]:
    """``_meta`` for an outgoing MCP tool call (§5.4); the caller's keys win."""
    injected: dict[str, str] = {}
    if not meta or "traceparent" not in meta:  # never pair it with our tracestate
        _W3C.inject(injected)
    session_id = otel_context.get_value(_CTX_SESSION_ID)
    if session_id is not None:
        injected["hfao.session_id"] = str(session_id)
    injected["hfao.project_id"] = project
    return {**injected, **(meta or {})}


@contextmanager
def mcp_server_context(meta: Mapping[str, Any]) -> Iterator[None]:
    """Make spans of the block children of the MCP caller's span (§5.4).

    The session and project the caller names are stamped as ``mcp._meta.*``
    attributes, which the normalizer ranks below the span's own (§16 Q-40).
    A malformed ``traceparent`` leaves the current context as it is.
    """
    sent = {k: v for k, v in meta.items() if isinstance(v, str) and v}
    ctx = _W3C.extract(sent, context=otel_context.get_current())
    caller = {f"mcp._meta.{k}": sent[k] for k in _MCP_CALLER_KEYS if k in sent}
    token = otel_context.attach(otel_context.set_value(_CTX_MCP_CALLER, caller, ctx))
    try:
        yield
    finally:
        otel_context.detach(token)


class HFAOContext:
    """Handle returned by :func:`hfao.init`.

    Holds the installed ``TracerProvider``, the resolved :class:`HFAOConfig`,
    and the list of auto-instrumented OpenInference packages.
    """

    __slots__ = ("config", "tracer_provider", "instrumentors", "mcp_patched", "_tracer")

    def __init__(
        self,
        *,
        config: HFAOConfig,
        tracer_provider: TracerProvider,
        instrumentors: tuple[str, ...],
        mcp_patched: bool,
    ) -> None:
        self.config = config
        self.tracer_provider = tracer_provider
        self.instrumentors = instrumentors
        self.mcp_patched = mcp_patched
        self._tracer = tracer_provider.get_tracer(_TRACER_NAME)

    @property
    def tracer(self) -> Tracer:
        return self._tracer

    def session(
        self,
        *,
        session_id: str | None = None,
        user_id: str | None = None,
    ) -> _SessionContext:
        return _SessionContext(tracer=self._tracer, session_id=session_id, user_id=user_id)

    def prompt(
        self,
        name: str,
        *,
        version: int | None = None,
        label: str | None = None,
    ) -> None:
        _tag_current_span_with_prompt(name=name, version=version, label=label)

    def score(
        self,
        name: str,
        *,
        value: float | None = None,
        string_value: str | None = None,
        source: ScoreSource = "EXTERNAL",
        comment: str | None = None,
        judge_model: str | None = None,
        observation_id: str | None = None,
        trace_id: str | None = None,
    ) -> None:
        """Same as :func:`hfao.score` (§12.1)."""
        from hfao.sdk.score import score as _score

        _score(
            name,
            value=value,
            string_value=string_value,
            source=source,
            comment=comment,
            judge_model=judge_model,
            observation_id=observation_id,
            trace_id=trace_id,
        )

    def observe(
        self,
        func: Callable[..., Any] | None = None,
        /,
        *,
        name: str | None = None,
        type: ObserveKind = "CHAIN",  # noqa: A002 — spec §5.3 OpenInference field name
        capture_input: bool = True,
        capture_output: bool = True,
    ) -> Any:  # noqa: ANN401 — decorator boundary, mirrors hfao.observe
        """Same as :func:`hfao.observe` (§12.1 rule 5)."""
        from hfao.sdk.decorators import observe as _observe

        decorate = _observe(
            name=name,
            type=type,
            capture_input=capture_input,
            capture_output=capture_output,
        )
        if func is None:
            return decorate
        return decorate(func)


@contextmanager
def session(
    *,
    session_id: str | None = None,
    user_id: str | None = None,
) -> Iterator[Span]:
    """Open a session block.

    Inside the ``with``, every span — including those produced by
    auto-instrumented frameworks — is stamped with ``session.id`` and
    ``user.id``. Nested sessions inherit the parent's values when kwargs
    are omitted.
    """
    from hfao.sdk.init import require_context

    ctx = require_context()
    inner = _SessionContext(tracer=ctx.tracer, session_id=session_id, user_id=user_id)
    with inner as span:
        yield span


def prompt(
    name: str,
    *,
    version: int | None = None,
    label: str | None = None,
) -> None:
    """Tag the current span with prompt metadata (§4.1 prompt_name/version/label)."""
    _tag_current_span_with_prompt(name=name, version=version, label=label)


def current_session() -> tuple[str | None, str | None]:
    """Return ``(session_id, user_id)`` for the innermost active session."""
    state = _current_session.get()
    if state is None:
        return (None, None)
    return (state.session_id, state.user_id)


class _SessionContext:
    __slots__ = (
        "_tracer",
        "_session_id",
        "_user_id",
        "_state_token",
        "_otel_token",
        "_cm",
    )

    def __init__(
        self,
        *,
        tracer: Tracer,
        session_id: str | None,
        user_id: str | None,
    ) -> None:
        self._tracer = tracer
        parent = _current_session.get()
        self._session_id = session_id or (parent.session_id if parent else None)
        self._user_id = user_id or (parent.user_id if parent else None)

    def __enter__(self) -> Span:
        ctx = otel_context.get_current()
        if self._session_id is not None:
            ctx = otel_context.set_value(_CTX_SESSION_ID, self._session_id, ctx)
        if self._user_id is not None:
            ctx = otel_context.set_value(_CTX_USER_ID, self._user_id, ctx)
        self._otel_token = otel_context.attach(ctx)

        state = _SessionState(session_id=self._session_id, user_id=self._user_id)
        self._state_token = _current_session.set(state)

        attrs: dict[str, str] = {}
        if self._session_id is not None:
            attrs[_BAGGAGE_SESSION_ID] = self._session_id
            attrs[_BAGGAGE_CONVERSATION_ID] = self._session_id
        if self._user_id is not None:
            attrs[_BAGGAGE_USER_ID] = self._user_id

        self._cm = self._tracer.start_as_current_span(
            name="hfao.session",
            attributes=attrs or None,
            kind=trace.SpanKind.INTERNAL,
        )
        return self._cm.__enter__()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        try:
            self._cm.__exit__(exc_type, exc, tb)
        finally:
            _current_session.reset(self._state_token)
            otel_context.detach(self._otel_token)


def _tag_current_span_with_prompt(
    *,
    name: str,
    version: int | None,
    label: str | None,
) -> None:
    span = trace.get_current_span()
    if not span.is_recording():
        return
    # SPEC §4.1 — the normalizer lifts hfao.prompt.* attributes into
    # Observation.prompt_name / prompt_version / prompt_label.
    span.set_attribute("hfao.prompt.name", name)
    if version is not None:
        span.set_attribute("hfao.prompt.version", version)
    if label is not None:
        span.set_attribute("hfao.prompt.label", label)


__all__ = [
    "HFAOContext",
    "HFAOBaggageSpanProcessor",
    "mcp_client_meta",
    "mcp_server_context",
    "session",
    "prompt",
    "current_session",
]
