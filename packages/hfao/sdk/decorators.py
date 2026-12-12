"""HFAO SDK ``@observe`` decorator.

SPEC §12.1 rule 5. ``@hfao.observe`` turns any callable — sync, async,
generator, async generator — into an observation span with OpenInference
semantic conventions applied at the boundary:

- ``openinference.span.kind`` is set to the caller-requested kind
  (``CHAIN`` by default; pass ``type="TOOL"`` / ``"AGENT"`` / ``"RETRIEVER"`` /
  etc. to align with the canonical :class:`ObservationType` after §5.3
  mapping).
- ``input.value`` / ``output.value`` capture JSON-serialised args and
  return value (opt-out via ``capture_input=False`` /
  ``capture_output=False``).
- Exceptions are recorded (once) and the span is marked ``ERROR`` before
  re-raising. A consumer closing a generator early is not an error.

The decorator is safe to use before :func:`hfao.init` is called — the
OTel tracer returned in that case is a no-op, so the decorator adds no
observable overhead.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import json
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Generator,
    Iterator,
)
from typing import Any, Literal, TypeVar, cast, overload

from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from hfao.sdk.init import tracer_for

F = TypeVar("F", bound=Callable[..., Any])

# Caller-facing observation kinds. Mirrors SPEC §5.3 OpenInference mapping;
# the ingest normalizer turns these into the canonical ObservationType.
ObserveKind = Literal[
    "CHAIN",
    "TOOL",
    "AGENT",
    "RETRIEVER",
    "EMBEDDING",
    "LLM",
    "RERANKER",
    "EVALUATOR",
    "GUARDRAIL",
]

_TRACER_NAME = "hfao.sdk"


@overload
def observe(func: F, /) -> F: ...


@overload
def observe(
    *,
    name: str | None = None,
    type: ObserveKind = "CHAIN",  # noqa: A002 — spec §5.3 OpenInference field name
    capture_input: bool = True,
    capture_output: bool = True,
) -> Callable[[F], F]: ...


def observe(
    func: Callable[..., Any] | None = None,
    /,
    *,
    name: str | None = None,
    type: ObserveKind = "CHAIN",  # noqa: A002 — spec §5.3 OpenInference field name
    capture_input: bool = True,
    capture_output: bool = True,
) -> Any:
    """Wrap ``func`` in an observation span.

    Usable as ``@observe`` (bare) or ``@observe(name=..., type="TOOL")``.
    Sync, async, generator, and async-generator callables are each
    handled correctly; the span stays open for the lifetime of the
    iterator when a generator is returned.
    """

    def _decorate(fn: F) -> F:
        span_name = name or _qualified_name(fn)
        if inspect.isasyncgenfunction(fn):
            return cast("F", _wrap_async_gen(fn, span_name, type, capture_input, capture_output))
        if asyncio.iscoroutinefunction(fn):
            return cast("F", _wrap_async(fn, span_name, type, capture_input, capture_output))
        if inspect.isgeneratorfunction(fn):
            return cast("F", _wrap_gen(fn, span_name, type, capture_input, capture_output))
        return cast("F", _wrap_sync(fn, span_name, type, capture_input, capture_output))

    if func is not None:
        return _decorate(func)
    return _decorate


def _qualified_name(fn: Callable[..., Any]) -> str:
    mod = getattr(fn, "__module__", "")
    qn = getattr(fn, "__qualname__", getattr(fn, "__name__", "anonymous"))
    return f"{mod}.{qn}" if mod else qn


def _wrap_sync(
    fn: Callable[..., Any],
    span_name: str,
    kind: ObserveKind,
    capture_input: bool,
    capture_output: bool,
) -> Callable[..., Any]:
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 — wrapper boundary
        tracer = tracer_for(_TRACER_NAME)
        # HFAO records the exception itself (_apply_error); stop the SDK
        # from recording it a second time on context-manager exit.
        with tracer.start_as_current_span(
            span_name, record_exception=False, set_status_on_exception=False
        ) as span:
            _apply_entry_attrs(span, kind, capture_input, args, kwargs)
            try:
                result = fn(*args, **kwargs)
            except BaseException as exc:
                _apply_error(span, exc)
                raise
            _apply_output(span, capture_output, result)
            return result

    return wrapper


def _wrap_async(
    fn: Callable[..., Awaitable[Any]],
    span_name: str,
    kind: ObserveKind,
    capture_input: bool,
    capture_output: bool,
) -> Callable[..., Awaitable[Any]]:
    @functools.wraps(fn)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 — wrapper boundary
        tracer = tracer_for(_TRACER_NAME)
        with tracer.start_as_current_span(
            span_name, record_exception=False, set_status_on_exception=False
        ) as span:
            _apply_entry_attrs(span, kind, capture_input, args, kwargs)
            try:
                result = await fn(*args, **kwargs)
            except BaseException as exc:
                _apply_error(span, exc)
                raise
            _apply_output(span, capture_output, result)
            return result

    return wrapper


# Generators: the span must NOT stay attached to the caller's context
# between yields (it would become the parent of unrelated caller spans,
# and interleaved generators would detach tokens out of order). The span
# is made current only while the wrapped generator body runs, and a
# consumer closing the generator early (``break`` / ``close()`` / GC) is
# not an error.


def _wrap_gen(
    fn: Callable[..., Iterator[Any]],
    span_name: str,
    kind: ObserveKind,
    capture_input: bool,
    capture_output: bool,
) -> Callable[..., Iterator[Any]]:
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Iterator[Any]:  # noqa: ANN401 — wrapper boundary
        tracer = tracer_for(_TRACER_NAME)
        span = tracer.start_span(span_name)
        span_ctx = trace.set_span_in_context(span)
        collected: list[Any] = []
        try:
            _apply_entry_attrs(span, kind, capture_input, args, kwargs)
            token = otel_context.attach(span_ctx)
            try:
                it = iter(fn(*args, **kwargs))
            except BaseException as exc:
                _apply_error(span, exc)
                raise
            finally:
                otel_context.detach(token)

            def _close_inner() -> None:
                if isinstance(it, Generator):
                    tok = otel_context.attach(span_ctx)
                    try:
                        cast("Generator[Any, Any, Any]", it).close()
                    finally:
                        otel_context.detach(tok)

            while True:
                token = otel_context.attach(span_ctx)
                try:
                    item = next(it)
                except StopIteration:
                    break
                except BaseException as exc:
                    _apply_error(span, exc)
                    raise
                finally:
                    otel_context.detach(token)
                if capture_output:
                    collected.append(item)
                try:
                    yield item
                except GeneratorExit:
                    _close_inner()
                    raise
                except BaseException as exc:
                    _apply_error(span, exc)
                    _close_inner()
                    raise
            if capture_output:
                _apply_output(span, True, collected)
        finally:
            span.end()

    return wrapper


def _wrap_async_gen(
    fn: Callable[..., AsyncIterator[Any]],
    span_name: str,
    kind: ObserveKind,
    capture_input: bool,
    capture_output: bool,
) -> Callable[..., AsyncIterator[Any]]:
    @functools.wraps(fn)
    async def wrapper(
        *args: Any, **kwargs: Any
    ) -> AsyncIterator[Any]:  # noqa: ANN401 — wrapper boundary
        tracer = tracer_for(_TRACER_NAME)
        span = tracer.start_span(span_name)
        span_ctx = trace.set_span_in_context(span)
        collected: list[Any] = []
        try:
            _apply_entry_attrs(span, kind, capture_input, args, kwargs)
            token = otel_context.attach(span_ctx)
            try:
                ait = fn(*args, **kwargs).__aiter__()
            except BaseException as exc:
                _apply_error(span, exc)
                raise
            finally:
                otel_context.detach(token)

            async def _close_inner() -> None:
                if isinstance(ait, AsyncGenerator):
                    tok = otel_context.attach(span_ctx)
                    try:
                        await cast("AsyncGenerator[Any, Any]", ait).aclose()
                    finally:
                        otel_context.detach(tok)

            while True:
                token = otel_context.attach(span_ctx)
                try:
                    item = await ait.__anext__()
                except StopAsyncIteration:
                    break
                except BaseException as exc:
                    _apply_error(span, exc)
                    raise
                finally:
                    otel_context.detach(token)
                if capture_output:
                    collected.append(item)
                try:
                    yield item
                except GeneratorExit:
                    await _close_inner()
                    raise
                except BaseException as exc:
                    _apply_error(span, exc)
                    await _close_inner()
                    raise
            if capture_output:
                _apply_output(span, True, collected)
        finally:
            span.end()

    return wrapper


def _apply_entry_attrs(
    span: trace.Span,
    kind: ObserveKind,
    capture_input: bool,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> None:
    span.set_attribute("openinference.span.kind", kind)
    if capture_input:
        span.set_attribute("input.value", _safe_json({"args": args, "kwargs": kwargs}))
        span.set_attribute("input.mime_type", "application/json")


def _apply_output(
    span: trace.Span,
    capture_output: bool,
    result: Any,
) -> None:
    if not capture_output:
        return
    span.set_attribute("output.value", _safe_json(result))
    span.set_attribute("output.mime_type", "application/json")


def _apply_error(span: trace.Span, exc: BaseException) -> None:
    span.record_exception(exc)
    span.set_status(Status(StatusCode.ERROR, f"{type(exc).__name__}: {exc}"))


def _safe_json(value: Any) -> str:  # noqa: ANN401 — user payload boundary
    try:
        return json.dumps(value, default=_fallback, ensure_ascii=False)
    except (TypeError, ValueError):
        return json.dumps(_fallback(value), ensure_ascii=False)


def _fallback(value: Any) -> str:  # noqa: ANN401 — user payload boundary
    try:
        return repr(value)
    except Exception:  # noqa: BLE001 — user __repr__ may raise
        return f"<unrepresentable {type(value).__name__}>"


__all__ = ["observe", "ObserveKind"]
