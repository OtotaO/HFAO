"""HFAO SDK entry point.

SPEC §12.1. ``hfao.init()`` bootstraps an OpenTelemetry ``TracerProvider``
with an OTLP/HTTP exporter pointed at ``HFAO_BASE_URL/v1/traces``,
auto-instruments any installed OpenInference packages, and (fallback)
patches the ``mcp`` SDK to carry W3C ``traceparent`` in ``_meta`` per §5.4.

The call is idempotent: a second invocation returns the first
``HFAOContext`` without rebuilding the provider. ``reset_for_testing``
clears the singleton for acceptance tests.
"""

from __future__ import annotations

import functools
import importlib
import inspect
import logging
import threading
from typing import TYPE_CHECKING, Any

import msgspec
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from hfao.config import HFAOConfig

if TYPE_CHECKING:
    from collections.abc import Callable

    from hfao.sdk.context import HFAOContext

_logger = logging.getLogger(__name__)

# (module_path, class_name) pairs for OpenInference auto-instrumentation.
# SPEC §12.2: best-effort import. Missing packages are silently skipped.
_AUTO_INSTRUMENT_MODULES: tuple[tuple[str, str], ...] = (
    ("openinference.instrumentation.openai", "OpenAIInstrumentor"),
    ("openinference.instrumentation.anthropic", "AnthropicInstrumentor"),
    ("openinference.instrumentation.mistralai", "MistralAIInstrumentor"),
    ("openinference.instrumentation.groq", "GroqInstrumentor"),
    ("openinference.instrumentation.bedrock", "BedrockInstrumentor"),
    ("openinference.instrumentation.vertexai", "VertexAIInstrumentor"),
    ("openinference.instrumentation.google_genai", "GoogleGenAIInstrumentor"),
    ("openinference.instrumentation.langchain", "LangChainInstrumentor"),
    ("openinference.instrumentation.openai_agents", "OpenAIAgentsInstrumentor"),
    ("openinference.instrumentation.claude_agent_sdk", "ClaudeAgentSDKInstrumentor"),
    ("openinference.instrumentation.smolagents", "SmolagentsInstrumentor"),
    ("openinference.instrumentation.mcp", "MCPInstrumentor"),
)

_state_lock = threading.Lock()
_initialized: HFAOContext | None = None
# Provider built by _build_provider (not caller-supplied); shut down on reset.
_owned_provider: TracerProvider | None = None
# Undoes the MCP patch while it is applied.
_unpatch_mcp: Callable[[], None] | None = None


def init(
    *,
    project: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    environment: str | None = None,
    auto_instrument: bool = True,
    patch_mcp: bool = True,
    tracer_provider: TracerProvider | None = None,
    span_processor: SpanProcessor | None = None,
    config: HFAOConfig | None = None,
) -> HFAOContext:
    """Bootstrap HFAO instrumentation.

    SPEC §12.1. Steps:

    1. Resolve ``HFAOConfig`` from env (``HFAO_BASE_URL`` / ``HFAO_API_KEY`` /
       ``HFAO_PROJECT``) with kwarg overrides.
    2. Build an OTel ``TracerProvider`` with an OTLP/HTTP exporter pointed at
       ``{base_url}/v1/traces`` and an ``Authorization: Bearer`` header when
       ``api_key`` is set.
    3. Auto-instrument installed OpenInference packages (best-effort).
    4. Patch MCP ``_meta`` when ``mcp`` is importable and the OpenInference
       MCP instrumentor is not installed (§5.4 fallback).

    Idempotent: a second call returns the previously installed ``HFAOContext``.
    Pass ``tracer_provider`` to bring your own provider (tests use an
    ``InMemorySpanExporter``); ``span_processor`` adds an extra processor
    alongside the OTLP exporter (useful for in-process capture).
    """
    from hfao.sdk.context import HFAOContext

    global _initialized, _owned_provider
    with _state_lock:
        if _initialized is not None:
            return _initialized

        cfg = config if config is not None else HFAOConfig.from_env()
        overrides: dict[str, object] = {}
        if project is not None:
            overrides["project"] = project
        if base_url is not None:
            overrides["base_url"] = base_url
        if api_key is not None:
            overrides["api_key"] = api_key
        if environment is not None:
            overrides["environment"] = environment
        if overrides:
            cfg = msgspec.structs.replace(cfg, **overrides)

        provider = tracer_provider if tracer_provider is not None else _build_provider(cfg)
        _owned_provider = provider if tracer_provider is None else None
        from hfao.sdk.context import HFAOBaggageSpanProcessor

        provider.add_span_processor(HFAOBaggageSpanProcessor())
        if span_processor is not None:
            provider.add_span_processor(span_processor)
        existing = trace.get_tracer_provider()
        if isinstance(existing, TracerProvider) and existing is not provider:
            # OTel refuses to override a global provider. HFAO's own
            # surfaces (@observe, score, prompt, the framework extras)
            # resolve the HFAO provider via tracer_for(), so they still
            # export; third-party code using the global keeps its own.
            _logger.warning(
                "hfao.init(): a global TracerProvider is already installed; "
                "HFAO spans use HFAO's private provider instead"
            )
        else:
            trace.set_tracer_provider(provider)

        instrumented: tuple[str, ...] = ()
        if auto_instrument:
            instrumented = tuple(_auto_instrument(provider))

        mcp_patched = False
        if patch_mcp:
            mcp_patched = _patch_mcp_meta()

        ctx = HFAOContext(
            config=cfg,
            tracer_provider=provider,
            instrumentors=instrumented,
            mcp_patched=mcp_patched,
        )
        _initialized = ctx
        return ctx


def current_context() -> HFAOContext | None:
    """Return the singleton ``HFAOContext`` installed by :func:`init`, if any."""
    return _initialized


def require_context() -> HFAOContext:
    """Return the singleton ``HFAOContext`` or raise ``RuntimeError``."""
    if _initialized is None:
        raise RuntimeError(
            "hfao.init() has not been called; SDK surface is not bootstrapped"
        )
    return _initialized


def tracer_for(name: str) -> trace.Tracer:
    """Return a tracer on the HFAO provider, resolved at call time.

    Falls back to the global provider before :func:`init` (a no-op
    tracer unless the application installed one). Using the HFAO
    provider explicitly keeps HFAO spans flowing when another
    ``TracerProvider`` already owns the OTel global, or after
    ``reset_for_testing()`` + a second ``init``.
    """
    ctx = _initialized
    if ctx is not None:
        return ctx.tracer_provider.get_tracer(name)
    return trace.get_tracer(name)


def reset_for_testing() -> None:
    """Clear the ``HFAOContext`` singleton. Test-only."""
    global _initialized, _owned_provider, _unpatch_mcp
    with _state_lock:
        if _unpatch_mcp is not None:
            _unpatch_mcp()
            _unpatch_mcp = None
        if _initialized is not None:
            _uninstrument(_initialized.instrumentors)
        if _owned_provider is not None:
            try:
                _owned_provider.shutdown()
            except Exception as exc:  # noqa: BLE001 — best-effort teardown
                _logger.debug("hfao reset: provider shutdown failed: %s", exc)
        _owned_provider = None
        _initialized = None


def _build_provider(cfg: HFAOConfig) -> TracerProvider:
    endpoint = f"{cfg.base_url.rstrip('/')}/v1/traces"
    headers: dict[str, str] = {}
    if cfg.api_key:
        headers["Authorization"] = f"Bearer {cfg.api_key}"

    resource = Resource.create(
        {
            "service.name": cfg.project,
            "hfao.project_id": cfg.project,
            "deployment.environment": cfg.environment,
        }
    )
    provider = TracerProvider(resource=resource)
    exporter = OTLPSpanExporter(endpoint=endpoint, headers=headers or None)
    provider.add_span_processor(BatchSpanProcessor(exporter))
    return provider


def _auto_instrument(provider: TracerProvider) -> list[str]:
    instrumented: list[str] = []
    for mod_path, cls_name in _AUTO_INSTRUMENT_MODULES:
        try:
            mod = importlib.import_module(mod_path)
        except ImportError:
            continue
        klass = getattr(mod, cls_name, None)
        if klass is None:
            continue
        try:
            klass().instrument(tracer_provider=provider)
        except Exception as exc:  # noqa: BLE001 — third-party instrumentors raise anything
            _logger.warning("hfao auto-instrument skipped %s.%s: %s", mod_path, cls_name, exc)
            continue
        instrumented.append(f"{mod_path}.{cls_name}")
    return instrumented


def _uninstrument(instrumentors: tuple[str, ...]) -> None:
    for ref in instrumentors:
        mod_path, _, cls_name = ref.rpartition(".")
        try:
            mod = importlib.import_module(mod_path)
            klass = getattr(mod, cls_name)
            klass().uninstrument()
        except Exception:  # noqa: BLE001 — best-effort teardown
            continue


def _patch_mcp_meta() -> bool:
    """Apply the HFAO MCP ``_meta`` fallback patch (§5.4, §12.1 rule 4).

    ``openinference-instrumentation-mcp`` does the same job, so when it is
    installed this is a no-op returning ``False``. Otherwise
    ``ClientSession.call_tool`` sends the caller's context in ``_meta``, and
    tool handlers registered through ``Server.call_tool`` (both FastMCP
    flavours use it) run inside the context they received. Servers built before
    ``hfao.init()`` keep their unpatched handler.
    """
    try:
        importlib.import_module("openinference.instrumentation.mcp")
        return False
    except ImportError:
        pass
    try:
        client: Any = importlib.import_module("mcp.client.session").ClientSession
        server: Any = importlib.import_module("mcp.server.lowlevel").Server
        request_type: Any = importlib.import_module("mcp.types").CallToolRequest
        send, register = client.call_tool, server.call_tool
    except (ImportError, AttributeError) as exc:
        _logger.debug("hfao.init(): MCP _meta propagation is off: %s", exc)
        return False
    if "meta" not in inspect.signature(send).parameters:
        _logger.warning(
            "hfao.init(): this mcp version cannot send _meta with a tool call; "
            "upgrade mcp or install openinference-instrumentation-mcp"
        )
        return False

    from hfao.sdk.context import mcp_client_meta, mcp_server_context

    @functools.wraps(send)
    async def call_tool(self: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 — SDK boundary
        ctx = _initialized
        if ctx is not None:
            kwargs["meta"] = mcp_client_meta(kwargs.get("meta"), project=ctx.config.project)
        return await send(self, *args, **kwargs)

    @functools.wraps(register)
    def server_call_tool(self: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 — SDK boundary
        decorate = register(self, *args, **kwargs)

        def _register(func: Any) -> Any:  # noqa: ANN401 — SDK boundary
            registered = decorate(func)
            serve = self.request_handlers[request_type]

            async def _serve(req: Any) -> Any:  # noqa: ANN401 — SDK boundary
                meta = req.params.meta
                if _initialized is None or meta is None:
                    return await serve(req)
                with mcp_server_context(meta.model_dump()):
                    return await serve(req)

            self.request_handlers[request_type] = _serve
            return registered

        return _register

    client.call_tool, server.call_tool = call_tool, server_call_tool

    def _restore() -> None:
        client.call_tool, server.call_tool = send, register

    global _unpatch_mcp
    _unpatch_mcp = _restore
    return True


__all__ = ["init", "current_context", "require_context", "reset_for_testing", "tracer_for"]
