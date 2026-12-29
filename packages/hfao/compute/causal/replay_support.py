"""Per-framework counterfactual-replay support registry (SPEC §8.1, §12.2).

The `replay_supported` flag on every :class:`hfao.schema.causal.CausalEdge` is
set from this registry so the UI / MCP **never** claim replay-supported for a
framework where Stage 2 will not actually work (an AC §12 case).

A framework is treated as replay-supported only when SPEC §12.2 names a real
driver (LangGraph checkpointer, OpenAI Agents SDK RunState, Claude Agent SDK
``resume_from``). Everything else — CrewAI, smolagents, AutoGen, raw LLM SDK
spans, generic OpenInference / OTel GenAI without a framework tag — is
``False``.

We infer the framework from observation metadata: ``framework``, which the
normalizer derives from the instrumentation scope (§16 Q-42) unless the span
names one, ``openinference.framework`` / ``hfao.framework``, or the span name
prefix. When no framework tag is present, we default to ``False`` — honest by default.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from hfao.schema.events import Observation

REPLAY_SUPPORTED_FRAMEWORKS: frozenset[str] = frozenset(
    {
        "langgraph",
        "openai-agents",
        "openai_agents",
        "claude-agent-sdk",
        "claude_agent_sdk",
    }
)

REPLAY_UNSUPPORTED_FRAMEWORKS: frozenset[str] = frozenset(
    {
        "crewai",
        "smolagents",
        "transformers_agents",
        "autogen",
        "ag2",
        "dspy",
        "llama_index",
        "haystack",
        "pydantic_ai",
        "google_adk",
        "aws_strands",
        "litellm",
        # MCP-as-instrumentation per §16 Q-12: the protocol carries tool
        # calls but Stage-2 replay requires an agent loop the MCP layer
        # alone doesn't own. Surface honestly as unsupported.
        "mcp",
    }
)


def canonical_framework(framework: str | None) -> str | None:
    """Canonical registry key for a framework tag.

    Lower-cased with hyphens and spaces folded to underscores, so
    ``"openai-agents"``, ``"OpenAI-Agents"`` and ``"openai_agents"`` all map
    to the key the replay drivers register under (``"openai_agents"``).
    ``None`` / blank → ``None``.
    """
    if framework is None:
        return None
    key = framework.strip().lower().replace("-", "_").replace(" ", "_")
    return key or None


def _framework_for(observation: Observation) -> str | None:
    """Best-effort framework identification from observation metadata.

    Returns the canonical key (see :func:`canonical_framework`).
    """
    md = observation.metadata or {}
    for key in ("framework", "openinference.framework", "hfao.framework"):
        canonical = canonical_framework(md.get(key))
        if canonical:
            return canonical
    # Fall back to span name prefixes the instrumentations emit, e.g.
    # ``crewai.task``, ``langgraph.node``, ``openai-agents.run``.
    name = observation.name or ""
    if "." in name:
        prefix = canonical_framework(name.split(".", 1)[0])
        if prefix is not None and (
            prefix in REPLAY_SUPPORTED_FRAMEWORKS
            or prefix in REPLAY_UNSUPPORTED_FRAMEWORKS
        ):
            return prefix
    return None


def is_replay_supported(framework: str | None) -> bool:
    """Return ``True`` iff ``framework`` is in the replay-supported registry."""
    canonical = canonical_framework(framework)
    if canonical is None:
        return False
    return canonical in REPLAY_SUPPORTED_FRAMEWORKS


def replay_supported_for_observations(observations: list[Observation]) -> bool:
    """Return True iff *any* observation in the trace is from a replay-supported
    framework.

    This is a trace-level summary only. It must **not** be stamped on
    individual edges: each edge's ``replay_supported`` comes from its target
    observation's framework (``is_replay_supported(framework_of(target))``).

    A multi-framework trace where at least one agent is LangGraph (say) can
    still benefit from counterfactual replay at that node; we surface the flag
    optimistically as long as one supported framework is present. The Stage 2
    runner is responsible for selecting only replay-compatible candidates.

    Returns ``False`` when no framework metadata is present anywhere in the
    trace (honest default).
    """
    for o in observations:
        fw = _framework_for(o)
        if fw is not None and fw in REPLAY_SUPPORTED_FRAMEWORKS:
            return True
    return False


def framework_of(observation: Observation) -> str | None:
    """Public alias of the framework resolver (used by Stage 3 evidence text)."""
    return _framework_for(observation)


__all__ = [
    "REPLAY_SUPPORTED_FRAMEWORKS",
    "REPLAY_UNSUPPORTED_FRAMEWORKS",
    "canonical_framework",
    "framework_of",
    "is_replay_supported",
    "replay_supported_for_observations",
]
