"""One call, four attribute generations, one canonical observation."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pytest

from hfao.ingest.normalize import normalize
from hfao.schema.otlp import Span, SpanEvent

NOW = datetime.now(timezone.utc)

GENERATIONS: dict[str, tuple[dict[str, Any], dict[str, dict[str, Any]]]] = {
    "current": (
        {
            "gen_ai.operation.name": "chat",
            "gen_ai.provider.name": "openai",
            "gen_ai.usage.input_tokens": 120,
            "gen_ai.usage.output_tokens": 30,
            "gen_ai.input.messages": "hi",
            "gen_ai.output.messages": "yo",
        },
        {},
    ),
    "semconv_2024": (
        {
            "gen_ai.operation.name": "chat",
            "gen_ai.system": "openai",
            "gen_ai.usage.prompt_tokens": 120,
            "gen_ai.usage.completion_tokens": 30,
        },
        {
            "gen_ai.content.prompt": {"gen_ai.prompt": "hi"},
            "gen_ai.content.completion": {"gen_ai.completion": "yo"},
        },
    ),
    "openllmetry": (
        {
            "llm.request.type": "chat",
            "gen_ai.system": "openai",
            "gen_ai.usage.prompt_tokens": 120,
            "gen_ai.usage.completion_tokens": 30,
            "llm.usage.total_tokens": 150,
            "gen_ai.prompt.0.role": "user",
            "gen_ai.prompt.0.content": "hi",
            "gen_ai.completion.0.role": "assistant",
            "gen_ai.completion.0.content": "yo",
        },
        {},
    ),
    "openinference": (
        {
            "openinference.span.kind": "LLM",
            "llm.token_count.prompt": 120,
            "llm.token_count.completion": 30,
            "input.value": "hi",
            "output.value": "yo",
        },
        {},
    ),
}


@pytest.mark.parametrize("generation", GENERATIONS)
def test_every_generation_keeps_type_tokens_and_content(generation: str) -> None:
    attrs, events = GENERATIONS[generation]
    [obs] = normalize(
        Span(
            trace_id="t",
            span_id="s",
            name="openai.chat",
            start_time=NOW,
            end_time=NOW,
            attributes=attrs,
            events=[SpanEvent(name=n, timestamp=NOW, attributes=a) for n, a in events.items()],
        )
    )
    assert obs.type == "GENERATION"
    assert (obs.usage.prompt_tokens, obs.usage.completion_tokens, obs.usage.total_tokens) == (
        120,
        30,
        150,
    )
    assert "hi" in (obs.input or "")
    assert "yo" in (obs.output or "")
    if generation != "openinference":
        assert obs.model_parameters["system"] == "openai"
