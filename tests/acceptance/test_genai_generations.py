"""One call, four attribute generations, one canonical observation."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from hfao.config import HFAOConfig
from hfao.ingest.buffer import MemoryBuffer
from hfao.ingest.normalize import normalize
from hfao.ingest.prices import ModelPrice
from hfao.ingest.server import IngestWriter, create_app
from hfao.schema.events import Observation
from hfao.schema.otlp import Span, SpanEvent
from hfao.storage.duckdb_backend import DuckDBBackend
from starlette.testclient import TestClient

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


def _normalize(attrs: dict[str, Any]) -> Observation:
    [obs] = normalize(
        Span(
            trace_id="t",
            span_id="s",
            name="openai.chat",
            start_time=NOW,
            end_time=NOW,
            attributes={"gen_ai.system": "openai", **attrs},
            events=[],
        ),
        prices={"m": ModelPrice(input_per_mtok=1000, output_per_mtok=2000)},
    )
    return obs


@pytest.mark.parametrize(
    ("current", "expected"),
    [((None, None), (17, 9)), ((5, 3), (5, 3)), ((0, 0), (0, 0)), ((None, 0), (17, 0))],
)
def test_the_current_name_wins_even_when_it_is_zero(
    current: tuple[int | None, int | None], expected: tuple[int, int]
) -> None:
    names = ("gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens")
    attrs: dict[str, Any] = {k: v for k, v in zip(names, current, strict=True) if v is not None}
    attrs |= {"gen_ai.usage.prompt_tokens": 17, "gen_ai.usage.completion_tokens": 9}
    obs = _normalize(
        {"gen_ai.operation.name": "chat", "gen_ai.request.model": "m", **attrs}
    )
    assert (obs.usage.prompt_tokens, obs.usage.completion_tokens) == expected
    assert obs.usage.total_tokens == sum(expected)
    cost = (expected[0] * 1000 + expected[1] * 2000) / 1_000_000
    assert obs.cost.total_cost_usd == pytest.approx(cost)


def test_tool_calls_of_older_completions_are_kept() -> None:
    obs = _normalize(
        {
            "gen_ai.completion.0.role": "assistant",
            "gen_ai.completion.0.tool_calls.0.id": "c1",
            "gen_ai.completion.0.tool_calls.0.name": "search",
            "gen_ai.completion.0.tool_calls.0.arguments": '{"q": 1}',
        }
    )
    call = {"id": "c1", "function": {"name": "search", "arguments": '{"q": 1}'}}
    assert json.loads(obs.output or "") == [{"role": "assistant", "tool_calls": [call]}]


@pytest.mark.parametrize(
    "index", ["²", "9" * 5000, "-1", "", "x"], ids=["power", "long", "minus", "none", "x"]
)
def test_a_malformed_index_does_not_fail_the_request(index: str) -> None:
    attrs = {f"gen_ai.prompt.{index}.content": "a", "gen_ai.prompt.1.content": "b"}
    assert json.loads(_normalize(attrs).input or "") == [{"content": "b"}]


def test_older_names_survive_ingest_and_storage(tmp_path: Path) -> None:
    """The same through ``POST /v1/traces``, the writer and the database."""
    prices = tmp_path / "prices.json"
    prices.write_text('{"m": {"input_per_mtok": 1000, "output_per_mtok": 2000}}')
    older = {"gen_ai.usage.prompt_tokens": 17, "gen_ai.usage.completion_tokens": 9}
    zero = {"gen_ai.usage.input_tokens": 0, "gen_ai.usage.output_tokens": 0}
    cases: dict[str, tuple[dict[str, int], int, float]] = {
        "older": (older, 26, 0.035),
        "zero": (older | zero, 0, 0.0),
        "missing": ({}, 0, 0.0),
    }
    spans = [
        {
            "traceId": f"{n:032x}", "spanId": f"{n:016x}", "name": name,
            "startTimeUnixNano": "1798000000000000000", "endTimeUnixNano": "1798000001000000000",
            "attributes": [
                {"key": "gen_ai.operation.name", "value": {"stringValue": "chat"}},
                {"key": "gen_ai.request.model", "value": {"stringValue": "m"}},
                *({"key": k, "value": {"intValue": str(v)}} for k, v in usage.items()),
            ],
        }
        for n, (name, (usage, _, _)) in enumerate(cases.items(), 1)
    ]
    backend, buffer = DuckDBBackend(":memory:"), MemoryBuffer()
    backend.init_schema()
    config = HFAOConfig(
        project="p", bodies_path=str(tmp_path / "bodies"), prices_path=str(prices)
    )
    writer = IngestWriter(backend, buffer)
    with TestClient(create_app(backend=backend, buffer=buffer, config=config)) as client:
        writer.start()
        body = {"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}
        assert client.post("/v1/traces", json=body).status_code == 200
        writer.stop()
    for n, (_, total, cost) in enumerate(cases.values(), 1):
        [stored] = backend.get_trace("p", f"{n:032x}")
        assert stored.usage.total_tokens == total
        assert stored.cost.total_cost_usd == pytest.approx(cost)
    backend.close()
