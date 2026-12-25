"""SPEC §16 resolutions on the ingest plane: Q-54, Q-55, Q-56, Q-58 and Q-61."""

from __future__ import annotations

import logging
from datetime import datetime, timezone

import pytest
from hfao.ingest.flush import bisect_rows
from hfao.ingest.normalize import normalize
from hfao.ingest.prices import ModelPrice
from hfao.schema.otlp import Span

_T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


# --------------------------------------------------------------------------
# Q-54 — cached tokens reported outside the prompt count
# --------------------------------------------------------------------------

_PRICE = ModelPrice(
    input_per_mtok=3.0, output_per_mtok=15.0, cache_read_per_mtok=0.3, cache_write_per_mtok=3.75
)
_USAGE_ATTRS = {
    "otel": {
        "prompt": "gen_ai.usage.input_tokens",
        "completion": "gen_ai.usage.output_tokens",
        "read": "gen_ai.usage.cache_read.input_tokens",
        "write": "gen_ai.usage.cache_creation.input_tokens",
        "total": "gen_ai.usage.total_tokens",
    },
    "openinference": {
        "prompt": "llm.token_count.prompt",
        "completion": "llm.token_count.completion",
        "read": "llm.token_count.prompt_details.cache_read",
        "write": "llm.token_count.prompt_details.cache_write",
        "total": "llm.token_count.total",
    },
}
_KIND = {
    "otel": {"gen_ai.operation.name": "chat", "gen_ai.request.model": "m"},
    "openinference": {"openinference.span.kind": "LLM", "llm.model_name": "m"},
}


@pytest.mark.parametrize("convention", ["otel", "openinference"])
@pytest.mark.parametrize(
    ("tokens", "uncached"),
    [
        # prompt + completion + cached, of either kind or both: separate
        ({"read": 600, "write": 200, "total": 1_900}, 1_000),
        ({"read": 600, "total": 1_700}, 1_000),
        ({"write": 200, "total": 1_300}, 1_000),
        # any other total, or none: inside the prompt count
        ({"read": 600, "write": 200, "total": 1_100}, 200),
        ({"read": 600, "write": 200, "total": 1_700}, 200),
        ({"read": 600, "write": 200, "total": 1_901}, 200),
        ({"read": 600, "write": 200}, 200),
        # nothing cached
        ({"total": 1_100}, 1_000),
        ({"total": 5_000}, 1_000),
        ({}, 1_000),
    ],
)
def test_the_reported_total_tells_whether_cached_tokens_are_separate(
    convention: str, tokens: dict[str, int], uncached: int
) -> None:
    sent = {"prompt": 1_000, "completion": 100, **tokens}
    names = _USAGE_ATTRS[convention]
    span = Span(
        trace_id="a" * 32,
        span_id="b" * 16,
        name="chat",
        start_time=_T0,
        attributes={**_KIND[convention], **{names[k]: v for k, v in sent.items()}},
    )
    [obs] = normalize(span, prices={"m": _PRICE})
    read, write = sent.get("read", 0), sent.get("write", 0)
    expected = (uncached * 3.0 + read * 0.3 + write * 3.75) / 1_000_000
    assert obs.cost.input_cost_usd == pytest.approx(expected)
    assert obs.cost.output_cost_usd == pytest.approx(100 * 15.0 / 1_000_000)
    # Only the cost depends on it: the usage is stored as reported.
    usage = obs.usage
    assert (usage.prompt_tokens, usage.cache_read_tokens) == (1_000, read)
    assert usage.cache_creation_tokens == write
    assert usage.total_tokens == sent.get("total", 1_100)
