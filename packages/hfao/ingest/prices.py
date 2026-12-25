"""Cost of ingested model calls (SPEC §4.1 ``CostBreakdown``, §16 Q-43).

A cost the client sent (OpenInference ``llm.cost.*``) is stored as sent.
Otherwise the cost comes from the token counts and the operator's price file,
a JSON object of model name → USD per million tokens::

    {"my-model": {"input_per_mtok": 3.0, "output_per_mtok": 15.0,
                  "cache_read_per_mtok": 0.3, "cache_write_per_mtok": 3.75}}

The two cache rates are optional: without one, those tokens are charged at the
input rate. HFAO ships no prices, because they would go stale silently.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any

import msgspec

from hfao.schema.events import CostBreakdown, ObservationType, TokenUsage

_Rate = Annotated[float, msgspec.Meta(ge=0)]


class ModelPrice(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """USD per million tokens."""

    input_per_mtok: _Rate
    output_per_mtok: _Rate
    cache_read_per_mtok: _Rate | None = None
    cache_write_per_mtok: _Rate | None = None


PriceTable = Mapping[str, ModelPrice]


def load_prices(path: str | None) -> PriceTable:
    """Read and validate ``HFAO_PRICES_PATH``; no path means no prices."""
    if path is None:
        return {}
    try:
        return msgspec.json.decode(Path(path).read_bytes(), type=dict[str, ModelPrice])
    except (OSError, UnicodeDecodeError, msgspec.DecodeError) as e:
        raise ValueError(f"HFAO_PRICES_PATH: cannot use price file {path!r}: {e}") from e


# Only these are model calls. An AGENT or CHAIN span repeats the token totals
# of the calls below it, so pricing it too would charge them twice.
_PRICED_TYPES: frozenset[ObservationType] = frozenset(("GENERATION", "EMBEDDING"))


def cost_of(
    attrs: Mapping[str, Any],
    *,
    obs_type: ObservationType,
    model: str | None,
    usage: TokenUsage,
    prices: PriceTable,
) -> CostBreakdown:
    """Cost of one span: sent by the client, else computed, else zero."""
    sent_input = _usd(attrs.get("llm.cost.prompt"))
    sent_output = _usd(attrs.get("llm.cost.completion"))
    sent_total = _usd(attrs.get("llm.cost.total"))
    if sent_input is not None or sent_output is not None or sent_total is not None:
        parts = (sent_input or 0.0) + (sent_output or 0.0)
        return CostBreakdown(
            input_cost_usd=sent_input or 0.0,
            output_cost_usd=sent_output or 0.0,
            total_cost_usd=parts if sent_total is None else sent_total,
        )
    price = prices.get(model) if model and obs_type in _PRICED_TYPES else None
    if price is None:
        return CostBreakdown()
    read, write = usage.cache_read_tokens, usage.cache_creation_tokens
    cached = read + write
    # OTel GenAI and OpenInference both count cached tokens inside the prompt
    # count. A client counts them separately when its total says so (Q-54), or
    # when they are more than the prompt tokens they would have to be part of.
    separate = (
        usage.total_tokens == usage.prompt_tokens + usage.completion_tokens + cached
        or cached > usage.prompt_tokens
    )
    uncached = usage.prompt_tokens if separate else usage.prompt_tokens - cached
    rate = price.input_per_mtok
    read_rate = rate if price.cache_read_per_mtok is None else price.cache_read_per_mtok
    write_rate = rate if price.cache_write_per_mtok is None else price.cache_write_per_mtok
    input_cost = (uncached * rate + read * read_rate + write * write_rate) / 1_000_000
    output_cost = usage.completion_tokens * price.output_per_mtok / 1_000_000
    return CostBreakdown(
        input_cost_usd=input_cost,
        output_cost_usd=output_cost,
        total_cost_usd=input_cost + output_cost,
    )


def _usd(value: object) -> float | None:
    """A usable cost attribute, or None: negative, NaN and text are ignored."""
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        return None
    try:
        usd = float(value)
    except (ValueError, OverflowError):
        return None
    return usd if math.isfinite(usd) and usd >= 0 else None


__all__ = ["ModelPrice", "PriceTable", "cost_of", "load_prices"]
