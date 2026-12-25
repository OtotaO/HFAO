# Cost

HFAO stores a cost per observation and rolls costs up by day (SPEC §8.3).

!!! warning "HFAO ships no prices"
    Without a [price file](#price-file) or a cost sent by the client, a call is
    stored with a cost of zero. The `hfao seed` and `hfao ingest send` demo
    commands attach random figures, not prices.

!!! note "What was run"
    The examples below were executed on DuckDB.

## Where cost lives

Each [`Observation`](concepts/data-model.md#observation) has a `cost` struct
with `input_cost_usd`, `output_cost_usd` and `total_cost_usd`, and a `usage`
struct with token counts. For a span received over OTLP, the first that applies
is used:

1. **Sent by the client** — OpenInference `llm.cost.prompt`,
   `llm.cost.completion` and `llm.cost.total` are stored as sent. Without a
   total, it is the sum of the other two. Values that are negative, not finite
   or not numeric are ignored.
2. **Computed** — from the token counts and the price file, for `GENERATION`
   and `EMBEDDING` spans only. Agent and chain spans repeat the token totals of
   the calls below them.
3. **Zero.**

The cockpit's Costs tab says how many calls in the window are unpriced: model
calls with tokens and a cost of zero. A model you priced at 0 counts as
unpriced too. `get_cost_by` and Ask HFAO do not show that number.

## Price file

`HFAO_PRICES_PATH` names a JSON file with one entry per model, in USD per
million tokens. The key must equal the stored model name exactly; the Costs tab
grouped by `model` shows those names. `input_per_mtok` and `output_per_mtok` are
required, the two cache rates are optional.

```python
from datetime import datetime, timezone
from pathlib import Path

from hfao.ingest.normalize import normalize
from hfao.ingest.prices import load_prices
from hfao.schema.otlp import Span

Path("prices.json").write_text(
    """{
  "my-model": {
    "input_per_mtok": 3.0,
    "output_per_mtok": 15.0,
    "cache_read_per_mtok": 0.3,
    "cache_write_per_mtok": 3.75
  },
  "my-embedder": {"input_per_mtok": 0.1, "output_per_mtok": 0}
}"""
)

span = Span(
    trace_id="a" * 32,
    span_id="b" * 16,
    name="chat",
    start_time=datetime.now(timezone.utc),
    attributes={
        "gen_ai.operation.name": "chat",
        "gen_ai.request.model": "my-model",
        "gen_ai.usage.input_tokens": 10_000,
        "gen_ai.usage.cache_read.input_tokens": 8_000,
        "gen_ai.usage.output_tokens": 1_000,
    },
)
[o] = normalize(span, prices=load_prices("prices.json"))
print(f"{o.cost.input_cost_usd:.4f} {o.cost.output_cost_usd:.4f} {o.cost.total_cost_usd:.4f}")
```

```text
0.0084 0.0150 0.0234
```

The numbers are examples, not anyone's prices. Of the 10,000 input tokens, 8,000
came from the cache and are charged at the cache rate, the other 2,000 at the
input rate. Without a cache rate, cached tokens are charged at the input rate.

Some clients count cached tokens beside the input tokens, as the Anthropic API
does. HFAO then charges them on top. It recognises this when the reported total
equals input + output + cached (reads and writes), or when there are more cached
than input tokens. Without a total that shows it, cached tokens are taken to be
part of the input, and such a client is charged too little.

The ingest server reads the file once, at start-up, and does not start if the
file is missing, is not valid JSON, has an unknown field or a negative rate:

```text
ValueError: HFAO_PRICES_PATH: cannot use price file '/…/bad.json': Object contains unknown field `input` - at `$[...]`
```

Prices apply to calls ingested from then on. Stored calls are not repriced.

## The daily rollup

`cost_daily` aggregates the current version of every observation by

```text
(project_id, date, user_id, agent_id, model, prompt_name)
```

into `total_cost_usd`, `total_tokens` and `call_count`. Missing dimension
values are stored as empty strings.

| Backend | How the rollup is maintained |
| :-- | :-- |
| DuckDB | `refresh_cost_rollup()` rebuilds `cost_daily` from `events_current` for the dates still in the hot tier. |
| ClickHouse | `cost_rollup` aggregates the latest version of each event when asked; `refresh_cost_rollup()` is a no-op. Do not read costs from `cost_daily_mv` in your own SQL: it counts every version of an event that was written again. |

Daily totals are kept when [retention](retention.md) deletes the events. A date
that is only partly deleted keeps its complete total. Events that arrive later for
a deleted date are added to its total. HFAO cannot tell whether it has seen them
before: an event that is delivered again after its retention period is counted
again.

On DuckDB the [background workers](storage.md#background-workers) in `hfao up`
refresh the rollup every 60 seconds, so `backend.cost_rollup`, the MCP tool
`get_cost_by` and the cockpit's Costs tab can be a minute behind. In your own
scripts call `cost.refresh(backend)`.

## Example

Ten observations with explicit costs, split across two models; three of them
errors. (The same script continues on the [Monitors](monitors.md) page.)

```python
from datetime import datetime, timedelta, timezone

from hfao.compute import cost
from hfao.compute.monitor import KeywordTemplateGenerator, MonitorEngine, create_monitor
from hfao.schema.events import CostBreakdown, Observation
from hfao.storage.control_plane import ControlPlane
from hfao.storage.duckdb_backend import DuckDBBackend

now = datetime.now(timezone.utc)
backend = DuckDBBackend(":memory:")
backend.init_schema()
backend.write_events(
    [
        Observation(
            project_id="demo",
            trace_id=f"t{i}",
            observation_id=f"o{i}",
            name="chat",
            type="GENERATION",
            model="model-a" if i % 2 else "model-b",
            user_id="alice",
            status="error" if i < 3 else "ok",
            cost=CostBreakdown(total_cost_usd=0.01 * (i + 1)),
            start_time=now - timedelta(minutes=i),
            ingested_at=now,
        )
        for i in range(10)
    ]
)
```

```python
cost.refresh(backend)
for row in backend.cost_rollup(
    "demo", date_from=now - timedelta(days=1), date_to=now + timedelta(days=1), group_by=["model"]
):
    # Float sums depend on aggregation order; round for display.
    print({**row, "total_cost_usd": round(row["total_cost_usd"], 6)})
```

```text
{'model': 'model-a', 'total_cost_usd': 0.3, 'total_tokens': 0, 'call_count': 5}
{'model': 'model-b', 'total_cost_usd': 0.25, 'total_tokens': 0, 'call_count': 5}
```

## Querying

`backend.cost_rollup(project_id, date_from=…, date_to=…, group_by=[…])`
accepts any subset of `date`, `user_id`, `agent_id`, `model`, `prompt_name`
for `group_by`; any other column raises `ValueError`. An empty `group_by`
groups by date.

The same query is available as:

- the MCP tool [`get_cost_by`](reference/mcp-tools.md)
  (`project`, `group_by`, `window` such as `7d`);
- the cockpit's **Costs** tab (a group-by selector and a window box);
- SQL over `cost_daily` through `execute_readonly_sql`.

`prompt_name` is only populated on observations that carry it: set by
`hfao.prompt()` in the SDK (the normalizer reads the `hfao.prompt.*`
attributes, see [Ingest](ingest.md#prompt-fields)) or written directly with
it set.

## Cost in evals and monitors

- The `cost_per_call` [evaluator](evals.md#built-in-evaluators) scores
  `metadata["cost_usd"]` on a dataset item against a budget.
- A [monitor](monitors.md) whose description mentions "cost" sums
  `total_cost_usd` over its window. It reads `events_current` directly, so it
  does not depend on the rollup being fresh.
- The `cost_anomaly` [insight](insights.md) kind is defined in the schema, but no
  detector in the tree emits it. A cost spike found by the default
  `cost_per_hour` probe is reported as a `trend_shift`.
