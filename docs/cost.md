# Cost

HFAO stores a cost per observation and rolls costs up by day (SPEC §8.3).

!!! warning "HFAO does not price tokens"
    There is no model price table in the tree. The OTLP normalizer always
    leaves `cost` empty — the OTel GenAI and OpenInference conventions it reads
    carry token counts but no cost — so **spans ingested over OTLP have a cost
    of zero**. Costs appear only on observations whose `cost` was set by the
    code that wrote them. The `hfao seed` and `hfao ingest send` demo commands
    attach a made-up cost for exactly that reason; those figures are random
    numbers, not prices. How cost should be derived is SPEC §16 Q-43 (pending).

!!! note "What was run"
    The example below was executed on DuckDB. The ClickHouse materialized view
    was not run.

## Where cost lives

Each [`Observation`](concepts/data-model.md#observation) has a `cost` struct
with `input_cost_usd`, `output_cost_usd` and `total_cost_usd`, and a `usage`
struct with token counts. To record real costs today, write observations
through a storage backend with `cost` filled in from your own price data.

## The daily rollup

`cost_daily` aggregates the current version of every observation by

```text
(project_id, date, user_id, agent_id, model, prompt_name)
```

into `total_cost_usd`, `total_tokens` and `call_count`. Missing dimension
values are stored as empty strings.

| Backend | How the rollup is maintained |
| :-- | :-- |
| DuckDB | `refresh_cost_rollup()` deletes and rebuilds the whole `cost_daily` table from `events_current`. |
| ClickHouse | `cost_daily_mv` is a materialized view; `refresh_cost_rollup()` is a no-op. |

!!! warning "On DuckDB the rollup is only as fresh as your last refresh"
    `hfao.compute.cost.CostRollupWorker` refreshes every 60 seconds, but no
    shipped entrypoint starts it. Until you call `cost.refresh(backend)` (or
    run the worker yourself), `cost_daily` is empty, and everything that reads
    it — `backend.cost_rollup`, the MCP tool `get_cost_by`, the cockpit's
    Costs tab — returns nothing.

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
print(cost.refresh(backend).row_count, "rollup rows")
for row in backend.cost_rollup(
    "demo", date_from=now - timedelta(days=1), date_to=now + timedelta(days=1), group_by=["model"]
):
    # Float sums depend on aggregation order; round for display.
    print({**row, "total_cost_usd": round(row["total_cost_usd"], 6)})
```

```text
2 rollup rows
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
- SQL over `cost_daily` through `hfao query` or `execute_readonly_sql`.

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
