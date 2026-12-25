# Data model

HFAO has one canonical schema (SPEC §4). Every span, whatever convention it
arrived in, becomes an `Observation`; everything else hangs off observations
and traces. The structs are [msgspec](https://jcristharif.com/msgspec/)
`Struct`s in `packages/hfao/schema/`.

## Hierarchy

```
workspace
  └── project
        └── trace
              └── observation
```

A **workspace** owns projects and API keys. A **project** is the isolation
boundary for data: every row in the hot tier carries a `project_id`. A
**trace** is not a stored object — it is the set of observations sharing a
`trace_id`. Workspaces and projects live in the control plane; observations,
scores and causal edges live in the hot tier.

`project_id` on an observation is a free string taken from the span (see
[Ingest](../ingest.md#project-resolution)). Ingest checks it against the control
plane only when [API keys](../ingest.md#authentication) are in use. The MCP server and the dataset/prompt/monitor tables do
require a matching `projects` row.

## Observation

`hfao.schema.events.Observation` — one row per span.

| Group | Fields |
| :-- | :-- |
| Identity | `project_id`, `trace_id`, `observation_id`, `parent_observation_id` |
| Context | `session_id`, `user_id`, `environment` (default `"production"`), `release` |
| What | `name`, `type`, `level` (`DEFAULT` / `DEBUG` / `WARNING` / `ERROR`) |
| When | `start_time`, `end_time`, `duration_ms` |
| Status | `status` (`ok` / `error` / `unset`), `status_message` |
| Payload | `input`, `output` (strings, usually JSON), `input_ref`, `output_ref` |
| Generation | `model`, `model_parameters` (`dict[str, str]`), `usage`, `cost` |
| Tools | `tool_definitions`, `tool_calls` (list of `ToolCall`), `tool_call_names` |
| Agent | `agent_id`, `agent_role`, `handoff_target_agent_id` |
| Prompt link | `prompt_name`, `prompt_version`, `prompt_label` |
| Free-form | `metadata` (`dict[str, str]`), `tags` (`list[str]`) |
| Bookkeeping | `event_version` (default `1`), `ingested_at` |

`type` is one of:

`AGENT` · `GENERATION` · `TOOL` · `RETRIEVAL` · `EMBEDDING` · `EVAL` ·
`GUARDRAIL` · `HANDOFF` · `SPAN` · `EVENT`

Nested structs:

- `TokenUsage` — `prompt_tokens`, `completion_tokens`, `cache_read_tokens`,
  `cache_creation_tokens`, `total_tokens` (all default `0`).
- `CostBreakdown` — `input_cost_usd`, `output_cost_usd`, `total_cost_usd`
  (all default `0.0`).
- `ToolCall` — `id`, `name`, `arguments` (a JSON string), optional `result`
  and `error`.

In storage the nested structs are flattened into columns
(`prompt_tokens`, …, `total_cost_usd`), and `tool_calls` is stored as a list of
JSON strings.

### Versioning and dedup

The hot-tier primary key is
`(project_id, trace_id, observation_id, event_version)`. Writing the same
observation again with a higher `event_version` adds a row; readers use the
`events_current` view (DuckDB) or `ReplacingMergeTree(event_version)`
(ClickHouse) to see only the latest version.

```python
from datetime import datetime, timezone

import msgspec

from hfao.schema.events import Observation, TokenUsage
from hfao.storage.duckdb_backend import DuckDBBackend

now = datetime.now(timezone.utc)
obs = Observation(
    project_id="demo",
    trace_id="t1",
    observation_id="o1",
    name="chat",
    type="GENERATION",
    model="gpt-4o-mini",
    usage=TokenUsage(prompt_tokens=12, completion_tokens=30, total_tokens=42),
    output="first answer",
    start_time=now,
    ingested_at=now,
)

# Structs round-trip through msgspec JSON.
wire = msgspec.json.encode(obs)
assert msgspec.json.decode(wire, type=Observation) == obs

backend = DuckDBBackend(":memory:")
backend.init_schema()
backend.write_events([obs])
# Re-ingest the same observation with a higher event_version: it supersedes.
backend.write_events([msgspec.structs.replace(obs, output="corrected answer", event_version=2)])

current = backend.get_trace("demo", "t1")
print(len(current), current[0].event_version, current[0].output)
print(backend.execute_readonly_sql("demo", "SELECT count(*) AS n FROM events"))
```

```text
1 2 corrected answer
[{'n': 2}]
```

The ingest normalizer gives every observation a higher `event_version` than the
one before, in steps of 16, starting from the time the process started. A span
sent again over OTLP therefore supersedes the stored one. Merging
[log messages](../ingest.md#logs) into a span uses the values in between.

### Large bodies

An `input` or `output` longer than the offload threshold (64 KiB by default) is
written to the body store; the column is set to an empty string and
`input_ref` / `output_ref` holds the URI. SQL sees the empty string. See
[Storage](../storage.md#body-offload).

## Score

`hfao.schema.scores.Score` — a judgement attached to a trace or to one
observation.

| Field | Notes |
| :-- | :-- |
| `project_id`, `trace_id` | required |
| `observation_id` | `None` scores the whole trace |
| `name` | e.g. `exact_match`, `helpfulness` |
| `value` / `string_value` | numeric and/or label |
| `source` | `ANNOTATION`, `LLM_JUDGE`, `HEURISTIC` or `EXTERNAL` |
| `comment`, `judge_model`, `annotator_id` | provenance |
| `calibration_bias` | default `0.0`; see [Evals](../evals.md#judge-calibration) |
| `eval_run_id` | set by the eval and experiment runners |
| `timestamp` | required |

Scores from every source share one table: ingest-time `gen_ai.evaluation.result`
events, the MCP `score_observation` tool, and the eval and experiment runners.

## CausalEdge

`hfao.schema.causal.CausalEdge` — one hypothesis about how two observations in
a trace relate.

| Field | Notes |
| :-- | :-- |
| `source_observation_id`, `target_observation_id` | equal for a `DECISIVE_ERROR` |
| `edge_type` | `DATAFLOW`, `HANDOFF`, `TOOL_DEPENDENCY`, `PROMPT_CONDITIONING`, `DECISIVE_ERROR` |
| `confidence` | 0.0 – 1.0 |
| `method` | `STATIC`, `COUNTERFACTUAL_REPLAY`, `LLM_JUDGE`, `SPECTRUM` |
| `evidence` | human-readable explanation |
| `replay_supported` | whether the framework can be replayed |
| `judge_model`, `computed_at` | provenance |

No code path emits `SPECTRUM`; it is reserved in the type. The primary key is
`(project_id, trace_id, source, target, method)`, and re-running attribution
replaces the edges of the stages that ran. See
[Causal attribution](../causal/index.md).

## Control-plane objects

These live in the control plane (SQLite or Postgres) and are read and written through
`hfao.storage.control_plane.ControlPlane`, which returns plain dictionaries.

| Struct | Module | Purpose |
| :-- | :-- | :-- |
| `Dataset`, `DatasetItem` | `schema/datasets.py` | Eval inputs. An item can carry `source_trace_id` / `source_observation_id`. |
| `PromptVersion`, `PromptLabel` | `schema/prompts.py` | Immutable numbered versions; a label such as `production` is a movable pointer to a version. |
| `AnnotationQueue`, `AnnotationItem` | `schema/annotations.py` | Human review queues with a `filter_query` and a `score_schema`. |
| `Monitor`, `Alert` | `schema/monitors.py` | A frozen SQL query with a threshold, and the record of one breach. |
| `RetentionPolicy` | `schema/retention.py` | Per-project `hot_days` / `warm_days` / `bodies_days`. |
| `EvalRun` | `schema/eval_runs.py` | Summary of one offline eval run. Returned by the runner; not persisted. |
| `ExperimentDefinition`, `Experiment`, `Variant`, `Pairing`, `Verdict`, `ExperimentRun` | `schema/experiments.py` | See [Experiments](../experiments.md). |
| `Insight` | `schema/insights.py` | A detected anomaly. Append-only. |
| `Subscription` | `schema/subscriptions.py` | A routing rule for insights and alerts. |

The control plane also holds `workspaces`, `projects`, `api_keys`, `users` and an
`audit_log` table; see [Auth & RBAC](../auth.md).

## Hot-tier tables

Both backends create the same four tables with the same column names:

| Table | Contents |
| :-- | :-- |
| `events` | Observations, flattened. `events_current` is the deduplicated view in DuckDB. |
| `scores` | Scores. |
| `causal_edges` | Causal edges. |
| `cost_daily` | Rollup by `(project_id, date, user_id, agent_id, model, prompt_name)`; see [Cost](../cost.md). |

Primary-key columns never hold `NULL`: a trace-level score is stored with
`observation_id = ''`, and the cost rollup uses empty strings for missing
dimensions. The DDL is in `packages/hfao/storage/ddl/duckdb.sql` and
`clickhouse.sql`.

## Parquet layout

`hfao parquet export` writes one Parquet file per hour containing the
`events_current` rows for that hour, under:

```
project_id={project}/year={YYYY}/month={MM}/day={DD}/hour={HH}/part-0.parquet
```

The project id is percent-encoded (`org/app` becomes `project_id=org%2Fapp`).

This is the partition convention from SPEC §4.4. See
[Retention & warm tier](../retention.md#warm-tier).
