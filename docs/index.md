# HFAO — Hugging Face Agent Observatory

HFAO is an open-source (Apache-2.0) observability backend for LLM agents. Agent
code emits standard OpenTelemetry spans; HFAO normalizes them into one canonical
schema, stores them, analyses them, and makes the result queryable from a
terminal, a web cockpit, and any MCP client.

```python
import hfao

hfao.init(project="my-agent")
```

`hfao.init()` sets up an OpenTelemetry `TracerProvider` that exports OTLP/HTTP
to an HFAO ingest endpoint and instruments the OpenInference packages it finds
installed. [Getting started](getting-started.md) walks through a full run from a
source checkout.

!!! warning "Status: source checkout only, with known gaps"
    HFAO is not published to PyPI and no version has been tagged or released.
    The container images and the Helm chart have not been run for these docs.
    [Known limitations](known-limitations.md) lists the gaps, and the design
    questions that are still open. Read that page before planning a deployment.

## The three pillars

The design is organised around three choices (SPEC §1.1).

### 1. Standards-native ingest

HFAO has no wire format of its own. The ingest endpoint accepts OTLP, and the
normalizer maps two attribute conventions onto the canonical schema:

- **OpenTelemetry GenAI** semantic conventions (`gen_ai.*`)
- **OpenInference** (`openinference.span.kind`, `llm.*`, `tool.*`, …)

Anything else is stored as a generic span. If your agent already exports OTLP,
pointing the exporter at HFAO is the whole integration. See
[Ingest & wire protocol](ingest.md) for the exact attribute mapping.

### 2. MCP-native queryability

Traces, scores, causal edges, costs, prompts, insights and routing
subscriptions are exposed as [Model Context Protocol](https://modelcontextprotocol.io/)
tools, so an MCP client — including the agent being debugged — can query them.
See [MCP server](mcp.md) and the generated [tool reference](reference/mcp-tools.md).

### 3. Closed eval-trace loop

Traces, dataset items, evaluator scores, monitors and alerts live in one system
with one schema. A dataset item can record the trace it came from; an eval run
writes scores that share the `scores` table with ingest-time and human scores;
a monitor is a SQL query over the same tables. See
[Evals & CI gates](evals.md), [Experiments](experiments.md) and
[Monitors](monitors.md).

Causal attribution and the experiment primitive are features built inside these
pillars, not pillars themselves. Causal attribution in particular produces
**hypotheses, not verdicts** — see [Causal attribution](causal/index.md).

## What is in the repository

| Area | Module | Page |
| :-- | :-- | :-- |
| SDK (`init`, `session`, `observe`, `score`, `prompt`) | `hfao.sdk` | [Framework integrations](integrations/index.md) |
| OTLP parsing, normalization, redaction, body offload | `hfao.ingest` | [Ingest & wire protocol](ingest.md) |
| Canonical structs | `hfao.schema` | [Data model](concepts/data-model.md) |
| DuckDB and ClickHouse backends, SQLite or Postgres control plane | `hfao.storage` | [Storage & deployment shapes](storage.md) |
| Causal attribution (static, replay, judge) | `hfao.compute.causal` | [Causal attribution](causal/index.md) |
| Evaluators, offline runner, gates | `hfao.compute.eval` | [Evals & CI gates](evals.md) |
| Experiment runner and paired statistics | `hfao.compute.eval.experiments` | [Experiments](experiments.md) |
| Cost rollups | `hfao.compute.cost` | [Cost](cost.md) |
| Monitors and alerts | `hfao.compute.monitor` | [Monitors](monitors.md) |
| Anomaly detection and routing | `hfao.compute.anomaly`, `hfao.compute.routing` | [Insights & routing](insights.md) |
| `hfao up` and `hfao worker` | `hfao.services`, `hfao.compute.worker` | [Storage & deployment shapes](storage.md#deployment-shapes) |
| Retention and Parquet export | `hfao.compute.retention`, `hfao parquet export` | [Retention & warm tier](retention.md) |
| MCP server | `hfao.mcp_server` | [MCP server](mcp.md) |
| Gradio cockpit | `apps/cockpit/cockpit.py` | [Cockpit](cockpit.md) |
| API keys, users, roles, OIDC, HF OAuth helpers | `hfao.auth` | [Auth & RBAC](auth.md) |
| `hfao` command | `hfao.cli` | [CLI reference](reference/cli.md) |

## How these docs were written

Each page describes what the code in this repository does, and says so where
that differs from `SPEC.md`. Code samples were executed against this checkout
before being pasted in, and the output shown is the output they produced. Where
something could not be run in the environment the docs were built in — anything
needing a model API key, a container runtime, a Kubernetes cluster or Hugging
Face Hub access — the page says it was not run.

`SPEC.md` at the repository root remains the design's source of truth; section
references such as "§8.1" point there.
