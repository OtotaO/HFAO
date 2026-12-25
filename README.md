# HFAO — Hugging Face Agent Observatory

> Open-source, standards-native agent observability. OpenTelemetry GenAI + OpenInference on ingest, MCP-native query surface, closed eval-trace loop in a single system.

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![SPEC v1.0.0](https://img.shields.io/badge/SPEC-v1.0.0-green.svg)](SPEC.md)

HFAO is the observability backend agents debug *themselves* with. Point any framework — LangGraph, OpenAI Agents SDK, Claude Agent SDK, smolagents, CrewAI, AutoGen, DSPy, LlamaIndex, Haystack, raw `openai` / `anthropic` SDKs — at HFAO with one line, and get traces, scored evaluations, cost rollups, causal failure attribution, NL-defined monitors, and a Model Context Protocol surface every MCP client (Claude Desktop, Cursor, your own agent) can query.

```python
import hfao
hfao.init(project="my-agent")   # one line; auto-detects installed instrumentations
```

---

## The three pillars

Commercial agent-observability vendors (LangSmith, Langfuse, Phoenix, Braintrust, Weave, Helicone) cover tracing, datasets, evals and monitoring. HFAO aims to cover the same ground; it has not been benchmarked against them. What is different by construction is standards-native ingest, an MCP query surface, and a single-schema eval-trace loop. The three design choices below are what differentiate it (see [SPEC §1.1](SPEC.md), Q-9 resolution):

### 1. Standards-nativeness done right

Every span HFAO ingests speaks **OpenTelemetry GenAI** ([experimental semconv](https://opentelemetry.io/docs/specs/semconv/gen-ai/)) and/or **OpenInference**. No proprietary wire format. No SDK lock-in. If your agent is already emitting OTLP, you're already done — point the OTLP exporter at `http://localhost:4318/v1/traces` and HFAO normalizes both attribute namespaces into a canonical schema at ingest.

### 2. MCP-native queryability

Every observability primitive HFAO stores — traces, observations, scores, causal edges, costs, prompts, datasets — is queryable by any [MCP](https://modelcontextprotocol.io/) client. Boot up `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "hfao": {
      "url": "http://localhost:4319/mcp",
      "headers": { "Authorization": "Bearer hfao_pat_..." }
    }
  }
}
```

…and Claude can now ask `list_decisive_errors`, `get_causal_attribution`, `compare_runs`, `run_eval`, `get_cost_by` over your live traces. Your agent can debug yesterday's failure the same way you can. The MCP surface is documented in [SPEC §9.2](SPEC.md).

### 3. Closed eval-trace loop

Traces → dataset items → evaluator inputs → scores → monitor triggers → traces, in **one system with one schema**. A failed production trace can become a golden-set item from Python (`ControlPlane.add_dataset_item`) or from the cockpit's Trace detail "Add to dataset" control (`cockpit.write.add_dataset_item_from_trace`). The next eval run scores against it. A regression flips a monitor. The monitor's alert links back to the trace it's protecting against.

---

## What's in the box

### Insight surfaces

| Surface | What it produces | Lives in |
|---|---|---|
| **Causal attribution** ([§8.1](SPEC.md)) | Ranked decisive-error hypotheses per failing trace with confidence + evidence + per-edge `replay_supported` flag. *Hypotheses, not verdicts.* | `hfao.compute.causal` |
| **Eval engine** ([§8.2](SPEC.md)) | 8 built-in evaluators (`exact_match`, `regex_match`, `json_schema_match`, `levenshtein_ratio`, `llm_judge`, `latency_p95`, `cost_per_call`, `tool_use_correct`) + CI gates + judge calibration | `hfao.compute.eval` |
| **Cost rollups** ([§8.3](SPEC.md)) | Daily cost-per-(user, agent, model, prompt) pivot (the 60s refresh worker is not started by any entrypoint yet, §16 Q-28). A call's cost is the one the client sends, or is computed from [your own price file](docs/cost.md#price-file); HFAO ships no prices | `hfao.compute.cost` |
| **NL→SQL monitors** ([§8.4](SPEC.md)) | "Alert when error rate > 5% over 1h" → frozen SQL → threshold breach → webhook | `hfao.compute.monitor` |
| **Cockpit** ([§10](SPEC.md)) | Single-file Gradio UI: Home, Traces, Trace detail, Live tail, Datasets, Prompts, Evals, Annotations, Monitors, Costs, Insights, Settings, Ask HFAO | `apps/cockpit/cockpit.py` |
| **MCP server** ([§9](SPEC.md)) | FastMCP Streamable HTTP at `:4319/mcp` — read tools plus role-gated write tools; started separately ([docs/mcp.md](docs/mcp.md)) | `hfao.mcp_server` |
| **Retention** ([§6.4](SPEC.md)) | Per-project hot-tier + body purge, run with `hfao retention run` (the worker is not started by any entrypoint yet, §16 Q-28) | `hfao.compute.retention` |

### Deployment shapes

One codebase. Three shapes per [SPEC §6.1](SPEC.md):

| Shape | Hot tier | Control plane | Warm tier |
|---|---|---|---|
| **Single-file** — `PYTHONPATH=. uv run hfao up` from a source checkout ([Quickstart](#quickstart)) | DuckDB embedded | SQLite | manual Parquet export |
| **Docker Compose, DuckDB** — `docker compose up` | DuckDB embedded | SQLite | manual Parquet export |
| **Docker Compose, ClickHouse** — `docker compose -f docker-compose.yml -f docker-compose.clickhouse.yml up` | ClickHouse | Postgres | manual Parquet export |
| **Kubernetes** (Helm chart; no published images yet) | ClickHouse Cloud | managed Postgres | manual Parquet export |

A Postgres control plane needs the extra `hfao[postgres]` (`uv sync --extra postgres`).

The DuckLake catalog and automatic warm-tier sync arrive in v1.1 (§16 Q-13). Neither Compose shape has been run end to end. In the DuckDB shape the cockpit does not read the ingest container's database: it swaps the default `/data/hfao.duckdb` for `/app/hfao.duckdb` inside its own container, so it shows an empty, non-persistent store (§16 Q-25). See [docs/known-limitations.md](docs/known-limitations.md).

---

## Quickstart

> **Current state:** not published to PyPI, and the wheel does not include the cockpit (`apps/`), so run HFAO from a source checkout.

```bash
git clone https://github.com/OtotaO/HFAO.git && cd HFAO && uv sync
export HFAO_HOME="$PWD/.hfao" && mkdir -p "$HFAO_HOME"
export HFAO_PROJECT=my-agent                         # the cockpit's project; match hfao.init below
export HFAO_DUCKDB_PATH="$HFAO_HOME/hfao.duckdb"      # the /data defaults need root
export HFAO_CONTROL_PLANE_DSN="sqlite:///$HFAO_HOME/control.db"
export HFAO_BODIES_PATH="$HFAO_HOME/bodies"
uv run hfao migrate
uv run python -m hfao.ingest.server &       # OTLP/HTTP at :4318, a separate process
```

`hfao up` starts only the cockpit. OTLP ingest is its own process, and the HFAO MCP server (`:4319/mcp`) is started from Python as shown in [docs/mcp.md](docs/mcp.md). Whether one command should boot all three is pending (SPEC §16 Q-25, Q-28).

Set the paths explicitly: with the Appendix A default (`/data/hfao.duckdb`) ingest fails to open the file on a normal machine, and the cockpit silently swaps that default for `./hfao.duckdb`, so the two would not read the same data.

Then in your agent code:

```python
import hfao
hfao.init(project="my-agent")

# Your existing agent code — LangGraph, OpenAI Agents SDK, Claude Agent SDK,
# smolagents, CrewAI, AutoGen, DSPy, LlamaIndex, Haystack, raw openai / anthropic.
# Every span auto-flows through the OpenInference / OTel GenAI instrumentor
# already installed for your framework.
```

With the DuckDB backend only one process can hold the database file, and the ingest server holds it for as long as it runs. The cockpit and CLI commands open it per call and fail on the lock while ingest is up, so stop ingest before you look at the traces:

```bash
kill %1                                     # stop ingest; it holds the DuckDB lock
PYTHONPATH=. uv run hfao up --host 127.0.0.1   # cockpit at :7860 (Gradio; includes Gradio's MCP export)
```

### Before you expose it

A fresh install is open: ingest accepts unauthenticated writes, and the cockpit has no login. `hfao up` listens on `127.0.0.1` and refuses any other `--host` until a user exists; ingest listens on `0.0.0.0`.

```bash
uv run hfao user add alice --role owner     # asks for a password; restart `hfao up` afterwards
```

Ingest requires a key as soon as one API key has been issued. There is no command for that yet: [docs/mcp.md](docs/mcp.md#starting-it) shows how to issue one from Python. Set it as `HFAO_API_KEY` for your agents. Both use plain HTTP, so put TLS in front. See [docs/auth.md](docs/auth.md).

What is redacted before storage is chosen with `HFAO_REDACTION_PROFILE` ([docs/ingest.md](docs/ingest.md#redaction)). `hfao.init()` also sends the session id and project name to every MCP server your agent calls; `patch_mcp=False` turns that off ([docs/ingest.md](docs/ingest.md#mcp-and-a2a-context)).

End-to-end latency has not been benchmarked (SPEC §7.2 sets a 2s max batch age for the SDK exporter). [docs/getting-started.md](docs/getting-started.md) walks through the same steps with expected output.

### CI integration

```bash
hfao eval run goldens --evaluators exact_match,levenshtein_ratio \
    --gate "exact_match>=0.9"
# Exits 1 if the gate fails — drop into any CI workflow.
```

### Warm-tier export

```bash
hfao parquet export ./warm --from 2026-05-01 --to 2026-05-31 \
    --hf-bucket f8n-ai/hfao-warm
```

Shards are written locally as plain hive-partitioned Parquet under `<OUT>/project_id=…/year=…/month=…/day=…/hour=…/part-0.parquet` (only closed hours fully inside [from, to) are written). The project id is percent-encoded in the path (`org/app` becomes `project_id=org%2Fapp`). With `--hf-bucket NAME` the same relative paths are uploaded under `hfao/v1/events/` in a Hugging Face **dataset repository** named `NAME` (not yet an HF Bucket), readable with e.g. `read_parquet('…/**/*.parquet', hive_partitioning = true)`. There is no DuckLake catalog until the v1.1 auto-sync (SPEC §16 Q-13). `--to` defaults to now and `--from` to 7 days before `--to`; the export is DuckDB-only ([known limitations](docs/known-limitations.md#warm-tier-is-manual)).

### Retention

```bash
hfao retention set my-agent --hot-days 30 --bodies-days 90
hfao retention run                  # one-shot pass (no daemon entrypoint yet, §16 Q-28)
```

---

## Framework support

**Tier 1 — full acceptance coverage** (counterfactual replay for the first three needs a [registered driver and a resume key](docs/causal/index.md#stage-2--counterfactual-replay); it has not been run against the live frameworks):
LangGraph · OpenAI Agents SDK · Claude Agent SDK · smolagents · raw LLM SDKs (openai · anthropic · mistral · groq · bedrock · vertex · google-genai)

**Tier 2 — generic harness path** (counterfactual replay unsupported per §12.2):
CrewAI · AutoGen · DSPy · LlamaIndex · Haystack · Pydantic AI · Google ADK · AWS Strands · LiteLLM · MCP-as-instrumentation

Tier 2 frameworks land via a [shared harness](tests/acceptance/test_ac_12_tier2_harness.py) — community PRs adding a new instrumentor extend the harness's catalog rather than writing per-framework AC tests.

---

## Architecture

```
agent code              ─OTLP/HTTP→  Granian server (:4318)  ─→  normalize  ─→  buffer (in-memory, or Redis Streams)
                                                                                    │
                                                                                    ▼
DuckDB (single-binary) / ClickHouse (Docker / K8s)      ←──── batched writer
       │                          │                                                 │
       │                          │                                                 ▼
       ▼                          ▼                                       on-demand Parquet
Parquet warm tier            compute plane                                  (`hfao parquet export`,
(DuckLake in v1.1)        ┌──────────────────┐                              auto-sync in v1.1)
                          │ causal attribution (§8.1)
                          │ eval engine (§8.2)
                          │ cost rollups (§8.3)
                          │ monitor engine (§8.4)
                          │ retention (§6.4)
                          └──────────────────┘
                                                                                    │
                                                                                    ▼
cockpit (Gradio :7860)  ────────────────────────────────────────────────  MCP (:4319/mcp)
```

Storage is **protocol-abstracted** ([§6.2](SPEC.md)): every backend implements one `StorageBackend` protocol and no SQL is allowed outside `packages/hfao/storage/`. Swapping DuckDB → ClickHouse is a config flip, not a code change. The cockpit, MCP server, eval engine, monitor engine, retention worker all depend on the protocol, never on a concrete backend.

---

## Status

This repository is built against [SPEC.md](SPEC.md) v1.0.0:

| Milestone | Milestone target | What's done |
|---|---|---|
| **M1 — Walking skeleton** | `v0.1.0` | ✅ OTLP ingest, DuckDB hot tier, cockpit, MCP `list_traces`/`get_trace`, single-binary deploy |
| **M2 — Phase 1 feature parity + Experiment primitive** | `v0.5.0` | ✅ Causal attribution · eval engine · cost rollups · monitors · retention · Parquet export · experiment runner with paired statistics. The closed eval-trace loop is operational end-to-end. |
| **M3 — Phase 2 differentiation** | `v1.0.0` | ✅ Counterfactual replay (Stage 2), Helm chart, Compose shapes, examples · ⏳ deployment shapes not yet runnable end to end (§16 Q-25, Q-28) |

✅ = implemented on `main`. No version has been tagged, released or published yet. Known gaps between the code and SPEC.md are listed in [docs/known-limitations.md](docs/known-limitations.md).

The [§16 Open Questions](SPEC.md) ledger is the source of truth for every deviation from the original plan. Treat that file as the audit trail for "why does v1 look like this?"

---

## License

Apache-2.0. See [LICENSE](LICENSE).

The full design rationale lives in [SPEC.md](SPEC.md). Contributor onboarding: read [CLAUDE.md](CLAUDE.md) first — the "no spec deviation without a §16 entry" rule is the single most important constraint in this codebase.
