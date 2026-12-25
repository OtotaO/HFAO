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

Every observability primitive HFAO stores — traces, observations, scores, causal edges, costs, prompts, insights — is queryable by any [MCP](https://modelcontextprotocol.io/) client. `hfao up` serves them at `http://localhost:4319/mcp`; the client sends an API key ([Quickstart](#quickstart)):

```bash
claude mcp add --transport http hfao http://localhost:4319/mcp --header "Authorization: Bearer $HFAO_API_KEY"
```

Claude can then call `list_decisive_errors`, `get_causal_attribution`, `compare_runs`, `run_eval`, `get_cost_by` on your traces. Your agent can debug yesterday's failure the same way you can. The MCP surface is documented in [SPEC §9.2](SPEC.md).

### 3. Closed eval-trace loop

Traces → dataset items → evaluator inputs → scores → monitor triggers → traces, in **one system with one schema**. A failed production trace can become a golden-set item from Python (`ControlPlane.add_dataset_item`) or from the cockpit's Trace detail "Add to dataset" control (`cockpit.write.add_dataset_item_from_trace`). The next eval run scores against it. A regression flips a monitor. The monitor's alert links back to the trace it's protecting against.

---

## What's in the box

### Insight surfaces

| Surface | What it produces | Lives in |
|---|---|---|
| **Causal attribution** ([§8.1](SPEC.md)) | Ranked decisive-error hypotheses per failing trace, computed about two minutes after it arrives, with confidence + evidence + per-edge `replay_supported` flag. *Hypotheses, not verdicts.* | `hfao.compute.causal` |
| **Eval engine** ([§8.2](SPEC.md)) | 8 built-in evaluators (`exact_match`, `regex_match`, `json_schema_match`, `levenshtein_ratio`, `llm_judge`, `latency_p95`, `cost_per_call`, `tool_use_correct`) + CI gates + judge calibration | `hfao.compute.eval` |
| **Cost rollups** ([§8.3](SPEC.md)) | Daily cost-per-(user, agent, model, prompt) pivot, refreshed every 60 s. A call's cost is the one the client sends, or is computed from [your own price file](docs/cost.md#price-file); HFAO ships no prices | `hfao.compute.cost` |
| **NL→SQL monitors** ([§8.4](SPEC.md)) | "Alert when error rate > 5% over 1h" → frozen SQL → threshold breach → webhook | `hfao.compute.monitor` |
| **Cockpit** ([§10](SPEC.md)) | Single-file Gradio UI: Home, Traces, Trace detail, Live tail, Datasets, Prompts, Evals, Annotations, Monitors, Costs, Insights, Settings, Ask HFAO | `apps/cockpit/cockpit.py` |
| **MCP server** ([§9](SPEC.md)) | FastMCP Streamable HTTP at `:4319/mcp` — read tools plus role-gated write tools ([docs/mcp.md](docs/mcp.md)) | `hfao.mcp_server` |
| **Retention** ([§6.4](SPEC.md)) | Per-project hot-tier + body purge, at start and then daily, for projects with a stored policy | `hfao.compute.retention` |

### Deployment shapes

One codebase. Three shapes per [SPEC §6.1](SPEC.md):

| Shape | Processes | Hot tier | Control plane |
|---|---|---|---|
| **Single process** — `PYTHONPATH=. uv run hfao up` from a source checkout ([Quickstart](#quickstart)) | one | DuckDB embedded | SQLite |
| **Docker Compose, DuckDB** — `docker compose up` | one container, the same `hfao up` | DuckDB embedded | SQLite |
| **Docker Compose, ClickHouse** — `docker compose -f docker-compose.yml -f docker-compose.clickhouse.yml up` | cockpit + MCP, ingest, worker, and the three stores | ClickHouse | Postgres |
| **Kubernetes** (Helm chart; no published images yet) | cockpit + MCP, ingest, worker; or one pod with `hot.backend=duckdb` | your ClickHouse, or DuckDB on a volume | your Postgres, or SQLite on the volume |

In all of them the warm tier is a manual Parquet export; the DuckLake catalog and automatic sync arrive in v1.1 (§16 Q-13).

To start the DuckDB shape in a container, from a source checkout:

```bash
(umask 077; openssl rand -base64 18 > admin-password)
HFAO_ADMIN_USER=admin HFAO_ADMIN_PASSWORD_FILE=./admin-password docker compose up
```

Then log in at <http://localhost:7860> as `admin` with the password in that file. The container creates this user only while there is none; later starts need neither variable. Compose builds the image, because none is published.

The user protects the cockpit only: ingest takes unauthenticated writes until you issue an API key, and all ports are published on every interface of the host ([Before you expose it](#before-you-expose-it)).

[docs/storage.md](docs/storage.md#deployment-shapes) has the ClickHouse and Helm variants. The images were never built or started for these docs: there was no Docker daemon or `helm` to do it with.

Only `docker compose config` was run on the command above, and `hfao up` with the two variables outside a container.

A Postgres control plane needs the extra `hfao[postgres]`, the Anthropic and OpenAI judges need `hfao[judge]` (`uv sync --extra postgres --extra judge`). The images include both.

---

## Quickstart

HFAO is not on PyPI, and the wheel does not include the cockpit, so run it from a source checkout. You need [uv](https://docs.astral.sh/uv/) and Python 3.10 or newer.

**1. Install and start**

```bash
git clone https://github.com/OtotaO/HFAO.git && cd HFAO && uv sync
export HFAO_PROJECT=my-agent
PYTHONPATH=. uv run hfao up
```

After about ten seconds it prints:

```text
  cockpit  http://127.0.0.1:7860
  MCP      http://127.0.0.1:4319/mcp
  OTLP     http://127.0.0.1:4318
HFAO is ready. Stop it with Ctrl-C.
```

This one process runs the cockpit, OTLP ingest, the MCP server and the background workers. Data goes to `./hfao.duckdb`, `./hfao-bodies` and `./data/control.db`; [set the paths](docs/getting-started.md#choose-where-data-lives) to keep it elsewhere.

**2. Send a trace** from a second terminal in the same directory. Save this as `agent.py`:

```python
import hfao

hfao.init(project="my-agent")   # sends to http://localhost:4318


@hfao.observe(type="TOOL")
def lookup(city: str) -> str:
    raise TimeoutError(f"weather service did not answer for {city}")


@hfao.observe(name="weather-agent", type="AGENT")
def answer(question: str) -> str:
    return lookup("Paris")


with hfao.session(session_id="demo-1"):
    try:
        answer("weather in Paris?")
    except TimeoutError as exc:
        print("failed:", exc)
```

```console
$ uv run python agent.py
failed: weather service did not answer for Paris
```

With a framework you need only the `hfao.init()` line: it activates the OpenInference instrumentors that are installed ([docs/integrations](docs/integrations/index.md)).

**3. Open the cockpit** at <http://localhost:7860>. The trace is in the Traces tab a few seconds later. After about two minutes Trace detail also shows its causal edges, or press "Re-run causal attribution" to get them at once.

**4. Connect an MCP client.** It needs an API key. Save this as `issue_key.py`:

```python
from hfao.auth import api_keys
from hfao.config import HFAOConfig
from hfao.storage.control_plane import ControlPlane

control = ControlPlane(HFAOConfig.from_env().control_plane_dsn)
control.init_schema()
workspace = control.get_workspace_by_slug("default") or control.create_workspace(
    slug="default", name="Default"
)
key = api_keys.issue(
    control,
    actor_role="owner",
    actor_key_id=None,
    workspace_id=workspace["id"],
    role="member",
    name="quickstart",
)
print(key.raw)
```

```console
$ export HFAO_API_KEY=$(uv run python issue_key.py)
$ claude mcp add --transport http hfao http://localhost:4319/mcp --header "Authorization: Bearer $HFAO_API_KEY"
$ claude mcp list
hfao: http://localhost:4319/mcp (HTTP) - √ Connected
```

That is Claude Code; any client that speaks Streamable HTTP and can send the header should do. [docs/mcp.md](docs/mcp.md#calling-it) shows the same from Python.

From the first key on, ingest wants one too: keep `HFAO_API_KEY` set where your agents run.

While `hfao up` runs it owns the DuckDB file, so commands that open it (`hfao query`, `hfao ingest send`, `hfao eval run`, …) fail with "locked by another process". Stop it first. [docs/getting-started.md](docs/getting-started.md) goes on from here.

### Before you expose it

A fresh install is open: the cockpit has no login, and ingest accepts unauthenticated writes. `hfao up` therefore listens on `127.0.0.1`, for all three ports, and refuses any other `--host` until a user exists:

```bash
uv run hfao user add alice --role owner     # asks for a password; restart `hfao up` afterwards
```

`--share`, which opens a public link, is refused in the same way. Instead of running the command you can set `HFAO_ADMIN_USER` and `HFAO_ADMIN_PASSWORD_FILE` ([docs/auth.md](docs/auth.md#the-first-user-from-the-environment)).

A user does not close ingest, and `--host` opens it together with the cockpit. Issue an API key first, as in step 4.

Everything is plain HTTP, so put TLS in front. See [docs/auth.md](docs/auth.md).

With a model provider's key and SDK (extra `hfao[judge]`, included in the images), automatic attribution sends failing traces to the judge model, at most 200 requests a day per process. `HFAO_AUTO_JUDGE_DAILY_LIMIT` changes the limit; 0 turns it off: [Causal attribution](docs/causal/index.md#automatic-attribution).

What is redacted before storage is chosen with `HFAO_REDACTION_PROFILE` ([docs/ingest.md](docs/ingest.md#redaction)). `hfao.init()` also sends the session id and project name to every MCP server your agent calls; `patch_mcp=False` turns that off ([docs/ingest.md](docs/ingest.md#mcp-and-a2a-context)).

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
hfao retention run                  # one pass now; hfao up / hfao worker also run it daily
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
agent code              ─OTLP/HTTP→  ingest server (:4318)   ─→  normalize  ─→  buffer (in-memory, or Redis Streams)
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
| **M3 — Phase 2 differentiation** | `v1.0.0` | ✅ Counterfactual replay (Stage 2), Helm chart, Compose shapes, examples, background workers |

✅ = implemented on `main`. No version has been tagged, released or published yet. Known gaps between the code and SPEC.md are listed in [docs/known-limitations.md](docs/known-limitations.md).

The [§16 Open Questions](SPEC.md) ledger is the source of truth for every deviation from the original plan. Treat that file as the audit trail for "why does v1 look like this?"

---

## License

Apache-2.0. See [LICENSE](LICENSE).

The full design rationale lives in [SPEC.md](SPEC.md). Contributor onboarding: read [CLAUDE.md](CLAUDE.md) first — the "no spec deviation without a §16 entry" rule is the single most important constraint in this codebase.
