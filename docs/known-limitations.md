# Known limitations

Places where the tree, as it stood when this page was last checked, differs
from SPEC.md or from what other documents in the repository say. Each item
states how it was observed. Items marked *(read)* come from reading the code;
all others were reproduced by running something.

This page describes; it does not decide. Where the code and the specification
disagree, which of them should change is a question for SPEC §16. Items that
wait on a pending §16 question name it; the
[last section](#pending-spec-16-questions) lists all of them.

## Running the services

### Ingest server is a separate process

`python -m hfao.ingest.server` serves OTLP/HTTP on `:4318`. `hfao up` does not
start it, nor does any other CLI command; run it as its own process. Whether
`hfao up` should host ingest in-process is SPEC §16 Q-25 (pending).

It runs one Granian worker (Granian's default; `cpu_count()` is not passed),
not `cpu_count()` as SPEC §7.1 says: with the in-memory buffer and one DuckDB
file, more workers would conflict (§16 Q-24, pending). *(read)*

### Nothing starts the MCP server

No CLI command, Dockerfile, Compose service or Helm template runs
`hfao.mcp_server.serve`. `docker-compose.yml` and the Helm chart expose port
4319 on the cockpit container, whose entrypoint is the cockpit only. Start the
server yourself: [MCP server](mcp.md#starting-it).

### Container entrypoints

`docker/worker.Dockerfile` runs `hfao worker`, which does not exist
([CLI reference](reference/cli.md)); the container exits with
"No such command". Where workers run is SPEC §16 Q-28 (pending). *(read)*

The images were not built or run here (no Docker daemon). CI builds them;
see `.github/workflows/test.yml`.

### `hfao up` needs the repository root on the import path

`uv run hfao up` from the repository root exits 1 with

```text
hfao up: the cockpit package (apps.cockpit) is not importable from this
environment. From a source checkout of the HFAO repository root, run
`PYTHONPATH=. uv run hfao up` (the console script does not put the current
directory on the import path).
```

The command in the message works.

### Background workers are never started

Covered by SPEC §16 Q-28 (pending).

`CostRollupWorker`, `MonitorWorker`, `AnomalyWorker` and `RetentionWorker`
exist as classes, and no shipped entrypoint instantiates them. *(read)*
Consequences: on DuckDB the cost rollup stays empty until
`cost.refresh(backend)` is called; monitors and anomaly detection run only
when you call their engines; retention runs only via `hfao retention run`.

### The causal pipeline is never triggered

Nothing calls `attribute_failure` when a failing trace arrives (SPEC §16 Q-28,
pending). *(read)* Causal edges exist only for traces you ran it on.

## Storage and deployment

### Control plane is SQLite only

`ControlPlane("postgresql://…")` raises `NotImplementedError`. The ClickHouse
Compose overlay and the Helm chart's example values both configure a
PostgreSQL DSN (SPEC §6.1 specifies Postgres for those shapes), so neither
shape starts as shipped. SPEC §16 Q-26 (pending). *(read)*

### The DuckDB Compose shape: the cockpit does not see ingested traces

`docker-compose.yml` sets `HFAO_DUCKDB_PATH=/data/hfao.duckdb` (the Appendix A
default) for both the cockpit and ingest containers, but the cockpit swaps
that exact value for `./hfao.duckdb` (`apps/cockpit/cockpit.py`,
`_resolved_duckdb_path`). In the container that is `/app/hfao.duckdb`, on the
container's own filesystem rather than the shared volume. Ingest writes to
`/data/hfao.duckdb`; the cockpit shows an empty store, and anything written
through it is lost when the container is recreated. There is no lock error to
point at the problem.

Pointing both at one file does not fix it: DuckDB allows one process per
file, ingest holds its connection for as long as it runs, and the cockpit's
per-call connect then fails on the lock. Which process owns the file is
SPEC §16 Q-25 (pending). *(read)*

### Parquet export of a project id with a slash

`hfao parquet export` for a project such as `org/app` writes to
`project_id=org/app/…`, so a reader that uses `hive_partitioning = true` sees
the project as `org`. The `project_id` column inside the files is correct:
read them with `hive_partitioning = false`. SPEC §16 Q-47 (pending).

### Body store is local filesystem only

`LocalBodyStore("s3://hfao-bodies")` creates a local directory named `s3:`;
a URI root is not rejected.
There is no S3, MinIO or HF Bucket store, and no per-project body encryption
(SPEC §6.6, §13.5).

### ClickHouse keys and the cost view

The ClickHouse `scores` sorting key and `cost_daily_mv` behave differently
from DuckDB for duplicate scores and re-versioned events. SPEC §16 Q-27
(pending). *(read)*

### Warm tier is manual

No automatic Parquet sync or DuckLake catalog; `storage/parquet_sync.py` and
`storage/ducklake_warm.py` are empty files. This is the decision recorded in
SPEC §16 Q-13, listed here so nobody looks for the worker.
`HFAO_HF_BUCKET` is not read by anything. `hfao retention set --warm-days` is
stored but not enforced.

`hfao parquet export --hf-bucket NAME` uploads the shards to a Hugging Face
**dataset repository** named `NAME` (`HfApi.upload_file(...,
repo_type="dataset")`), not to an HF Bucket, and prints
`hf://NAME/hfao/v1/events/`. *(read)*

### Unverified deployment shapes

ClickHouse, Redis, Docker Compose and Helm were not run for these docs.
No images are published; the Helm chart's default image tags will not pull
until you build and push your own.

## Ingest

### No authentication on ingest

`/v1/traces` and `/v1/logs` accept requests without credentials and trust the
client-supplied project id. *(read)* SPEC §16 Q-22 (pending).

### OTLP/gRPC is not implemented

`ingest/otlp_grpc.py` is an empty file (SPEC §5.1 lists `:4317`).

### Cost is never derived

OTLP-ingested observations always have zero cost; there is no price table.
See [Cost](cost.md). SPEC §16 Q-43 (pending).

### Dead-lettered batches are not read back

When a batch still fails after its retries, all of it (up to 10,000
observations) goes to `dead-letter/` or `hfao:dlq`, and no command writes it
back. SPEC §16 Q-44 (pending).

### Other gaps

- `OTEL_SEMCONV_STABILITY_OPT_IN` is not read. *(read)*
- The MCP `_meta` trace-context fallback patch is a stub. *(read)* SPEC §16
  Q-40 (pending).
- `HFAO_REDACTION_PROFILE` has no effect; the `ip` pattern is off by default
  (`server at 10.0.0.12` passed through unredacted). `user_id`, `tags`, `name`
  and `session_id` are never redacted. SPEC §16 Q-46 (pending).
- CI does not post the acceptance report as a PR comment (SPEC §14.2); the
  result is in the workflow log.
- A `RERANKER` span is stored as a plain `RETRIEVAL`, without the metadata flag
  SPEC §5.3 mentions. SPEC §16 Q-45 (pending).
- There is no Prometheus counter for backpressure (SPEC §7.3). *(read)* SPEC
  §16 Q-24 (pending).
- `/v1/logs` acknowledges `gen_ai.*.message` log events and discards them.
  *(read)* SPEC §16 Q-23 (pending).

## Analysis

### Judge selection when no provider is usable

`select_judge` walks the configured provider, Anthropic, OpenAI and Hugging
Face, taking the first rung whose SDK and credential are present. When none
is usable it returns the configured provider's judge anyway; it fails on first
use and the pipeline reports `skipped_judge=True`. The HF rung has no default
model. SPEC §16 Q-29 (pending). See
[Causal attribution](causal/index.md#judges).

### Stored causal edges can overwrite each other

Edges are keyed by `(project, trace, source, target, method)`, so two `STATIC`
edges between the same pair of observations collapse to one on write. Six
edges were returned by the pipeline and five were read back. See
[Causal attribution](causal/index.md#reading-edges). SPEC §16 Q-30 (pending);
re-run semantics are Q-31 (pending).

### Counterfactual replay does not run on ingested traces

The drivers and `replay_supported` read `metadata["framework"]` and a resume
key (`langgraph.thread_id`, `openai_agents.run_state`,
`claude_agent_sdk.session_id`). No HFAO extra and no part of ingest writes
them: spans exported under `langgraph_extra.using_thread` arrived with empty
metadata. Stage 2 runs only on observations that carry those keys because your
own code set them, and with a driver you registered. SPEC §16 Q-42 (pending).

### Filtered trace lists summarise the matching spans only

`list_traces` with a `where` filter counts spans, tokens, cost and errors over
the spans that match, not over the whole trace: `status = 'ok'` lists a failing
trace as error-free. This affects the MCP tool and the cockpit's Traces tab.
SPEC §16 Q-41 (pending).

### Eval runs are not stored

`EvalRun` is returned to the caller and not persisted; only its scores are.
*(read)* There is no online-eval worker. *(read)*

## Surfaces

### MCP server accepts API keys only

HF OAuth and OIDC session exchange (SPEC §9.3 modes 2–3) are not implemented;
SPEC §16 Q-35 (pending). `search_traces` is keyword search only (Q-36,
pending). `run_eval` sends requests to a caller-chosen `runtime_url` with no
host restriction (Q-32, pending). *(read)*

### The cockpit has no authentication

SPEC §16 Q-39 (pending). No login of any kind, and with the default
`--mcp-server` its handlers — 25 tools, seven of them `cockpit_write_*` — are
published as unauthenticated Gradio MCP tools. See [Cockpit](cockpit.md).

### Cockpit features in SPEC §10.2 that are absent

Annotation review mode, prompt diff, settings forms (retention, redaction,
judge model), API-key management and the "Re-run causal attribution" button.
Evals launched from the cockpit use the echo runtime only (Q-32). *(read)* The
Causal edges table does not show `evidence` or mark `LLM_JUDGE` rows as
hypotheses. *(read)*

### SSO is not wired

`hfao.auth.oidc` and `hfao.auth.hf_oauth` are helper libraries that no
surface calls. *(read)* There is no users or membership model (Q-35).
*(read)*

### Audit coverage is partial

API-key issue and revoke, the MCP write tools (`score_observation`,
`create_subscription`, `run_eval`) and the cockpit's write functions are
audited. Writes made directly through the Python API or the CLI are not.
*(read)*

### Webhooks can reach private addresses

Monitor and routing webhooks POST to any URL, including loopback and
link-local addresses; email channels are not delivered. SPEC §16 Q-33 and
Q-34 (pending). *(read)*

## Framework coverage

`hfao.init()` auto-instruments twelve OpenInference packages
([list](integrations/index.md#what-hfaoinit-does)). SPEC §12.2 marks CrewAI,
LlamaIndex, Haystack, DSPy, LiteLLM and Pydantic AI as "`hfao.init()` (auto)";
none of them is in that list. `instrumentations/autogen_extra.py` does not
exist, and `adk_extra.py` and `strands_extra.py` are empty files. *(read)*
Replay drivers are not registered by `hfao.init()`. *(read)*

SPEC §12.3's `HfApiModel` no longer exists in current smolagents; the
smolagents example pins an older release (§16 Q-38, pending), for which the
current OpenInference instrumentor does not load: its traces hold no model or
tool spans.

A handoff in the OpenAI Agents SDK is stored with its target but yields no
`HANDOFF` edge: the SDK names its agents and gives them no id, and the matcher
compares ids. §16 Q-48 (pending).

No framework integration was run for these docs.

## Performance gates

The SPEC §14.3 gates are implemented in `tests/perf` (`make perf`) with the
workload choices recorded as the proposed default of §16 Q-37 (pending). They
are not part of `uv run pytest tests/acceptance` or CI.

The ingest sender parses the protobuf `ExportTraceServiceResponse` that
`/v1/traces` returns (SPEC §5.1). An earlier revision of this page said the
gate failed because `tests/perf/test_perf_ingest.py` still read a JSON
`{"accepted": N}` body; that reader is gone. At the spec's full 60 seconds on a 4-CPU container, the
ingest gate passed four runs out of four with p99 between 54.6 and 57.8 ms and
300,000/300,000 spans persisted each time; Causal Stage 1 took 0.079 s at worst
and Trace detail 68 ms. The load generator shares the machine with the server,
so the numbers move with the hardware.

## Not published

`hfao` is not on PyPI; install from source
([Getting started](getting-started.md#install-from-source)).

## Pending SPEC §16 questions

Each of these was filed with a proposed default; none is implemented beyond
what the code already does, and each waits on a ruling in
[SPEC §16](https://github.com/OtotaO/HFAO/blob/main/SPEC.md).

| Question | Topic | Section above |
| :-- | :-- | :-- |
| Q-22 | Ingest authentication | [No authentication on ingest](#no-authentication-on-ingest) |
| Q-23 | `/v1/logs` message events | [Other gaps](#other-gaps) |
| Q-24 | Backpressure metric, ingest worker count | [Ingest server](#ingest-server-is-a-separate-process), [Other gaps](#other-gaps) |
| Q-25 | Compose shape and DuckDB ownership | [DuckDB Compose shape](#the-duckdb-compose-shape-the-cockpit-does-not-see-ingested-traces) |
| Q-26 | Postgres control plane | [Control plane is SQLite only](#control-plane-is-sqlite-only) |
| Q-27 | ClickHouse dedup keys and cost view | [ClickHouse keys](#clickhouse-keys-and-the-cost-view) |
| Q-28 | Where background workers run | [Background workers](#background-workers-are-never-started), [Container entrypoints](#container-entrypoints) |
| Q-29 | Judge fallback with no usable provider | [Judge selection](#judge-selection-when-no-provider-is-usable) |
| Q-30, Q-31 | Causal edge key, re-run semantics | [Stored causal edges](#stored-causal-edges-can-overwrite-each-other) |
| Q-32 | MCP `run_eval` and `runtime_url` | [MCP server accepts API keys only](#mcp-server-accepts-api-keys-only) |
| Q-33, Q-34 | Webhook destinations, email channels | [Webhooks](#webhooks-can-reach-private-addresses) |
| Q-35 | MCP SSO modes, membership model | [MCP server](#mcp-server-accepts-api-keys-only), [SSO](#sso-is-not-wired) |
| Q-36 | Semantic search | [MCP server accepts API keys only](#mcp-server-accepts-api-keys-only) |
| Q-37 | §14.3 perf gate definitions | [Performance gates](#performance-gates) |
| Q-38 | Example drift | [Framework coverage](#framework-coverage) |
| Q-39 | Cockpit authentication | [The cockpit has no authentication](#the-cockpit-has-no-authentication) |
| Q-40 | MCP `_meta` propagation | [Other gaps](#other-gaps) |
| Q-41 | `list_traces` totals under a filter | [Filtered trace lists](#filtered-trace-lists-summarise-the-matching-spans-only) |
| Q-42 | Who writes the replay metadata | [Counterfactual replay](#counterfactual-replay-does-not-run-on-ingested-traces) |
| Q-43 | Cost of ingested spans | [Cost is never derived](#cost-is-never-derived) |
| Q-44 | Dead-letter granularity and replay | [Dead-lettered batches](#dead-lettered-batches-are-not-read-back) |
| Q-45, Q-46 | Reranker flag, redaction profile and scope | [Other gaps](#other-gaps) |
| Q-47 | Parquet partition of a project id with a slash | [Parquet export](#parquet-export-of-a-project-id-with-a-slash) |
| Q-48 | Agent id of OpenAI Agents SDK spans | [Framework coverage](#framework-coverage) |
