# Known limitations

Places where the tree, as it stood when this page was last checked, differs
from SPEC.md or from what other documents in the repository say. Each item
states how it was observed. Items marked *(read)* come from reading the code;
all others were reproduced by running something.

This page describes; it does not decide. Where the code and the specification
disagree, which of them should change is a question for SPEC §16. The
[last section](#spec-16-questions-without-an-implementation) lists the resolved
questions that are not implemented yet.

## Running the services

### Ingest server is a separate process

`python -m hfao.ingest.server` serves OTLP/HTTP on `:4318`. `hfao up` does not
start it, nor does any other CLI command; run it as its own process. Whether
`hfao up` should host ingest in-process is SPEC §16 Q-25 (pending).

It runs one worker per CPU only when both Redis and ClickHouse are configured,
and one worker otherwise. No multi-worker server was run for these docs.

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

### Body store is local filesystem only

`LocalBodyStore("s3://hfao-bodies")` creates a local directory named `s3:`;
a URI root is not rejected.
There is no S3, MinIO or HF Bucket store, and no per-project body encryption
(SPEC §6.6, §13.5).

### ClickHouse

- A `scores` table created by an older version still merges same-named scores on
  one observation within an hour until you
  [rebuild it](storage.md#upgrading-the-scores-table).
- Score times are stored in milliseconds, so two same-named scores within one
  millisecond become one.
- Costs of days that an older version already purged may be too high, because
  they count every version of an event that was written again. A day the older
  version had half purged is too low. *(read)*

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

Docker Compose and Helm were not run for these docs. The acceptance tests ran
against ClickHouse 24.8, Postgres 16 and Redis 7.
No images are published; the Helm chart's default image tags will not pull
until you build and push your own.

## Ingest

### Ingest is open until the first API key

`/v1/traces` and `/v1/logs` accept unauthenticated writes while no live API key
exists, and again after the last one is revoked. If ingest is pointed at a
SQLite control-plane file that does not exist, it stays open even when another
process has issued keys. There is no command to issue a key.
[Ingest](ingest.md#authentication) has the details.

### OTLP/gRPC is not implemented

`ingest/otlp_grpc.py` is an empty file (SPEC §5.1 lists `:4317`).

### Unpriced calls cost zero

HFAO ships no prices. Without a [price file](cost.md#price-file) or a cost from
the client, a call is stored with zero cost, and it is not repriced later. A
model you priced at 0 is counted as unpriced on the Costs tab.

### Redaction does not cover every field

`name`, `session_id` and other ids are stored as sent in every
[profile](ingest.md#redaction), and `user_id` too except in `strict`. The
`strict` hash is unsalted: it can be reversed by guessing the id. Only IPv4
addresses are recognised, and only in `strict`. There is no per-project setting.

### Other gaps

- `/metrics` is unauthenticated, and each worker process counts for itself.
- Log messages merged into a span are lost if the client sends the span again.
  `gen_ai.system.message` is not stored. *(read)*
- When a parentless span of an MCP server is moved into its caller's trace, its
  children stay in the old trace. The HFAO SDK avoids this; it affects servers
  that only record `mcp._meta.traceparent`. *(read)*
- A database error that affects every row, such as a missing table, makes the
  writer try each row on its own, which is slow. Clients get 429 once the buffer
  is nearly full. *(read)*
- `OTEL_SEMCONV_STABILITY_OPT_IN` is not read. *(read)*
- CI does not post the acceptance report as a PR comment (SPEC §14.2); the
  result is in the workflow log.

## Analysis

### Counterfactual replay needs your code

Ingest records the framework of a span, but the state to resume from is sent only
if you use the HFAO helper for that framework, and you must register a
[replay driver](causal/index.md#stage-2-counterfactual-replay). None of it was
run against the live frameworks.

### Eval runs are not stored

`EvalRun` is returned to the caller and not persisted; only its scores are.
*(read)* There is no online-eval worker. *(read)*

## Surfaces

### MCP server accepts API keys only

HF OAuth and OIDC session exchange (SPEC §9.3 modes 2–3) are deferred to after
v1.0.0 (§16 Q-35). `search_traces` is keyword search only.

### `run_eval` sends requests to any address

Its `runtime_url` is chosen by the caller and not restricted, unlike webhook
channels. It needs the `member` role and is refused in read-only mode.

### Cockpit login is basic

- No command changes a password or a role, or lists or removes users. A user
  belongs to one workspace. Login attempts are not limited.
- Users added while the cockpit runs without a login lock it until it is
  restarted.
- `hfao up --share` publishes a cockpit without a login if there are no users.
- With a login, members of the `default` workspace can read projects that exist
  in the trace store but not in the control plane.
- Sign-in on a Hugging Face Space was not tested, and needs `gradio[oauth]`,
  which HFAO does not install. *(read)*

### Cockpit features in SPEC §10.2 that are absent

Annotation review mode, prompt diff, settings forms (retention, redaction,
judge model), API-key management and the "Re-run causal attribution" button.
Evals launched from the cockpit use the echo runtime only. *(read)* The
Causal edges table does not show `evidence` or mark `LLM_JUDGE` rows as
hypotheses. *(read)*

### SSO is not wired

`hfao.auth.oidc` and `hfao.auth.hf_oauth` are helper libraries that no
surface calls. *(read)* The Hugging Face button of a Space is Gradio's own.

### Audit coverage is partial

API-key issue and revoke, the MCP write tools (`score_observation`,
`create_subscription`, `run_eval`) and the cockpit's write functions are
audited. Writes made directly through the Python API or the CLI are not.
*(read)*

### Webhook delivery

Channels are http(s) only, and
[addresses are restricted](monitors.md#channels). Webhooks do not use a proxy
from the environment, so a host that reaches the internet only through one
cannot deliver them. Failed deliveries are not retried, and those of
[subscriptions](insights.md#routing) started by a monitor are not recorded
anywhere. *(read)*

## Framework coverage

`hfao.init()` auto-instruments twelve OpenInference packages
([list](integrations/index.md#what-hfaoinit-does)). SPEC §12.2 marks CrewAI,
LlamaIndex, Haystack, DSPy, LiteLLM and Pydantic AI as "`hfao.init()` (auto)";
none of them is in that list. `instrumentations/autogen_extra.py` does not
exist, and `adk_extra.py` and `strands_extra.py` are empty files. *(read)*
Replay drivers are not registered by `hfao.init()`. *(read)*

The smolagents example still uses `HfApiModel`, which SPEC §12.3 has since
replaced (§16 Q-38), and pins an older smolagents for it. For that release the
current OpenInference instrumentor does not load: its traces hold no model or
tool spans.

No framework integration was run for these docs.

## Performance gates

The SPEC §14.3 gates are implemented in `tests/perf` (`make perf`) with the
workload choices recorded in §16 Q-37. They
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

## SPEC §16 questions without an implementation

Q-22 to Q-48 are resolved in
[SPEC §16](https://github.com/OtotaO/HFAO/blob/main/SPEC.md). These have no
implementation yet:

| Question | Topic | Section above |
| :-- | :-- | :-- |
| Q-25 | Compose shape and DuckDB ownership | [DuckDB Compose shape](#the-duckdb-compose-shape-the-cockpit-does-not-see-ingested-traces) |
| Q-28 | Where background workers run | [Background workers](#background-workers-are-never-started), [Container entrypoints](#container-entrypoints) |
| Q-35 | MCP SSO modes, membership model; deferred to after v1.0.0 | [MCP server](#mcp-server-accepts-api-keys-only), [SSO](#sso-is-not-wired) |
