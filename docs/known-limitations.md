# Known limitations

Places where the tree, as it stood when this site was built, differs from
SPEC.md or from what other documents in the repository say. Each item states
how it was observed. Items marked *(read)* come from reading the code; all
others were reproduced by running something.

This page describes; it does not decide. Where the code and the specification
disagree, which of them should change is a question for SPEC §16.

## Running the services

### Ingest server is a separate process

`python -m hfao.ingest.server` serves OTLP/HTTP on `:4318` (`GET /health`
returned 200 and a posted span was stored). `hfao up` does not start it, nor
does any other CLI command; run it as its own process. Whether `hfao up`
should host ingest in-process is SPEC §16 Q-25 (pending).

It runs one Granian worker, not `cpu_count()` as SPEC §7.1 says: with the
in-memory buffer and one DuckDB file, more workers would conflict (§16 Q-24,
pending). *(read)*

### Nothing starts the MCP server

No CLI command, Dockerfile, Compose service or Helm template runs
`hfao.mcp_server.serve`. `docker-compose.yml` and the Helm chart expose port
4319 on the cockpit container, whose entrypoint is the cockpit only. Start the
server yourself: [MCP server](mcp.md#starting-it).

### Container entrypoints

- `docker/cockpit.Dockerfile` runs the `hfao up` console script.
  `python -m hfao.cli …` still does nothing: `hfao/cli.py` has no
  `if __name__ == "__main__"` block, so `python -m hfao.cli --version`
  printed nothing and exited 0.
- `docker/worker.Dockerfile` runs `hfao worker`, which does not exist
  ([CLI reference](reference/cli.md)); the container exits with
  "No such command". Where workers run is SPEC §16 Q-28 (pending).

The images were not built or run here (no Docker daemon). CI builds them;
see `.github/workflows/test.yml`.

### `hfao up` needs the repository root on the import path

`uv run hfao up` from the repository root exits with "the cockpit package
(apps.cockpit) is not importable from this environment", because the console
script does not put the current directory on the import path.
`PYTHONPATH=. uv run hfao up` works.

### Background workers are never started

Covered by SPEC §16 Q-28 (pending).

`CostRollupWorker`, `MonitorWorker`, `AnomalyWorker` and `RetentionWorker`
exist as classes, and no shipped entrypoint instantiates them. *(read)*
Consequences, each reproduced: on DuckDB the cost rollup stays empty until
`cost.refresh(backend)` is called; monitors and anomaly detection run only
when you call their engines; retention runs only via `hfao retention run`.

### The causal pipeline is never triggered

Nothing calls `attribute_failure` when a failing trace arrives. *(read)* Causal
edges exist only for traces you ran it on.

## Storage and deployment

### Control plane is SQLite only

`ControlPlane("postgresql://…")` raises `NotImplementedError`. The ClickHouse
Compose overlay and the Helm chart's example values both configure a
PostgreSQL DSN (SPEC §6.1 specifies Postgres for those shapes), so neither
shape starts as shipped. SPEC §16 Q-26 (pending).

### The DuckDB Compose shape: the cockpit does not see ingested traces

`docker-compose.yml` sets `HFAO_DUCKDB_PATH=/data/hfao.duckdb` (the Appendix A
default) for both the cockpit and ingest containers, but the cockpit swaps
that exact value for `./hfao.duckdb` (`apps/cockpit/cockpit.py`,
`_open_backend`). In the container that is `/app/hfao.duckdb`, on the
container's own filesystem rather than the shared volume. Ingest writes to
`/data/hfao.duckdb`; the cockpit shows an empty store, and anything written
through it is lost when the container is recreated. There is no lock error to
point at the problem.

Pointing both at one file does not fix it: DuckDB allows one process per
file, ingest holds its connection for as long as it runs, and the cockpit's
per-call connect then fails on the lock. Which process owns the file is
SPEC §16 Q-25 (pending). *(read)*

### Default control-plane path is inconsistent

With `HFAO_CONTROL_PLANE_DSN` unset, `hfao migrate` initialises
`./hfao-control.db` while the cockpit and other commands open
`./data/control.db`. See
[Configuration](reference/configuration.md#path-defaults-and-fallbacks).

### Body store is local filesystem only

`LocalBodyStore("s3://hfao-bodies")` creates a local directory named `s3:`;
a URI root is not rejected.
There is no S3, MinIO or HF Bucket store, and no per-project body encryption
(SPEC §6.6, §13.5).

### Most CLI commands ignore `HFAO_BACKEND=clickhouse`

`query`, `seed`, `ingest send`, `parquet export` and `retention run` always
open DuckDB. *(read)*

### Warm tier is manual

No automatic Parquet sync or DuckLake catalog; `storage/parquet_sync.py` and
`storage/ducklake_warm.py` are empty files. This is the decision recorded in
SPEC §16 Q-13, listed here so nobody looks for the worker.
`HFAO_HF_BUCKET` is not read by anything.

`hfao parquet export`:

- `--hf-bucket NAME` uploads the shards to a Hugging Face **dataset
  repository** named `NAME` (`HfApi.upload_file(..., repo_type="dataset")`),
  not to an HF Bucket, and prints `hf://NAME/hfao/v1/events/`. *(read)*
- `--from 2026-12-01` without `--to` fails with
  `TypeError: can't compare offset-naive and offset-aware datetimes`; pass
  both bounds.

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

### SDK score and prompt do not round-trip

Two SDK helpers emit attributes that the server-side normalizer does not
fully read: *(read)*

- `hfao.score(...)`: the value (`gen_ai.evaluation.score.value`) is read, but
  the source the SDK writes under `hfao.score.source` is not; every
  OTLP-ingested score is recorded as `source="LLM_JUDGE"`.
- `hfao.prompt(...)` sets `hfao.prompt.*` span attributes; the normalizer
  does not map them to the observation's `prompt_name`, `prompt_version` and
  `prompt_label`.

Scores written through the storage backend, the eval engine or the MCP tool
`score_observation` are stored correctly.

### Cost is never derived

OTLP-ingested observations always have zero cost; there is no price table.
See [Cost](cost.md).

### Other gaps

- `OTEL_SEMCONV_STABILITY_OPT_IN` is not read. *(read)*
- The MCP `_meta` trace-context fallback patch is a stub. *(read)* SPEC §16
  Q-40 (pending).
- `HFAO_REDACTION_PROFILE` has no effect; the `ip` pattern is off by default
  (`server at 10.0.0.12` passed through unredacted).
- There is no Prometheus counter for backpressure (SPEC §7.3). *(read)* SPEC
  §16 Q-24 (pending).
- `/v1/logs` acknowledges `gen_ai.*.message` log events and discards them.
  *(read)* SPEC §16 Q-23 (pending).

## Analysis

### Judge selection does not fall back

`select_judge` returns the configured provider's judge even when its SDK is
not installed; the import error appears on first use and the pipeline then
reports `skipped_judge=True`. See
[Causal attribution](causal/index.md#judges). SPEC §16 Q-29 (pending).

### Monitors use keyword templates with the shipped judges

`LLMSQLGenerator` only calls a judge that implements `complete(system, user)`;
none of the shipped judges does, so NL descriptions are compiled with the
keyword templates (labelled `llm_fallback:keyword_template`). *(read)*

### Stored causal edges can overwrite each other

Edges are keyed by `(project, trace, source, target, method)`, so two `STATIC`
edges between the same pair of observations collapse to one on write. Six
edges were returned by the pipeline and five were read back. See
[Causal attribution](causal/index.md#reading-edges). SPEC §16 Q-30 (pending);
re-run semantics are Q-31 (pending).

### Failure trigger checks status only

`should_attribute` looks for `status == "error"`; a low `success` score does
not trigger attribution (SPEC §8.1 lists both). *(read)*

### Eval runs are not stored

`EvalRun` is returned to the caller and not persisted; only its scores are.
*(read)* There is no online-eval worker. *(read)*

### Wilcoxon p-values use a normal approximation

`wilcoxon_signed_rank` (the default paired test) uses a normal approximation
without continuity or tie correction; `paired_t` and `sign_test` are exact.
See [Experiments](experiments.md#the-statistics). *(read)*

## Surfaces

### MCP server accepts API keys only

HF OAuth and OIDC session exchange (SPEC §9.3 modes 2–3) are not implemented;
SPEC §16 Q-35 (pending). `search_traces` is keyword search only (Q-36,
pending). `run_eval` sends requests to a caller-chosen `runtime_url` with no
host restriction (Q-32, pending). *(read)*

### The cockpit has no authentication

SPEC §16 Q-39 (pending). No login of any kind, and with the default `--mcp-server` its handlers —
including five that write — are published as unauthenticated Gradio MCP
tools, along with handlers that have no `cockpit.*` name (37 tools were
listed). See [Cockpit](cockpit.md).

### Cockpit features in SPEC §10.2 that are absent

Launching evals, annotation review, alert history, prompt diff, cost chart,
settings forms, API-key management, "Add to dataset" and "Re-run causal
attribution" buttons, and the subscriptions section from SPEC §16 Q-19(g).
*(read)* The Causal edges table does not show `evidence` or mark `LLM_JUDGE`
rows as hypotheses. *(read)*

### SSO is not wired

`hfao.auth.oidc` and `hfao.auth.hf_oauth` are helper libraries that no
surface calls. *(read)* There is no users or membership model. *(read)*

### Audit coverage is partial

API-key issue and revoke, the MCP write tools (`score_observation`,
`create_subscription`, `run_eval`) and the cockpit's write functions are
audited. Other writes are not. *(read)*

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

No framework integration was run for these docs.

## Not published

`hfao` is not on PyPI; install from source
([Getting started](getting-started.md#install-from-source)).
