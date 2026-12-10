# Known limitations

Places where the tree, as it stood when this site was built, differs from
SPEC.md or from what other documents in the repository say. Each item states
how it was observed. Items marked *(read)* come from reading the code; all
others were reproduced by running something.

This page describes; it does not decide. Where the code and the specification
disagree, which of them should change is a question for SPEC §16.

## Running the services

### Ingest server entry point

`python -m hfao.ingest.server` starts, but answers **HTTP 500 to every
request**, including `GET /health`, with the locked dependency set
(granian 2.8.9). The server log shows:

```text
TypeError: granian_app() takes 0 positional arguments but 3 were given
```

This module is also the entrypoint of `docker/ingest.Dockerfile`.

Workaround: serve the same Starlette app with uvicorn, as
[Getting started](getting-started.md#send-real-spans-over-otlp) does. That
path returned HTTP 200 and stored spans.

### Nothing starts the MCP server

No CLI command, Dockerfile, Compose service or Helm template runs
`hfao.mcp_server.serve`. `docker-compose.yml` and the Helm chart publish port
4319 on the cockpit container, whose entrypoint is the cockpit only. Start the
server yourself: [MCP server](mcp.md#starting-it).

### Container entrypoints

- `docker/cockpit.Dockerfile` runs `python -m hfao.cli up`, and
  `docker/worker.Dockerfile` runs `python -m hfao.cli worker`. `hfao/cli.py`
  has no `if __name__ == "__main__"` block: `python -m hfao.cli --version`
  printed nothing and exited 0. The installed console script (`hfao …`) works.
- There is no `worker` command in the CLI
  ([CLI reference](reference/cli.md)). *(read)*

The images themselves were not built or run (no Docker daemon available).

### `hfao up` needs the repository root on the import path

`uv run hfao up` from the repository root fails with
`ModuleNotFoundError: No module named 'apps'`. `PYTHONPATH=. uv run hfao up`
works.

### Background workers are never started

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
PostgreSQL DSN (SPEC §6.1 specifies Postgres for those shapes).

### Default control-plane path is inconsistent

With `HFAO_CONTROL_PLANE_DSN` unset, `hfao migrate` initialises
`./hfao-control.db` while the cockpit and other commands open
`./data/control.db`. See
[Configuration](reference/configuration.md#path-defaults-and-fallbacks).

### Body store is local filesystem only

`LocalBodyStore("s3://hfao-bodies")` creates a local directory named `s3:`.
There is no S3, MinIO or HF Bucket store, and no per-project body encryption
(SPEC §6.6, §13.5).

### Most CLI commands ignore `HFAO_BACKEND=clickhouse`

`query`, `seed`, `ingest send`, `parquet export` and `retention run` always
open DuckDB. *(read)* `hfao retention run --project` is accepted and ignored.
*(read)*

### Warm tier is manual

No automatic Parquet sync or DuckLake catalog; `storage/parquet_sync.py` and
`storage/ducklake_warm.py` are empty files. This is the decision recorded in
SPEC §16 Q-13, listed here so nobody looks for the worker.
`HFAO_HF_BUCKET` is not read by anything.

### Unverified deployment shapes

ClickHouse, Redis, Docker Compose and Helm were not run for these docs.

## Ingest

### OTLP/JSON ids are stored in a different form

A JSON request with `"traceId": "5b8efff798038103d269b633813fc60c"` was
accepted and stored under `e5bf1e7df7fbf7cd37f35d37776ebd6fadf7f35ddf73ad1c`:
the hex string is decoded as base64. Protobuf requests are unaffected.

### No authentication on ingest

`/v1/traces` and `/v1/logs` accept requests without credentials. *(read)*

### OTLP/gRPC is not implemented

`ingest/otlp_grpc.py` is an empty file (SPEC §5.1 lists `:4317`).

### SDK score and prompt do not round-trip

Two SDK helpers emit attributes that the server-side normalizer does not read:

- `hfao.score("helpfulness", value=0.9)` was stored as a score with
  `value=None` and `source="LLM_JUDGE"`. The SDK writes the number under
  `gen_ai.evaluation.score.value` and the source under `hfao.score.source`;
  the normalizer reads `gen_ai.evaluation.score` and always records
  `LLM_JUDGE`.
- `hfao.prompt(...)` sets `hfao.prompt.*` span attributes; the stored
  observation's `prompt_name`, `prompt_version` and `prompt_label` stayed
  `None`.

Scores written through the storage backend, the eval engine or the MCP tool
`score_observation` are stored correctly.

### Cost is never derived

OTLP-ingested observations always have zero cost; there is no price table.
See [Cost](cost.md).

### Other gaps

- `event_version` is always 1 for OTLP-ingested spans. *(read)*
- `OTEL_SEMCONV_STABILITY_OPT_IN` is not read. *(read)*
- The MCP `_meta` trace-context fallback patch is a stub. *(read)*
- `HFAO_REDACTION_PROFILE` has no effect; the `ip` pattern is off by default
  (`server at 10.0.0.12` passed through unredacted).
- There is no Prometheus counter for backpressure (SPEC §7.3). *(read)*

## Analysis

### Judge selection does not fall back

`select_judge` returns the configured provider's judge even when its SDK is
not installed; the import error appears on first use and the pipeline then
reports `skipped_judge=True`. See
[Causal attribution](causal/index.md#judges).

### `llm_judge` evaluator ignores the rubric and the output

It calls the judge with an empty trace. Two different outputs received the
same score. See [Evals](evals.md#llm_judge-does-not-send-the-rubric).
`LLMSQLGenerator` for monitors has the same shape and falls back to keyword
templates. *(read)*

### Stored causal edges can overwrite each other

Edges are keyed by `(project, trace, source, target, method)`, so two `STATIC`
edges between the same pair of observations collapse to one on write. Six
edges were returned by the pipeline and five were read back. See
[Causal attribution](causal/index.md#reading-edges).

### Failure trigger checks status only

`should_attribute` looks for `status == "error"`; a low `success` score does
not trigger attribution (SPEC §8.1 lists both). *(read)*

### Default anomaly probes are ClickHouse-only

`DEFAULT_PROBES` use `toStartOfHour`; on DuckDB they raise a catalog error
that the engine logs and skips.

### Eval runs are not stored

`EvalRun` is returned to the caller and not persisted; only its scores are.
*(read)* There is no online-eval worker. *(read)*

### Experiment p-values use normal approximations

See [Experiments](experiments.md#the-statistics). *(read)*

## Surfaces

### MCP tools do not check roles

A key with role `viewer` called `score_observation` successfully. Workspace
isolation and read-only mode are enforced; the role matrix is not. `run_eval`
is not blocked by read-only mode.

### The cockpit has no authentication

No login of any kind, and with the default `--mcp-server` its handlers —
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

API-key issue and revoke, `score_observation` and the cockpit's write
functions are audited. Other writes are not. *(read)*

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
