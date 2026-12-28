# Known limitations

Places where the tree, as it stood when this page was last checked, differs
from SPEC.md or from what other documents in the repository say. Each item
states how it was observed. Items marked *(read)* come from reading the code;
all others were reproduced by running something.

This page describes; it does not decide. Where the code and the specification
disagree, which of them should change is a question for SPEC §16. The
[last section](#open-spec-16-questions) lists what is still open, with today's
behaviour.

## Running the services

### With DuckDB, everything is one process

DuckDB lets one process open the file. `hfao up` is that process, and while it
runs `hfao query`, `hfao ingest send`, `hfao eval run` and every other command
that opens the file fail with a traceback that ends in "locked by another
process". Stop `hfao up` first, or read the data through the cockpit or the
[MCP server](mcp.md). There is no such limit on ClickHouse.

On DuckDB `hfao up` serves ingest with uvicorn, not with Granian as SPEC §7.1
says; the standalone ingest server uses Granian.

### Run one worker set

A second `hfao worker` on the same stores sends every alert twice. Nothing
prevents it. *(read)*

### `hfao up` needs the repository root on the import path

`uv run hfao up` from the repository root exits 1 with

```text
hfao up: the cockpit package (apps.cockpit) is not importable from this
environment. From a source checkout of the HFAO repository root, run
`PYTHONPATH=. uv run hfao up` (the console script does not put the current
directory on the import path).
```

The command in the message works.

### Automatic attribution has limits

It covers failing traces of the last 24 hours, at most 10 a minute over all
projects, and sends at most 200 judge requests a day
([Causal attribution](causal/index.md#automatic-attribution)). *(read)*

- The daily limit is per process and counted in memory: a restart sets it back
  to 0.
- A trace that the limit left without a judge is not judged later. Use the button in
  Trace detail.
- Which traces were tried without a result is also kept in memory only, so a restart
  tries them, and may bill a judge call for them, once more.

## Storage and deployment

### Body store is local filesystem only

`LocalBodyStore("s3://hfao-bodies")` creates a local directory named `s3:`;
a URI root is not rejected.
There is no S3, MinIO or HF Bucket store, and no per-project body encryption
(SPEC §6.6, §13.5).

The cockpit's trace view, the MCP server and causal attribution read at most 1 MiB of
offloaded bodies per trace. What was cut is marked, but attribution misses evidence
in it. The judge sees at most 500 characters of any body, and that cut is not
marked. The whole body is available as a [download](cockpit.md#large-bodies) in the
cockpit only.

SQL filters and text search see offloaded bodies as empty. Raise
`HFAO_BODY_OFFLOAD_THRESHOLD_BYTES` to keep larger bodies in the database. MCP
responses contain the server's file path of each one, in `input_ref` and
`output_ref`.

On Helm with ClickHouse no shared volume is mounted for them
([Storage](storage.md#kubernetes-helm-not-run)).

### ClickHouse

- A `scores` table created by an older version still merges same-named scores on
  one observation within an hour until you
  [rebuild it](storage.md#upgrading-the-scores-table).
- Score times are stored in milliseconds, so two same-named scores within one
  millisecond become one.
- Costs of days that an older version already purged may be too high, because
  they count every version of an event that was written again. A day the older
  version had half purged is too low. *(read)*

- If a client sends an event again with a start time in another hour, the two are
  separate rows, and both count in the costs. *(read)*
- A retention pass first marks the rows it will delete and waits up to 24 hours for
  that, one project after another. Other calls go on meanwhile. If a proxy cuts the
  idle connection, the pass reports an error and the next one finishes. *(read)*
- An event that was sent again before the upgrade, for a day the older version had
  partly purged, counts as a late event if ClickHouse has already merged its versions.

### Costs of late events

An event that is delivered again after retention deleted it is counted again
([Cost](cost.md#the-daily-rollup)). Totals that a version before this rule had
already replaced by late events cannot be restored.

### Postgres control plane

A statement without an answer for 5 seconds is an error, also when a healthy
server is only slow. Text with a NUL character is refused, where SQLite stores it
([Storage](storage.md#control-plane)).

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

No image was built and neither Docker Compose nor Helm was run for these docs;
CI builds the images. The acceptance tests ran against ClickHouse 24.8, Postgres
16 and Redis 7, with `hfao up`, `hfao worker` and ingest as separate processes.
No images are published; the Helm chart's default image tags will not pull
until you build and push your own.

`helm upgrade --reuse-values` from an older chart has no `admin` section and is
expected to fail; use `--reset-then-reuse-values`. *(read)*

## Ingest

### Ingest is open until the first API key

`/v1/traces` and `/v1/logs` accept unauthenticated writes while no live API key
exists, and again after the last one is revoked. `hfao up` prints no warning
about it, also when `--host` opens ingest to the network. If ingest is pointed at a
SQLite control-plane file that does not exist, it stays open even when another
process has issued keys. There is no command to issue a key
([script](mcp.md#issuing-a-key)).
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

### Redis limits do not cover everything

- The dead-letter stream `hfao:dlq` has no limit.
- A Redis that is out of memory, or answers with another error, makes ingest answer
  500, which OTLP exporters do not retry. Only an unreachable or silent Redis gives
  503.
- Several busy workers can pass the 80% mark for up to a second.

See [Ingest](ingest.md#when-redis-does-not-answer). *(read)*

### Cached tokens without a total

A client that counts cached tokens beside the prompt tokens, but sends no total that
includes them, is charged too little
([Cost](cost.md#price-file)). Send the cost from the client instead.

### Other gaps

- `/metrics` is unauthenticated, and each worker process counts for itself.
- If a span that had an offloaded input is sent again without one, large log
  messages for it end in the dead letters, not in the span. *(read)*
- `hfao ingest replay-dlq` beside a running ingest server on ClickHouse without
  Redis can lose merged messages; stop ingest first. *(read)*
- When a parentless span of an MCP server is moved into its caller's trace, its
  children stay in the old trace. The HFAO SDK avoids this; it affects servers
  that only record `mcp._meta.traceparent`. *(read)*
- A database error that affects every row, such as a missing table, makes the
  writer try each row on its own, which is slow. Clients get 429 once the buffer
  is nearly full, and the log shows the progress every 30 seconds. Overload errors
  of ClickHouse are recognised and not split. *(read)*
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
- With a login, members of the `default` workspace can read projects that exist
  in the trace store but not in the control plane.
- On a [Hugging Face Space](auth.md#on-a-hugging-face-space) that an organization
  owns, nobody becomes owner by signing in; add the first user by hand. Sign-in was
  not tested on a real Space.

### Cockpit features in SPEC §10.2 that are absent

Annotation review mode, prompt diff, settings forms (retention, redaction,
judge model) and API-key management.
Evals launched from the cockpit use the echo runtime only. *(read)* The
Causal edges table does not show `evidence` or mark `LLM_JUDGE` rows as
hypotheses. *(read)*

### SSO is not wired

`hfao.auth.oidc` and the token check of `hfao.auth.hf_oauth` are helpers that no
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
cannot deliver them. A delivery is cut off after 10 seconds; only the name
lookup before it is not limited. Failed deliveries are not retried; one that a restart
cut short is [sent once more](monitors.md#what-happens-on-a-breach). Deliveries of
[subscriptions](insights.md#routing) started by a monitor are not recorded
anywhere and are not repeated. *(read)*

## Framework coverage

`hfao.init()` auto-instruments twelve OpenInference packages
([list](integrations/index.md#what-hfaoinit-does)). SPEC §12.2 marks CrewAI,
LlamaIndex, Haystack, DSPy, LiteLLM and Pydantic AI as "`hfao.init()` (auto)";
none of them is in that list. `instrumentations/autogen_extra.py` does not
exist, and `adk_extra.py` and `strands_extra.py` are empty files. *(read)*
Replay drivers are not registered by `hfao.init()`. *(read)*

The smolagents example was run with smolagents 1.26.2 and a stubbed model call.
No framework was run against a real model for these docs.

## Performance gates

The SPEC §14.3 gates are implemented in `tests/perf` (`make perf`) with the
workload choices recorded in §16 Q-37. They
are not part of `uv run pytest tests/acceptance` or CI.

The ingest sender parses the protobuf `ExportTraceServiceResponse` that
`/v1/traces` returns (SPEC §5.1). At the spec's full 60 seconds on a 4-CPU container, the
ingest gate last measured a p99 of 52.6 ms with
300,000/300,000 spans persisted; Causal Stage 1 took 0.047 s at worst
and Trace detail 65 ms. The load generator shares the machine with the server,
so the numbers move with the hardware and with other load on it: run
`make perf` on your own machine.

## Not published

`hfao` is not on PyPI; install from source
([Getting started](getting-started.md#install-from-source)).

## Missing token counts

A span without token counts is stored with zeros, like one whose counts are really zero.
Telling them apart needs a change to the SPEC §4.1 schema (§16 Q-63).

## Open SPEC §16 questions

Q-22 to Q-61 and Q-63 are resolved in
[SPEC §16](https://github.com/OtotaO/HFAO/blob/main/SPEC.md) and implemented,
except Q-35: MCP sign-in with Hugging Face or OIDC is deferred to after v1.0.0
([MCP server](#mcp-server-accepts-api-keys-only), [SSO](#sso-is-not-wired)).

Two questions are open. For Q-62, two successors passed a check with a real key,
`gpt-5.4-mini` and the cheaper `gpt-6-luna`, which OpenAI recommends; the choice is not
made yet. SPEC §16 holds a proposed answer for Q-64:

| Question | Topic | Today | Workaround |
| :-- | :-- | :-- | :-- |
| Q-62 | Successor of the OpenAI judge model | The default OpenAI judge is `gpt-4o-mini`. OpenAI's SDK lists it as shutting down on 2027-01-14; after that its calls fail. The default Anthropic judge is not affected. | If you use the OpenAI judge, set `HFAO_JUDGE_PROVIDER=openai` and `HFAO_JUDGE_MODEL` to `gpt-6-luna` or `gpt-5.4-mini` before that date. |
| Q-64 | What counts as a judge's answer | When attribution runs again and the judge answers `{}` or names only observations that do not exist, that counts as "blames nothing" and deletes the hypotheses of the earlier run. | Run the attribution again. |
