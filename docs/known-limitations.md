# Known limitations

Places where the tree, as it stood when this page was last checked, differs
from SPEC.md or from what other documents in the repository say. Each item
states how it was observed. Items marked *(read)* come from reading the code;
all others were reproduced by running something.

This page describes; it does not decide. Where the code and the specification
disagree, which of them should change is a question for SPEC §16. The
[last section](#open-spec-16-questions) lists the questions that are still open,
with today's behaviour.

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

### Containers need a user first

A container that serves the cockpit exits and is restarted until a user exists
([Storage](storage.md#docker-compose-not-run)); SPEC §16 Q-49, open.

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
projects. Which traces were already tried without a result is kept in memory
only, so a restart tries them, and may bill a judge call for them, once more. See
[Causal attribution](causal/index.md#automatic-attribution). *(read)*

## Storage and deployment

### Body store is local filesystem only

`LocalBodyStore("s3://hfao-bodies")` creates a local directory named `s3:`;
a URI root is not rejected.
There is no S3, MinIO or HF Bucket store, and no per-project body encryption
(SPEC §6.6, §13.5).

The cockpit loads at most 1 MiB of offloaded bodies for one trace view and cannot
stream longer ones, as SPEC §6.6 asks. The MCP tools and causal attribution do
not read them: an input or output over 64 KiB is empty there, with the file's
address in `input_ref` or `output_ref` (§16 Q-60, open). Raise `HFAO_BODY_OFFLOAD_THRESHOLD_BYTES` to keep larger
bodies in the database.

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
  is nearly full. Overload errors of ClickHouse are recognised and not split.
  *(read)*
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
- `hfao up --share` publishes a cockpit without a login if there are no users
  (SPEC §16 Q-49, open).
- With a login, members of the `default` workspace can read projects that exist
  in the trace store but not in the control plane.
- On a Hugging Face Space `hfao up` fails to start without `gradio[oauth]`, which
  HFAO does not install (SPEC §16 Q-50, open). Sign-in there was not tested.

### Cockpit features in SPEC §10.2 that are absent

Annotation review mode, prompt diff, settings forms (retention, redaction,
judge model) and API-key management.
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
cannot deliver them. A delivery is cut off after 10 seconds; only the name
lookup before it is not limited. Failed deliveries are not retried, and those of
[subscriptions](insights.md#routing) started by a monitor are not recorded
anywhere. *(read)*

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
ingest gate passed four runs out of four with p99 between 54.6 and 57.8 ms and
300,000/300,000 spans persisted each time; Causal Stage 1 took 0.079 s at worst
and Trace detail 68 ms. The load generator shares the machine with the server,
so the numbers move with the hardware. Later changes to ingest are not in them: run
`make perf` on your own machine.

## Not published

`hfao` is not on PyPI; install from source
([Getting started](getting-started.md#install-from-source)).

## Open SPEC §16 questions

Q-22 to Q-48 are resolved in
[SPEC §16](https://github.com/OtotaO/HFAO/blob/main/SPEC.md) and implemented,
except Q-35: MCP sign-in with Hugging Face or OIDC is deferred to after v1.0.0
([MCP server](#mcp-server-accepts-api-keys-only), [SSO](#sso-is-not-wired)).

Q-49 to Q-61 are open. SPEC §16 holds a proposed answer for each; none is decided
or implemented. Until then:

| Question | Topic | Today | Workaround |
| :-- | :-- | :-- | :-- |
| Q-49 | First login in containers, and `--share` | The cockpit container exits and restarts until a user exists; on DuckDB ingest is in it and is down too. `--share` publishes an open cockpit when there are no users. | [Create the user](storage.md#docker-compose-not-run) before the first start, and before you use `--share`. |
| Q-50 | Login on Hugging Face Spaces | `hfao up` fails at start there: `gradio[oauth]` is not installed. An account needs an HFAO user of the same name. | Add `gradio[oauth]` to the Space, and create the users with `hfao user add`. Not tested. |
| Q-51 | Judge SDKs | Neither `anthropic` nor `openai` is installed, also not in the images. Without them their judges are skipped, even with a key set. | Install the SDK next to HFAO, or use the [Hugging Face judge](causal/index.md#judges). |
| Q-52 | Spending limit for automatic attribution | With a usable judge, up to 10 calls a minute, 14,400 a day, over all projects. | Give `hfao up` or `hfao worker` no provider key. On ClickHouse the cockpit is another process and can keep one for its re-run button. |
| Q-53 | Costs of events that arrive for a purged date | They are ignored while they are fewer than the calls already counted, and then replace the date's total. | None. Avoid importing old events into a date that retention has purged. |
| Q-54 | Cached tokens reported outside the prompt count | Pricing takes cached tokens to be part of the prompt tokens. A client that reports them separately is charged too little, unless they outnumber the prompt tokens. | Send the cost from the client ([Cost](cost.md#where-cost-lives)). |
| Q-55 | Time limit for splitting a refused batch | None. On DuckDB a few bad rows can hold the writer for minutes, and clients get 429. Nothing is lost. | None needed for OTLP exporters that retry on 429. |
| Q-56 | Message events | `gen_ai.system.message` is dropped with a warning. The JSON shape of merged messages, about four minutes of retries, and a limit that closes `/v1/logs` only are not specified and may change. | Send the messages as the span attribute `gen_ai.input.messages`. |
| Q-57 | Projects that exist only in events | They get no monitors, insights, retention or automatic attribution. `HFAO_PROJECT` is covered. | Create the project, for example by a first write in the cockpit. |
| Q-58 | Ingest when Redis does not answer | Requests hang, because the Redis client has no timeout. *(read)* | None. Watch Redis itself; `/health` does not check it. |
| Q-59 | Webhook deliveries cut short by a restart | The alert history shows "delivery not finished". The delivery is not repeated. | Check the alert history after a restart. |
| Q-60 | Large bodies in MCP and attribution | An input or output over 64 KiB is empty for the MCP tools, the static causal rules and the judge. | Raise `HFAO_BODY_OFFLOAD_THRESHOLD_BYTES`. |
| Q-61 | Size limit of the Redis buffer | Waiting messages are limited to 256 MiB per deployment, waiting spans only by the number of batches (1,000,000). | Watch the memory of Redis. |
