# Changelog

All notable changes to HFAO are documented in this file. The format is loosely
based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); HFAO uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html) with the milestone
discipline laid out in [SPEC §15.1](SPEC.md).

## [Unreleased]

Nothing has been tagged, released or published yet (see [1.0.0] below). This
section covers the work on this branch since `main`.

### Upgrade notes

- **Webhooks to private addresses stop.** Monitors and subscriptions that point
  at loopback, RFC 1918 or in-cluster receivers fail until
  `HFAO_WEBHOOK_ALLOW_PRIVATE=true` is set; the alert's `delivery_errors` name
  the setting. Link-local and cloud-metadata addresses are always refused.
  Webhooks no longer use `HTTP_PROXY` / `HTTPS_PROXY`. Channels must be http(s)
  URLs: e-mail addresses are refused at creation, and existing ones are recorded
  as `unsupported channel` (§16 Q-33, Q-34).
- **`hfao up` listens on `127.0.0.1`** instead of `0.0.0.0`, and exits for any
  other `--host`, and for `--share`, until a user exists. Create one with
  `hfao user add NAME --role owner`, or let the first start create it: set
  `HFAO_ADMIN_USER` and `HFAO_ADMIN_PASSWORD_FILE` (Compose, `hfao up`), or
  `admin.user` and `admin.passwordSecretRef` (Helm). A cockpit container with
  neither restarts until a user exists. Its entrypoint is now `hfao`:
  `docker run IMAGE --port N` becomes
  `docker run IMAGE up --host 0.0.0.0 --port N` (Q-39, Q-49).
- **`hfao up` runs everything on DuckDB**: the cockpit, OTLP ingest (`:4318`), the
  MCP server (`:4319/mcp`) and the background workers. Do not start
  `python -m hfao.ingest.server` beside it. Commands that open the DuckDB file,
  such as `hfao query`, fail while it runs (Q-25).
- **On ClickHouse, start `hfao worker`** next to `hfao up` and ingest, exactly
  once. Without it nothing evaluates monitors or purges old data (Q-28).
- **Automatic attribution can call your judge.** With a provider key and its SDK
  installed, failing traces are sent to the judge model, at most 200 requests a day
  per process. The images now include the Anthropic and OpenAI SDKs, so a key that
  had no effect there does now. `HFAO_AUTO_JUDGE_DAILY_LIMIT` changes the limit, `0`
  turns it off (Q-28, Q-51, Q-52).
- **The default OpenAI judge is now `gpt-6-luna`.** OpenAI shuts the old one,
  `gpt-4o-mini`, down on 2027-01-14. If you set `HFAO_JUDGE_MODEL=gpt-4o-mini`
  yourself, change it before then (§8.1, Q-62).
- **Do not go back to an older version** after this one has opened a database: the
  costs of what the older one purges can be lost. DuckDB files get a helper table,
  `cost_daily_purged`. On ClickHouse the user needs `ALTER UPDATE` on `events` as
  well as `ALTER DELETE`, and the first start waits for deletions still pending there
  (Q-53).
- **Redis needs clearly more than 512 MiB.** The span and message streams may take 256 MiB
  each, for the whole deployment; ingest answers 429 from 80% of that. This replaces
  the limit of 1,000,000 batches. `RedisBuffer` has no `max_len` argument any more
  (Q-61).
- **Ingest starts without Redis** and answers 503 until it is there, instead of
  failing at start. Check the log, not only the process (Q-58).
- **Upgrade all ingest workers together.** An older worker takes a merged input with
  a system message for the span's own, and then ignores further messages for it
  (Q-56).
- **Large bodies need a shared directory.** The cockpit with the MCP server, ingest
  and the worker must all see `HFAO_BODIES_PATH`. If you launch the cockpit with your
  own `demo.launch()`, pass `app_kwargs=app_kwargs()` (Q-60).
- **Compose** — the base file has one service, `cockpit`, with all three ports;
  the `ingest` service moved to the ClickHouse overlay, which needs Docker Compose
  2.24.4 or later. An explicit `HFAO_DUCKDB_PATH=/data/hfao.duckdb` is now used as
  it is; the cockpit used to replace it (Q-25).
- **Helm** — the ClickHouse shape has a third Deployment, `worker`, with its own
  image (`imageWorker`). `hot.backend=duckdb` renders one pod with a volume. Upgrade
  with `--reset-then-reuse-values`: `--reuse-values` lacks the new `admin` section.
- **Ingest requires an API key once one exists.** If you have issued keys, for
  the MCP server for example, exporters without one now get 401. Set
  `HFAO_API_KEY` to a key of role `member` or above. The project must exist in
  the control plane under the id you send; unknown ones get 403. If the control
  plane cannot be reached, ingest answers 503 (Q-22).
- **Tags are redacted** like other free text, unless
  `HFAO_REDACTION_PROFILE=off`. The variable had no effect before; a value other
  than `off`, `standard` or `strict` now stops the process at start-up (Q-46).
- **`hfao.init()` patches the `mcp` package.** Tool calls send the trace context,
  session id and project name to every MCP server called, third-party servers
  included. `patch_mcp=False` turns it off (Q-40).
- **ClickHouse `scores` table.** Existing tables keep working with their old key,
  under which same-named scores on one observation within an hour still
  collapse. To fix that, run the statements in
  [docs/storage.md](docs/storage.md#upgrading-the-scores-table) (Q-27).
- **Parquet paths.** A project id is percent-encoded: `org/app` is written to
  `project_id=org%2Fapp/`. Delete the old `project_id=org/` tree before you
  export again into the same directory, or its rows are read twice (Q-47).
- **No judge, no Stage 3.** Without a usable model provider,
  `attribute_failure` skips the judge stage, logs a warning and sets
  `skipped_judge` (Q-29).
- **OpenAI Agents** now have their name as `agent_id`, so costs grouped by
  `agent_id` show them by name (Q-48).
- A custom `StorageBackend` needs five new methods: `replace_causal_edges`,
  `unpriced_calls`, `unattributed_failures`, `get_observations` and `project_ids`
  (Q-23, Q-28, Q-31, Q-43, Q-57). An unsupported control-plane DSN raises
  `ValueError` instead of `NotImplementedError`.

### Added

- **First owner from the environment** — `HFAO_ADMIN_USER` and
  `HFAO_ADMIN_PASSWORD_FILE` create the first cockpit user at start (Q-49).
- **Hugging Face Spaces** — the extra `hfao[space]`; the account that owns the Space
  becomes owner when it first signs in (Q-50). Not tested on a real Space.
- **Judge SDKs** — the extra `hfao[judge]` installs `anthropic` and `openai`; the
  images include it (Q-51).
- **Large bodies** — attribution and the MCP trace tools read them, up to 1 MiB per
  trace, and mark what they cut. The cockpit offers each one as a download (Q-60).
- **System messages** — `gen_ai.system.message` log events are merged into the input,
  first (Q-56).
- **Projects found in events** are registered while ingest is open, so that they get
  monitors, insights, retention and attribution (Q-57).
- **Unfinished webhook deliveries** are sent once more after a restart, for alerts
  under one hour old; receivers may see a duplicate (Q-59).
- **Progress of a refused batch** — a warning every 30 seconds while it is split
  (Q-55).
- **Auth** — API keys on `/v1/traces` and `/v1/logs`, with workspace and role
  checks (Q-22). Cockpit login with workspaces and roles, and `hfao user add`
  (Q-39).
- **Postgres control plane** — `postgresql://` DSNs with the new optional extra
  `hfao[postgres]` (psycopg 3) (Q-26).
- **Cost of ingested calls** — taken from OpenInference `llm.cost.*`, or computed
  from token counts and the price file named by `HFAO_PRICES_PATH`. The Costs
  tab says how many calls are unpriced (Q-43).
- **Redaction profiles** — `HFAO_REDACTION_PROFILE` is `off`, `standard` or
  `strict`; `strict` adds IPv4 addresses and an unsalted hash of `user_id`
  (Q-46).
- **Ingest** — `gen_ai` message log events are merged into their span (Q-23);
  `GET /metrics` with the backpressure counter, and one worker per CPU when Redis
  and ClickHouse are both configured (Q-24); `hfao ingest replay-dlq` (Q-44);
  reranker spans are marked in `metadata` (Q-45).
- **MCP trace context** — sent and received in `_meta` when
  `openinference-instrumentation-mcp` is not installed (Q-40).
- **One process on DuckDB** — `hfao up` serves cockpit, ingest and MCP and runs the
  workers. New option `--mcp-port`. A taken port or a failed start ends it with
  one message and exit code 1; SIGTERM writes the accepted spans first (Q-25).
- **`hfao worker`** — cost rollup, monitors, anomaly detection, retention and the
  new automatic causal attribution, for every project in the control plane (Q-28).
- **"Re-run causal attribution"** in the cockpit's Trace detail, also exported as
  `cockpit.write.rerun_attribution` (§10.2, Q-31).
- **Replay metadata** — ingest records the framework of a span, and the LangGraph,
  OpenAI Agents and Claude Agent helpers send the key a replay resumes from.
  For OpenAI Agents this is opt-in: `using_run_state(...)` (Q-42).

- **Examples** — seven example apps under `examples/` (SPEC §3, §12.3). Two
  run offline with no API keys and are exercised by
  `tests/acceptance/test_examples.py`: `multi-framework-a2a` (causal
  attribution across three framework span shapes, with Stage 2 replay) and
  `experiment-prompt-bake-off` (a two-variant experiment with paired
  statistics). The other five need their framework package and a model key;
  without them they exit 1 with an install or key message. The smolagents one
  uses `InferenceClientModel` (Q-38).
- **Perf gates** — the three SPEC §14.3 gates in `tests/perf` (`make perf`),
  outside the acceptance suite and CI. Workload choices follow the proposed
  default of §16 Q-37. The ingest sender parses the protobuf
  `ExportTraceServiceResponse` that `/v1/traces` returns. On a 4-CPU
  container: Causal Stage 1 on a 200-span trace took 0.047 s worst of 3
  (budget 2 s); Trace detail took 65 ms worst of 5 (budget 500 ms); ingest at
  the spec's full 60 s stored 300,000/300,000 spans at p99 52.6 ms
  in the last run (budget 100 ms).
- **Docs site** — mkdocs-material site under `docs/` (§15.2 week 11, Q-7),
  built with `uv run --extra docs mkdocs build --strict`. Reference pages for
  the CLI and MCP tools are generated by `docs/_gen/gen_reference.py`.
  `tests/acceptance/test_regressions_docs.py` runs the pages' snippets
  against their printed output and checks that the generated pages are
  current.
- **Cockpit** — launch offline eval runs from the Evals tab (echo runtime).

### Fixed

- **Older GenAI attribute names** — spans that use `gen_ai.usage.prompt_tokens`,
  `llm.usage.*`, `gen_ai.prompt.*` and other names from before the renaming keep their
  type, tokens, cost, content and tool calls. They were stored with zeros and no error
  (§5.2, Q-63).
- **Monitors about tool or LLM calls** — a monitor whose SQL a judge model wrote could
  filter on a `type` that does not exist and never fire. The prompt now names the types
  (§8.4). SQL is written once, so create an affected monitor again.
- **The judge is shown what failed** — in a trace of more than a few steps, the failed
  one was often not among the five that the judge sees, and it blamed another. Failed
  steps now come first (§8.1, Q-65).
- **Unusable judge answers** — an answer that was cut off, had no list of hypotheses or
  named only observations that the judge was not shown could count as "blames nothing"
  and delete the hypotheses of an earlier run. It is now a skipped judge, which keeps
  them. Unknown observations no longer push valid ones out of the top 5 (§8.1, Q-31,
  Q-64).
- **Percentile monitors on ClickHouse** — "p95 latency" failed at every evaluation. The
  backend now translates the aggregates that only DuckDB has; existing monitors start
  to work (§6.2, §8.4).
- **Costs of late events** — an event that arrives for a date retention has purged is
  added to its total. Before, late events were ignored and then replaced it. An event
  delivered again after its retention period is counted again (Q-53).
- **Cached tokens outside the prompt count** are charged on top when the reported total
  equals prompt + completion + cached (Q-54).
- **Redis outages** — ingest answers 503 with `Retry-After` when Redis does not
  answer, or answers too slowly, instead of hanging (Q-58).
- **Large ClickHouse purges** — a purge that takes longer than 5 minutes no longer
  fails on every pass, and does not hold up other calls (§6.4).
- **Stopping `hfao up`** no longer logs errors for background queries it cancelled
  itself (Q-25).
- **`GRADIO_SHARE`** is ignored when `apps/cockpit/cockpit.py` is run directly. A public
  tunnel needs `hfao up --share`, which requires a user (Q-49).
- **Judge replies without text**, such as a refusal, skip Stage 3 and keep earlier
  hypotheses. Monitor SQL inside a code fence is accepted (Q-51).
- **Settings** — a wrong value in a whole-number variable gives an error that names
  the variable (Q-52).

A subsystem audit against SPEC.md. Each fix has a regression test and cites
its SPEC section in the commit body. By area:

- **Large bodies (§6.6)** — the cockpit's trace view shows inputs and outputs
  over 64 KiB, up to 1 MiB for one view; they were blank. "Add to dataset"
  copies the whole body instead of an empty one.
- **Ingest (§5, §7)** — the Granian entry point builds the ingest stack in
  each worker (it answered HTTP 500 to every request); OTLP/HTTP replies are
  `Export*ServiceResponse` in the request's encoding, with `partial_success`
  for dropped spans; hex OTLP/JSON ids; gzip bodies; per-span failure
  isolation; `hfao.score.*` and `hfao.prompt.*` attributes reach `Score` and
  `Observation`; linear-time e-mail regex and redaction of all free-text
  fields; writer survives errors, drains on stop and dead-letters to disk;
  Redis backpressure and consumer fixes.
- **Ingest, second audit (§5.3, §7.2, §14.3)** — a token count, duration or
  prompt version too large for its column no longer dead-letters every span in
  the batch, and malformed JSON strings no longer fail the request with a 500;
  OpenInference messages keep their tool calls and text parts; cheaper
  redaction, smaller write chunks and a frozen start-up heap cut p99 latency.
- **Isolation and redaction, second audit (§6.5, §13.5)** — DuckDB's `stats()`
  let project-scoped SQL read the smallest and largest values of other
  projects' columns; it is refused. Secrets after an escaped newline in a JSON
  body are now redacted, and the body stays valid JSON. Ask HFAO shows model
  names and evidence literally instead of rendering their markdown.
- **Dependencies, second audit** — locked packages with published
  vulnerabilities moved to fixed releases, and the Python images to 3.13. Left
  over: one Pillow advisory with no fix, plus Pillow, filelock and dnspython
  on Python 3.10, which their fixed releases no longer support. `fastmcp` is
  capped below 4: with it, the cockpit started without its MCP server.
- **Storage and routing, second audit (§6.4, §9.2, Q-19)** — `search_traces`
  returns one summary per trace instead of one row per matching span; every
  subscription glob (`*_per_hour`, not only a trailing `*`) is delivered;
  bodies of project ids such as `org/app` are pruned by retention.
- **Smaller fixes, second audit** — every member of a gzip body is read;
  malformed indices, metadata or score sources no longer cost the span; `duckdb`
  is limited to 1.2 up to 2, the versions that work; many doc pages and example
  READMEs corrected.
- **Storage (§6)** — user SQL is scoped to the project and cannot reach host
  files, including `list_traces` `where` fragments and ClickHouse CTEs; UTC
  timestamps; atomic DuckDB cost rollup; ClickHouse DSN, row versions and
  purge cutoff; Parquet export streams through Arrow.
- **Causal (§8.1)** — Stage order 1 → 2 → 3; a `success` score below 0.5
  triggers attribution; the judge chain skips providers without an SDK or
  credential, and `HFAO_JUDGE_MODEL` goes to the configured provider, or to
  Hugging Face as the last fallback;
  linear Stage 1 matching; per-edge `replay_supported`; hardened Stage 3
  parsing.
- **Eval and experiments (§8.2, Q-10)** — `llm_judge` sends the rubric,
  input and output; offline runs time the runtime call and record `None`
  for no data; calibration RMSE is a true RMSE; exact `paired_t`, `sign_test`
  and small-sample Wilcoxon p-values; consistent experiment lifecycle.
- **Monitors and insights (§8.4, Q-18, Q-19)** — NL→SQL uses the configured
  judge when one is usable; monitors run once per window; no-data results do
  not alert; anomaly KS ties and calibration scope; routing isolates channel
  failures. Webhook delivery counts only a 2xx response as success (redirects
  are not followed and are failures). Failed deliveries record
  `HTTP <status>` or `HTTP request failed`, never the response body or
  exception text, including when the URL is malformed or the hostname fails
  IDNA encoding.
- **MCP (§9)** — RBAC, read-only mode and audit on every write tool
  (`score_observation`, `create_subscription`, `run_eval`); `list_traces`
  `where` is held to an allow-listed grammar; unknown and foreign projects get
  the same denial; tool errors stop leaking internals.
- **Cockpit (§10)** — only `cockpit.read.*` / `cockpit.write.*` handlers are
  exported over Gradio MCP; Add to dataset, alert history, cost
  chart and subscriptions are wired; input validation; Ask HFAO routing;
  safe span tree; escaped chat content.
- **Auth (§13)** — API-key issue and revoke are scoped to the actor's
  workspace and rank; a revoked actor key is reported as revoked; typed
  OIDC / HF OAuth errors, issuer check and required nonce.
- **CLI** — `python -m hfao.cli` runs; every storage command honours
  `HFAO_BACKEND`; `hfao migrate` uses the configured control-plane DSN;
  `retention run --project` is scoped; `parquet export --from` alone works;
  `hfao up` reports a missing cockpit package instead of a traceback.
- **SDK and instrumentations (§12)** — HFAO-owned tracers, safe generator
  spans, no session baggage leak; OpenAI Agents processor fixes.
- **Deploy and packaging (§6.1)** — runtime imports declared in
  `pyproject.toml`; buildable Python images with real entrypoints; ClickHouse HTTP port; honest Helm defaults; CI runs
  the §14.1 coverage gate and builds the images.
- **Docs** — README, the docs site and the example READMEs were re-checked
  against this tree; statements that the fixes made false were removed.
- **Results that disagreed with storage** — a batch with a refused row
  dead-letters that row, not the whole batch (Q-44); Stage 1 returns one edge per
  pair of observations, as stored (Q-30); re-running attribution replaces the
  earlier edges of the stages that ran (Q-31); `list_traces` with a filter
  summarises the whole trace (Q-41); handoffs of the OpenAI Agents SDK yield
  `HANDOFF` edges (Q-48).
- **Costs and scores (Q-27)** — ClickHouse no longer counts an event twice when it
  is written again, and keeps scores that differ only in time. On both backends
  daily costs outlive the events retention deletes. Repeated or simultaneous
  purges on ClickHouse no longer change them.
- **Message events (Q-23)** — messages merged into a span survive when the client
  sends the span again, when two workers merge at once and when the server stops
  with a backlog. Messages that wait for their span have a limit of their own,
  which closes `/v1/logs` only.
- **Ingest under failure** — an overloaded ClickHouse no longer causes a batch to be
  split row by row; `hfao ingest replay-dlq` can run twice at once; a shared
  compressor no longer crashes the server; body files are written atomically.
- **Postgres control plane** — a connection that goes silent fails after 5 seconds
  instead of blocking ingest and the cockpit. Lookups with a NUL character find
  nothing; writes with one are refused with a readable error (Q-26).
- **SQLite control plane** — processes that start together no longer fail with
  "database is locked"; prompt owners are matched case-sensitively.
- **Webhooks (§8.4)** — a delivery ends after 10 seconds and its response body is
  not read, so one slow receiver no longer stops the others. httpx no longer logs
  the webhook URL.
- **Redaction** — a card number beside other digits is found (Q-46).
- **Causal re-run** — a verified replay edge is kept when only its own replay fails
  (Q-31). On ClickHouse `list_traces` reports the session and user id (Q-41).

### Resolved §16 questions

- **Q-20** (2026-06-03) — Stage 2 counterfactual replay pulled forward.
- **Q-18** (2026-06-04) — proactive anomaly surfacing.
- **Q-19** (2026-06-04) — insight routing intelligence.

- **Q-22 … Q-61** (2026-12-25) — forty gaps, resolved as proposed. Implemented
  under this heading, except Q-35 (MCP SSO, deferred to after v1.0.0).

Q-63, older GenAI attribute names, was resolved on 2026-12-26; Q-62, the successor of
the OpenAI judge model, Q-64, what counts as a judge's answer, and Q-65, which steps
the judge sees, on 2026-12-28.

What still does not work is listed in
[docs/known-limitations.md](docs/known-limitations.md).

## [1.0.0] — unreleased (packaging prepared 2026-06-06; not tagged or published)

Prepared as the first public, installable cut: a packaging-and-onboarding
step on top of the M2 feature set, aimed at making the closed eval-trace loop
runnable with no API keys and no cloud account. It has not been tagged or
published, so `pip install hfao` does not work yet. The M3
deep-differentiation items were still in progress when this entry was
written — it does **not** claim them as done.

**Test gate when this entry was written:** 270 passed / 6 skipped on the full
suite. (The command was recorded as `uv run pytest -m "not acceptance"`; no
test carries an `acceptance` marker, so that expression selects every test.)

### Added

- **`scripts/demo.sh`** — a one-command, asciinema-ready walkthrough of the
  whole loop with **zero API keys**: `hfao migrate` → `hfao up` (boots the
  Cockpit and waits for HTTP 200) → a sample agent emits OTel GenAI spans via
  the in-process ingest path → `hfao query` prints the captured trace → a
  golden dataset is seeded → `hfao eval run --gate` scores it and exits 0.
  The "LM" is the built-in `echo` runtime (returns the input unchanged), so
  the `exact_match` gate passes deterministically offline. Runs against an
  isolated throwaway `$HFAO_DEMO_HOME` and tears the cockpit down on exit.
- **`scripts/demo_seed_eval.py`** — idempotent seeder for the demo's
  deterministic `goldens` dataset (`expected_output == input`). Inlines the
  project/workspace bootstrap so it has no dependency on the non-packaged
  `apps/` tree.

### Packaging

- `pyproject.toml`: distribution name `hfao`, version `1.0.0`, runtime
  dependencies pinned to floors, the `hfao` console script entry point, and
  the `presidio` / `dev` extras. The wheel ships `packages/hfao` only; the
  `apps/` cockpit tree is a source-checkout concern, so `hfao up` needs a
  checkout. (Several directly imported packages were later found to be
  undeclared, which broke a clean wheel install; fixed under [Unreleased].)

### Not in this release (owner credentials / irreversible)

- No PyPI upload, no `git tag v1.0.0`, no Hugging Face Space deploy, no
  container images pushed. Each needs the owner's credentials: build with
  `uv build` and upload to PyPI, tag the release commit `v1.0.0`, push the
  `ghcr.io/f8n-ai/hfao-*` images, and deploy the Space. There is no release
  runbook in this repository.

## [0.5.0] — 2026-06-02 — M2: Phase 1 feature parity + Experiment primitive (milestone; not tagged)

The closed eval-trace loop is operational end-to-end. Every §15.2 Week-1
through Week-8 line is on `main` except the Q-10a-gated experiment runner,
which landed in PR #16 alongside its schema. M2 definition-of-done per §15.1
is satisfied.

**Test gate at v0.5.0:** 196 passed / 6 skipped (the skips are ClickHouse
testcontainer + optional Presidio paths).

### Added — Phase 1 insight engines

- **Causal attribution** (PR #12). `compute/causal/static.py` (Stage 1
  lexical/structural extraction: parent/child, HANDOFF, TOOL_DEPENDENCY,
  PROMPT_CONDITIONING, retrieval→generation) + `compute/causal/judge.py`
  (Stage 3 LLM judge with pluggable backends: Anthropic, OpenAI, HF
  Inference, Deterministic). Pipeline orchestrator + per-framework
  `replay_supported` registry. AC §8 causal subset, 18 tests.
- **Eval engine** (PR #13). 8 built-in evaluators (`exact_match`,
  `regex_match`, `json_schema_match`, `levenshtein_ratio`, `llm_judge`,
  `latency_p95`, `cost_per_call`, `tool_use_correct`). Offline runner,
  HTTP / echo runtimes, deterministic online sampler. CI gate parser
  (`hfao eval run --gate "exact_match>=0.9"` exits 1 on fail). Judge ↔
  human calibration with `Score.calibration_bias`. MCP `run_eval` tool
  now executes (no more `NotImplementedError`).
- **Cost rollup** (PR #14). DuckDB `refresh_cost_rollup()` + 60s
  background worker; ClickHouse SummingMergeTree MV. Pivot by any subset
  of (date, user_id, agent_id, model, prompt_name).
- **Monitor engine** (PR #14). NL→SQL with keyword-template generator
  (deterministic) and LLM-driven generator (fallback-safe). SQL is
  **frozen on create** per §8.4 — re-evaluation never regenerates.
  Threshold breach → audit-logged Alert + outbound webhook with delivery
  tracking. `cockpit_create_monitor` exposes the flow.
- **Retention worker** (PR #15). Per-project `RetentionPolicy` with
  per-tier `*_days` (`0` disables that tier). DuckDB count-then-DELETE,
  ClickHouse `ALTER TABLE DELETE`. Daemon thread + `hfao retention
  {set,run,show}` CLI.
- **Experiment primitive** (PR #16). Six msgspec Structs:
  `ExperimentDefinition` (immutable, Q-10a.3 Option B), `Experiment`
  (mutable runtime state), `Variant` (axis-tagged, `config_hash =
  sha256:HEXDIGEST` of canonical JSON per Q-10a.1 Option A), `Pairing`
  (matched runs), `Verdict` (one per evaluator, append-only per Q-10a.2
  Option A), `ExperimentRun`. Multi-variant tournament runner with
  bootstrap CIs + paired statistics (Wilcoxon signed-rank default,
  paired-t, sign-test). `verdict_matrix()` aggregation helper.

### Added — Surfaces

- **MCP server** (PR #9). FastMCP Streamable HTTP at `:4319/mcp` with the
  full §9.2 read tool surface + gated `score_observation` write +
  `explain_failure` prompt + `hfao://traces/{project}/{trace_id}`
  resource. Per-request Bearer / HTTP Basic auth with workspace
  isolation. The MCP-native queryability pillar.
- **Cockpit round 2** (PR #10). The remaining 8 §10.2 tabs: Datasets,
  Prompts, Evals, Annotations, Monitors, Costs, Settings, Ask HFAO. The
  Ask HFAO copilot routes natural-language questions through the MCP
  surface.
- **Auth and multi-tenancy §13** (PR #11). `Permission` enum (15 perms),
  cumulative role grants, generic OIDC client with RS256 + JWKS
  verification, HF Hub token verifier. Settings changes route through
  RBAC + audit log.
- **Tier-2 instrumentation harness** (PR #15). One shared catalog covering
  CrewAI, AutoGen, DSPy, LlamaIndex, Haystack, Pydantic AI, Google ADK,
  AWS Strands, LiteLLM, MCP. Community PRs add a framework with a single
  catalog entry; no per-framework AC test file.
- **`hfao parquet export`** (PR #15). Materialises hourly Parquet shards
  per §4.4 partition convention; optional `--hf-bucket` upload via
  `huggingface_hub`. The v1 manual warm-tier path per §16 Q-13.

### Added — Docs

- **README rewrite** (PR #15). Leads with the Q-9 three-pillar framing
  (standards-nativeness, MCP-native queryability, closed eval-trace
  loop). Insight-surface table, deployment-shape matrix, framework
  tiers, quickstart with CI snippet.

### Resolved §16 questions

The audit trail of every design decision since launch lives in §16.1:

- **Q-9** (2026-04-19) — three-pillar reframe.
- **Q-10 / Q-10a** (2026-04-19 / 2026-05-31) — Experiment primitive
  greenlight (A/A/B).
- **Q-11** (2026-04-19) — SvelteKit console deferred to v2.0.
- **Q-12** (2026-04-19) — Tier 1 / Tier 2 framework split.
- **Q-13** (2026-04-19) — DuckLake auto-sync deferred to v1.1, CLI
  parquet export in v1.
- **Q-14** (2026-04-19) — AgentXAgent stays in a separate repo.
- **Q-17** (2026-05-29) — Week 6 ordering.

### Filed (pending greenlight at the time; all three resolved since, see [Unreleased])

- **Q-18** — proactive anomaly surfacing (`Insight` schema + `AnomalyEngine`).
- **Q-19** — insight routing intelligence (`Subscription` model).
- **Q-20** — pull Stage 2 counterfactual replay forward from Week 11.

## [0.1.0] — M1: Walking skeleton (milestone; not tagged)

Initial release. OTLP ingest, DuckDB hot tier, cockpit renders a trace,
MCP returns `list_traces` / `get_trace`, single-binary deploy via
`hfao up`. Weeks 1–5 of §15.2.
