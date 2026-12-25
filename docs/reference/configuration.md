# Configuration

HFAO is configured through environment variables, read once per process by
`hfao.config.HFAOConfig.from_env()`. There is no configuration file.

This page lists every variable in SPEC Appendix A, checked one by one against
`packages/hfao/config.py` and against the code that consumes each setting.
Defaults in the table were read back from a process started with an empty
environment.

## Variables in SPEC Appendix A

"Consumed by" says what actually uses the value. "Parsed only" means the value
is read into `HFAOConfig` and nothing acts on it.

| Variable | Default in code | Consumed by | Matches Appendix A? |
| :-- | :-- | :-- | :-- |
| `HFAO_BASE_URL` | `http://localhost:4318` | SDK exporter target (`{base_url}/v1/traces`) | yes |
| `HFAO_API_KEY` | unset | SDK sends it as `Authorization: Bearer …` | yes — ingest requires it once a key has been issued ([Ingest](../ingest.md#authentication)) |
| `HFAO_PROJECT` | `default` | SDK resource attribute; ingest default project; CLI and cockpit default project | yes |
| `HFAO_ENVIRONMENT` | `production` | SDK resource attribute | yes |
| `HFAO_BACKEND` | `duckdb` | ingest app, cockpit, eval runner, every `hfao` CLI command that opens storage | yes — `hfao parquet export` is DuckDB-only and exits with an error under `clickhouse` ([Storage](../storage.md#hot-tier-clickhouse)). Any value other than `duckdb` or `clickhouse` raises `ValueError`. |
| `HFAO_DUCKDB_PATH` | `/data/hfao.duckdb` | every DuckDB open | yes — with a fallback, see [below](#path-defaults-and-fallbacks) |
| `HFAO_CLICKHOUSE_DSN` | unset | ClickHouse backend | yes |
| `HFAO_CONTROL_PLANE_DSN` | `sqlite:///data/control.db` | control plane | **mismatch in effect** — three slashes make it relative to the working directory, see [below](#path-defaults-and-fallbacks). Also accepts `postgresql://` and `postgres://` with the extra `hfao[postgres]` ([Storage](../storage.md#control-plane)). |
| `HFAO_REDIS_URL` | unset (in-memory buffer) | ingest buffer | yes |
| `HFAO_BODIES_PATH` | `/data/bodies` | body offload store; `hfao retention run` | **mismatch** — Appendix A also lists `s3://hfao-bodies`; only a local directory is implemented |
| `HFAO_HF_BUCKET` | unset | **parsed only** | **mismatch** — nothing reads it; `hfao parquet export` takes `--hf-bucket` instead |
| `HFAO_MCP_READ_ONLY` | `false` | MCP server write tools | yes — true for `1`, `true`, `yes`, `on` (case-insensitive). `score_observation`, `create_subscription` and `run_eval` are refused when it is true ([MCP](../mcp.md#read-only-mode)). |
| `HFAO_JUDGE_PROVIDER` | `anthropic` | `select_judge` | yes — one of `anthropic`, `openai`, `hf`; anything else raises `ValueError` |
| `HFAO_JUDGE_MODEL` | `claude-haiku-4-5` | `select_judge` | yes — given only to the configured provider (`HFAO_JUDGE_PROVIDER`), and to `openai` only when you change it from the default. An Anthropic or OpenAI fallback uses its own default (`claude-haiku-4-5`, `gpt-4o-mini`; for OpenAI, [set a model before 2027-01-14](../causal/index.md#judges)). `hf`, configured or as a fallback, is used only when this variable differs from the default ([Causal attribution](../causal/index.md#judges)) |
| `HFAO_AUTO_JUDGE_DAILY_LIMIT` | `200` | [automatic attribution](../causal/index.md#automatic-attribution) in `hfao up` and `hfao worker` | yes (§16 Q-52) — requests to the judge per UTC day and process; `0` is off, a negative value raises `ValueError` |
| `HFAO_ADMIN_USER`, `HFAO_ADMIN_PASSWORD_FILE` | unset | `hfao up`, at start-up | yes (§16 Q-49) — the [first owner](../auth.md#the-first-user-from-the-environment), created only while no user exists. Set both or neither. Ignored on a Hugging Face Space. |
| `HFAO_OIDC_ISSUER_URL` | unset | **parsed only** | **mismatch** — no code builds an OIDC flow from it ([Auth](../auth.md#single-sign-on)) |
| `HFAO_OIDC_CLIENT_ID` | unset | **parsed only** | same |
| `HFAO_OIDC_CLIENT_SECRET` | unset | **parsed only** | same |
| `HFAO_REDACTION_PROFILE` | `standard` | ingest server, `hfao seed`, `hfao ingest send` | yes — `off`, `standard` or `strict`; anything else raises `ValueError` ([Ingest](../ingest.md#redaction)) |
| `HFAO_WEBHOOK_ALLOW_PRIVATE` | `false` | monitor and subscription webhooks | yes (§16 Q-33) — allows loopback, RFC 1918 and other non-public addresses. Link-local and cloud-metadata addresses stay blocked ([Monitors](../monitors.md#channels)). Set it both where monitors are created and where they run. |
| `HFAO_PRICES_PATH` | unset | ingest server, at start-up | yes (§16 Q-43) — JSON file of model prices ([Cost](../cost.md#price-file)) |
| `OTEL_SEMCONV_STABILITY_OPT_IN` | — | **not read by HFAO** | **mismatch** — Appendix A recommends `gen_ai_latest_experimental`; no HFAO code reads the variable. Your instrumentation library may. |

A second naming inconsistency is inside the specification itself: SPEC §13.3
calls the OIDC variables `OIDC_ISSUER_URL`, `OIDC_CLIENT_ID` and
`OIDC_CLIENT_SECRET`, while Appendix A and `config.py` use the `HFAO_OIDC_*`
names. The code follows Appendix A.

## Variables in the code but not in Appendix A

`config.py` reads four more variables that Appendix A does not list:

| Variable | Default | Meaning |
| :-- | :-- | :-- |
| `HFAO_INGEST_HOST` | `0.0.0.0` | bind address of `python -m hfao.ingest.server`. `hfao up` uses its `--host` for ingest unless this is set. |
| `HFAO_INGEST_PORT` | `4318` | ingest port, for `python -m hfao.ingest.server` and `hfao up` |
| `HFAO_INGEST_MAX_BODY_BYTES` | `4194304` (4 MiB) | larger request bodies get HTTP 413 |
| `HFAO_BODY_OFFLOAD_THRESHOLD_BYTES` | `65536` (64 KiB) | `input` / `output` larger than this is [offloaded](../storage.md#body-offload) |

The cockpit and MCP ports are options of [`hfao up`](cli.md#hfao-up).

## Path defaults and fallbacks

The Appendix A defaults point at `/data`, which is right for the container
images and usually not writable elsewhere. When a variable is **not set**,
`hfao` commands therefore use the working directory. A value you set is always
used as it is, `/data/…` included.

| Variable not set | `hfao` commands, `hfao up` included | `python -m hfao.ingest.server`, your own scripts |
| :-- | :-- | :-- |
| `HFAO_DUCKDB_PATH` | `./hfao.duckdb` | `/data/hfao.duckdb` |
| `HFAO_BODIES_PATH` | `./hfao-bodies` | `/data/bodies` |
| `HFAO_CONTROL_PLANE_DSN` | `sqlite:///data/control.db`, that is `./data/control.db` | the same |

In an empty directory with both variables unset, `hfao migrate` printed

```text
✓ hot-tier schema initialised — backend=duckdb
path=<cwd>/hfao.duckdb
✓ control plane schema initialised — dsn=sqlite:///data/control.db
```

and created `./hfao.duckdb` and `./data/control.db`.

Note the control plane: `sqlite:///data/control.db` has three slashes, which means
a path **relative to the working directory**, not `/data/control.db`. SPEC §6.1 gives the intended
location as `/data/control.db`, and the Compose file uses the four-slash form
`sqlite:////data/control.db`.

To keep the data in one place wherever you start a command, set the three paths,
as
[Getting started](../getting-started.md#choose-where-data-lives) does:

```bash
export HFAO_DUCKDB_PATH="$PWD/.hfao/hfao.duckdb"
export HFAO_CONTROL_PLANE_DSN="sqlite:///$PWD/.hfao/control.db"
export HFAO_BODIES_PATH="$PWD/.hfao/bodies"
```

## Credentials for model providers

HFAO has no variables for model API keys. The judges construct the provider
SDKs' default clients, which read their own environment variables (the Compose
file passes `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` and `HF_TOKEN` through for
this purpose). No judge was run against a real provider for these docs.

A variable that takes a whole number stops the process with a message that names it
if the value is something else.

## Not configurable through the environment

- Single redaction kinds, `hash_only` and Presidio: pass a `Redactor` to
  `hfao.ingest.server.create_app`.
- Batch size, flush interval, retry schedule and the backpressure threshold of
  the ingest writer: constants in `hfao/ingest/server.py`.
- Intervals and limits of the [background workers](../storage.md#background-workers),
  such as the 10 traces a minute of automatic attribution: constants in the code.
  Only its daily limit is a variable.
- Limits and time-outs of the Redis buffer: constants in `hfao/ingest/buffer.py`.
- Retention periods: per-project policies in the control plane
  ([Retention](../retention.md)).
