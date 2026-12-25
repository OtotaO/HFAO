# Storage & deployment shapes

HFAO keeps data in three places (SPEC §6):

| Tier | Holds | Implementations in the tree |
| :-- | :-- | :-- |
| **Hot tier** | observations, scores, causal edges, the daily cost rollup | `DuckDBBackend`, `ClickHouseBackend` |
| **Control plane** | workspaces, projects, API keys, prompts, datasets, monitors, experiments, insights, subscriptions, retention policies, audit log | `ControlPlane` — SQLite, or Postgres with the extra `hfao[postgres]` |
| **Body store** | `input` / `output` bodies over the offload threshold | `LocalBodyStore` — local filesystem only |

!!! note "What was run"
    Everything on this page that concerns DuckDB, SQLite and the local body
    store was exercised. The acceptance tests also ran against ClickHouse 24.8,
    Postgres 16 and Redis 7, with `hfao up`, `hfao worker` and the ingest server
    as separate processes. The images, the Compose stacks and the Helm chart were
    **not** run: no Docker daemon or `helm` binary was available. `docker compose
    config` accepts both Compose files.

## The backend boundary

`hfao.storage.StorageBackend` is a `typing.Protocol`. The ingest server, the
MCP tools, the eval engine, the causal pipeline and the cockpit take a
`StorageBackend` and never issue SQL themselves.

| Method | Purpose |
| :-- | :-- |
| `init_schema()` | Create tables and views if missing. Idempotent. |
| `write_events(events)` / `write_scores(scores)` / `write_causal_edges(edges)` | Append rows; return the count written. |
| `get_trace(project_id, trace_id)` | Current version of every observation in a trace. |
| `get_observations(keys, *, started)` | Single observations by key; ingest merges log messages into them. |
| `project_ids()` | Every project with stored events. |
| `unattributed_failures(project_id, …)` | Recent failing traces without causal edges, for automatic attribution. |
| `replace_causal_edges(project_id, trace_id, edges, methods)` | Replace a trace's edges of the given methods; keep the others. |
| `list_traces(project_id, *, where_sql, limit, offset)` | One summary row per trace. `where_sql` selects the traces in which at least one observation matches; each summary covers the whole trace. |
| `search_traces_text(project_id, query, *, limit)` | Substring search over names and bodies; one `list_traces`-shaped row per matching trace. |
| `get_scores(project_id, trace_id)` / `get_causal_edges(project_id, trace_id)` | Rows attached to a trace. |
| `refresh_cost_rollup()` / `cost_rollup(project_id, *, date_from, date_to, group_by)` / `unpriced_calls(project_id, *, date_from, date_to)` | See [Cost](cost.md). |
| `purge_old(project_id, *, before)` | Delete hot rows older than a cutoff. See [Retention](retention.md). |
| `execute_readonly_sql(project_id, sql)` | Project-scoped read-only SQL. |
| `close()` | Release the connection. |

### Read-only SQL

`execute_readonly_sql` is what monitors, anomaly probes and the MCP insight
tools run through. On DuckDB:

- the statement must start with `SELECT`, `WITH`, `SHOW` or `DESCRIBE`;
  anything else raises `PermissionError`;
- `events`, `events_current`, `scores`, `causal_edges` and `cost_daily` are
  shadowed by CTEs filtered to the given project, so a query cannot read
  another project's rows;
- functions that reach past those rows are refused, among them `stats()`,
  which prints the smallest and largest value of the whole column.

The first two properties were checked: `DELETE FROM events` was rejected with
`Only SELECT/WITH/SHOW/DESCRIBE queries are allowed`, and a query run
for a second project returned no rows from the first.

## Hot tier: DuckDB

One file (`HFAO_DUCKDB_PATH`) or `":memory:"`. Tables `events`, `scores`,
`causal_edges`, `cost_daily`, plus the `events_current` view that picks the
highest `event_version` per observation
([Data model](concepts/data-model.md#versioning-and-dedup)).

DuckDB allows one process per file. `hfao up` is that process: it runs the
cockpit, OTLP ingest, the MCP server and the background workers on one shared
connection. While it runs, every other command that opens the file fails with
"DuckDB file … is locked by another process": `migrate`, `query`, `dashboard`,
`seed`, `ingest send`, `ingest replay-dlq`, `eval run`, `retention run` and
`parquet export`. Stop it first. Commands that only touch the control plane, such
as `hfao user add` and `hfao retention set`, can run beside it.

## Hot tier: ClickHouse

`ClickHouseBackend(dsn)` implements the same protocol with
`clickhouse-connect`. It is selected when `HFAO_BACKEND=clickhouse` by:

- the ingest app (`build_default_app`),
- the cockpit,
- the eval runner,
- every `hfao` CLI command that opens storage (`migrate`, `seed`, `query`,
  `ingest send`, `dashboard`, `retention run`).

`hfao parquet export` supports only DuckDB. Under ClickHouse it exits 2 with
"hfao parquet export is not supported with HFAO_BACKEND=clickhouse; it uses
DuckDB's COPY ... TO PARQUET".

### Upgrading the `scores` table

New installs sort `scores` by `timestamp` last. A table created by an older
version keeps its key and keeps working, but it still keeps only one of several
scores with the same name on one observation within an hour. ClickHouse cannot
add a column to an existing key, so rebuild the table, with every HFAO process
that writes stopped:

```sql
CREATE TABLE scores_new AS scores ENGINE = ReplacingMergeTree(event_version)
  PARTITION BY toYYYYMM(timestamp)
  ORDER BY (project_id, toStartOfHour(timestamp), trace_id, observation_id, name, timestamp);
INSERT INTO scores_new SELECT * FROM scores;
EXCHANGE TABLES scores AND scores_new;
DROP TABLE scores_new;
```

`EXCHANGE TABLES` needs the default `Atomic` database engine. Scores that were
already merged away are gone.

### Costs of purged dates

Both backends upgrade themselves when a newer version first opens the database. Do
not go back to an older version afterwards: the costs of what it purges can be lost.
On DuckDB they are kept in a helper table, `cost_daily_purged`, which user SQL cannot
query.

## Control plane

`ControlPlane(dsn)` accepts `sqlite:///…` and `postgresql://…` (or
`postgres://…`) DSNs; any other scheme raises `ValueError`. Postgres needs
psycopg 3, from the optional extra:

```bash
uv sync --extra postgres
export HFAO_CONTROL_PLANE_DSN=postgresql://hfao:secret@db.example.com:5432/hfao_control
```

Both use the same tables, created by `hfao migrate` or on first use. There is no
command to copy a SQLite control plane into Postgres. Two differences:

- A Postgres statement that gets no answer for 5 seconds, a lock wait included, is
  an error, and the connection is dropped. A read is tried again on a new one.
- Postgres text cannot hold a NUL character. A write that contains one is refused
  with an error that says so; a trace with a NUL in its input cannot become a
  dataset item, for example. SQLite stores it.

SQLite DSNs follow the SQLAlchemy convention: three slashes is a relative
path, four is absolute.

| DSN | File |
| :-- | :-- |
| `sqlite:///data/control.db` (the default) | `./data/control.db`, relative to the working directory |
| `sqlite:////data/control.db` | `/data/control.db` |
| `sqlite:///:memory:` | in-memory |

Every control-plane row carries a `project_id` or `workspace_id`; lookups take
the owning id as an argument and raise `KeyError` for a row that belongs to a
different one.

## Body offload

At ingest, an `input` or `output` whose UTF-8 encoding is larger than
`HFAO_BODY_OFFLOAD_THRESHOLD_BYTES` (64 KiB by default) is:

1. zstd-compressed and written to
   `{HFAO_BODIES_PATH}/{project_id}/{trace_id}/{observation_id}.{input|output}.json.zst`;
2. replaced in the row by an empty string, with `input_ref` / `output_ref` set to the
   `file://` URI of that file.

These readers fill the bodies in again, up to 1 MiB per trace, and mark what they
cut or cannot read: the cockpit's trace view, the MCP tool `get_trace` and trace
resource, and causal attribution. The smallest bodies go first, and none gets more
than an equal share of what is left, so a trace with less than 1 MiB of large bodies
is read whole. The cockpit also offers each body as a
[download](cockpit.md#large-bodies), and "Add to dataset" copies the whole body.
SQL and text search see an empty string.

The cockpit (with the MCP server), ingest and the worker must therefore see the same
directory. Only local paths are implemented: passing `s3://hfao-bodies` creates a
local directory literally named `s3:`.
There is no S3, MinIO or HF Bucket body store, and no per-project encryption
of offloaded bodies (SPEC §13.5).

## Background workers

| Worker | Every | Does |
| :-- | :-- | :-- |
| Cost rollup | 60 s | [refreshes the daily costs](cost.md#the-daily-rollup) (on DuckDB; ClickHouse needs none) |
| Monitors | 60 s | [evaluates each monitor that is due](monitors.md#scheduling) |
| Anomaly detection | 5 min | [looks for insights](insights.md#scheduling) |
| Retention | 24 h, first at start | [purges per stored policy](retention.md) |
| Causal attribution | 60 s | [explains recent failing traces](causal/index.md#automatic-attribution) |
| Projects | 60 s, first at start | registers projects found in events, while ingest is open |

With DuckDB `hfao up` runs them. With ClickHouse they are a process of their own,
`hfao worker`, which refuses to start on DuckDB:

```console
$ HFAO_BACKEND=duckdb uv run hfao worker
hfao worker: with DuckDB one process owns the file, and `hfao up` already runs the workers in it.
Set HFAO_BACKEND=clickhouse to run them separately.
```

Run exactly one `hfao worker` per deployment. A second sends every alert twice,
and nothing stops you from starting one.

They cover every project in the control plane, and read that list again on each
pass. The configured `HFAO_PROJECT` is registered in the `default` workspace at
start.

While no live API key exists, clients can write to any project id, and the workers
register the ids they find in events in the `default` workspace. Issuing a key stops
this. The projects registered until then stay, and if every key is revoked it
starts again. A client that invents ids gets a control-plane row for each, at most
500 a minute.

## Deployment shapes

### Single process (verified)

`hfao up` with DuckDB, SQLite and local bodies on one machine. This is the shape
[Getting started](getting-started.md) walks through.

### Separate processes on ClickHouse

Three processes with the same `HFAO_*` variables; ClickHouse, Postgres and Redis
are yours to run:

```bash
uv sync --extra postgres
export HFAO_BACKEND=clickhouse
export HFAO_CLICKHOUSE_DSN=clickhouse://hfao:hfao@localhost:8123/hfao
export HFAO_CONTROL_PLANE_DSN=postgresql://hfao:hfao@localhost:5432/hfao_control
export HFAO_REDIS_URL=redis://localhost:6379/0
export HFAO_BODIES_PATH=/srv/hfao/bodies

PYTHONPATH=. uv run hfao up              # cockpit :7860 and MCP :4319
uv run python -m hfao.ingest.server      # OTLP :4318
uv run hfao worker                       # background workers
```

These three commands were run against live servers, and a trace sent to the
ingest server came back from `hfao query`. Without `HFAO_REDIS_URL`, ingest
buffers in memory and runs one process. All three must see the same
`HFAO_BODIES_PATH`, or large bodies cannot be read and are never deleted. The ClickHouse
user needs `ALTER UPDATE` and `ALTER DELETE` on `events`, for retention.

### Docker Compose (not run)

| File | Services |
| :-- | :-- |
| `docker-compose.yml` | one service, `cockpit`, which runs `hfao up` with DuckDB and SQLite; ports 7860, 4318 and 4319; everything on the volume `hfao-data` |
| `docker-compose.clickhouse.yml` (overlay) | `cockpit` (7860, 4319), `ingest` (4318), `worker`, `clickhouse` (24.8), `postgres` (16), `redis` (7) |

The container needs a cockpit user to start. Put a password in a file and name both:

```bash
(umask 077; openssl rand -base64 18 > admin-password)
export HFAO_ADMIN_USER=admin HFAO_ADMIN_PASSWORD_FILE=./admin-password
docker compose up -d
```

With ClickHouse, start both files instead:

```bash
export HFAO_ADMIN_USER=admin HFAO_ADMIN_PASSWORD_FILE=./admin-password
docker compose -f docker-compose.yml -f docker-compose.clickhouse.yml up -d
```

- `HFAO_ADMIN_PASSWORD_FILE` is a path on the host, relative to the Compose file.
  Compose mounts it as the secret `hfao_admin_password`.
- The user is created [only while there is none](auth.md#the-first-user-from-the-environment).
  Later starts need neither variable. The container has the file mounted, so delete
  it only after a start without them.
- To be asked for the password instead, run
  `docker compose run --rm cockpit user add admin --role owner` before the first
  start, with the same `-f` options.
- With neither, the container exits and is restarted until a user exists. In the
  DuckDB shape ingest is in it and is down too.

- The overlay needs Docker Compose 2.24.4 or later, for `!override`.
- All ports are published on every interface of the host, and in the overlay so
  are ClickHouse, Postgres and Redis, with the development passwords in the file.
- The user protects the cockpit only. Ingest takes unauthenticated writes until
  the first [API key](mcp.md#issuing-a-key) exists (§16 Q-22).
- `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` and `HF_TOKEN` are passed through, and the
  images contain the SDKs of all three [judges](causal/index.md#judges). With a key
  set, failing traces are sent to the judge, up to `HFAO_AUTO_JUDGE_DAILY_LIMIT`
  requests a day (200).

### Kubernetes / Helm (not run)

`helm/hfao` does not install ClickHouse, Postgres or Redis; you supply their
addresses. What it renders depends on `hot.backend`:

| `hot.backend` | Deployments |
| :-- | :-- |
| `clickhouse` (default) | cockpit (with MCP), ingest, and one worker pod |
| `duckdb` | one cockpit pod that runs everything, on a persistent volume (`persistence.size`, `persistence.storageClass`). SQLite and the bodies are on it too, unless you set `control.dsn` or `bodies.path`. An upgrade stops the old pod before it starts the new one, so senders must retry. |

No images are published: build and push them yourself and set repository and tag
of `image`, `imageIngest` and `imageWorker` (`duckdb` needs `image` only).

The cockpit pod needs a user to start. Put the password in a Secret and name both in
the values:

```bash
kubectl create secret generic hfao-admin --from-literal=admin-password="$(openssl rand -base64 18)"
helm install hfao helm/hfao --set admin.user=admin --set admin.passwordSecretRef=hfao-admin …
```

The key in the Secret must be `admin-password`. Without these values the pod exits
and is restarted until a user exists; the chart's notes then print the `kubectl`
commands that create one.

When you upgrade a release installed with an older chart, use
`--reset-then-reuse-values`, not `--reuse-values`: the old values have no `admin`
section, and the templates are expected to fail on it.

| Value | Maps to |
| :-- | :-- |
| `project`, `environment` | `HFAO_PROJECT`, `HFAO_ENVIRONMENT` |
| `hot.backend`, `hot.clickhouseDsn` | `HFAO_BACKEND`, `HFAO_CLICKHOUSE_DSN` |
| `control.dsn` | `HFAO_CONTROL_PLANE_DSN` |
| `redis.url` | `HFAO_REDIS_URL` |
| `bodies.path` | `HFAO_BODIES_PATH` |
| `hfBucket` | `HFAO_HF_BUCKET` |
| `admin.user`, `admin.passwordSecretRef` | `HFAO_ADMIN_USER`, `HFAO_ADMIN_PASSWORD_FILE` (cockpit only) |
| `judge.provider`, `judge.model`, `judge.autoDailyLimit` | `HFAO_JUDGE_PROVIDER`, `HFAO_JUDGE_MODEL`, `HFAO_AUTO_JUDGE_DAILY_LIMIT` |
| `apiKeysSecretRef` | `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `HF_TOKEN` |
| `oidc.issuerUrl`, `oidc.clientId`, `oidc.clientSecretRef` | `HFAO_OIDC_*` |
| `mcp.readOnly` | `HFAO_MCP_READ_ONLY` |
| `cockpit.*`, `ingest.*`, `worker.*`, `ingress.*` | replica counts, Service ports, resources, scheduling, ingress hosts |

Set other variables, such as `HFAO_REDACTION_PROFILE`, with `extraEnv`. A price
file also needs `extraVolumes` and `extraVolumeMounts`; `values.yaml` has an example.

On ClickHouse the chart mounts no volume for offloaded bodies. Each ingest pod
then writes them to its own disk: they are lost with the pod, the cockpit, the MCP
tools and attribution cannot read them, and the worker cannot delete old ones. Add
a volume shared by all of them with `extraVolumes` and `extraVolumeMounts`, and set
`bodies.path`.
