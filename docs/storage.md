# Storage & deployment shapes

HFAO keeps data in three places (SPEC §6):

| Tier | Holds | Implementations in the tree |
| :-- | :-- | :-- |
| **Hot tier** | observations, scores, causal edges, the daily cost rollup | `DuckDBBackend`, `ClickHouseBackend` |
| **Control plane** | workspaces, projects, API keys, prompts, datasets, monitors, experiments, insights, subscriptions, retention policies, audit log | `ControlPlane` — **SQLite only** |
| **Body store** | `input` / `output` bodies over the offload threshold | `LocalBodyStore` — local filesystem only |

!!! note "What was run"
    Everything on this page that concerns DuckDB, SQLite and the local body
    store was exercised. The ClickHouse backend, the Compose stacks and the Helm
    chart were **not** run: no ClickHouse server, Docker daemon or `helm` binary
    was available. `docker compose config` was used to check that both Compose
    files parse.

## The backend boundary

`hfao.storage.StorageBackend` is a `typing.Protocol`. The ingest server, the
MCP tools, the eval engine, the causal pipeline and the cockpit take a
`StorageBackend` and never issue SQL themselves.

| Method | Purpose |
| :-- | :-- |
| `init_schema()` | Create tables and views if missing. Idempotent. |
| `write_events(events)` / `write_scores(scores)` / `write_causal_edges(edges)` | Append rows; return the count written. |
| `get_trace(project_id, trace_id)` | Current version of every observation in a trace. |
| `list_traces(project_id, *, where_sql, limit, offset)` | One summary row per trace. |
| `search_traces_text(project_id, query, *, limit)` | Substring search over names and bodies; one `list_traces`-shaped row per matching trace. |
| `get_scores(project_id, trace_id)` / `get_causal_edges(project_id, trace_id)` | Rows attached to a trace. |
| `refresh_cost_rollup()` / `cost_rollup(project_id, *, date_from, date_to, group_by)` | See [Cost](cost.md). |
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

DuckDB allows one writing process per file. The ingest app holds its
connection for as long as it runs, and the cockpit and CLI open the file per
call, so with one shared path the cockpit fails to take the lock while ingest
is up; on a single machine run them one at a time. When `HFAO_DUCKDB_PATH` is
left at its default `/data/hfao.duckdb` the cockpit swaps it for
`./hfao.duckdb` and ingest does not, so the two read different files. That is
what happens in the base Compose file: ingest writes the volume's
`/data/hfao.duckdb` and the cockpit reads `/app/hfao.duckdb` in its own
container (see [Known limitations](known-limitations.md); SPEC §16 Q-25,
pending).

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

## Control plane

`ControlPlane(dsn)` accepts `sqlite:///…` DSNs. Any other scheme raises
`NotImplementedError` — including the `postgresql://` DSN that
`docker-compose.clickhouse.yml` and the Helm values suggest. See
[Known limitations](known-limitations.md#control-plane-is-sqlite-only).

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

`LocalBodyStore.get(uri)` reads a body back. Only local paths are implemented:
passing `s3://hfao-bodies` creates a local directory literally named `s3:`.
There is no S3, MinIO or HF Bucket body store, and no per-project encryption
of offloaded bodies (SPEC §13.5).

## Deployment shapes

### Single process (verified)

DuckDB + SQLite + local bodies on one machine. This is the shape
[Getting started](getting-started.md) walks through and the only one that was
run end to end.

### Docker Compose (not run)

Two files in the repository root:

| File | Services |
| :-- | :-- |
| `docker-compose.yml` | `cockpit` (ports 7860 and 4319), `ingest` (port 4318); one named volume `hfao-data` mounted at `/data` in both; DuckDB + SQLite |
| `docker-compose.clickhouse.yml` (overlay) | adds `clickhouse` (24.8), `postgres` (16) and `redis` (7), and points both HFAO services at them |

```bash
docker compose up -d                                                   # DuckDB shape
docker compose -f docker-compose.yml -f docker-compose.clickhouse.yml up -d
```

Both commands are quoted from the Compose files' own headers. They were not
executed. From reading the images' entrypoints against checks that *were* run,
expect these problems:

- In the base file, the cockpit does not read the DuckDB file ingest writes:
  it swaps the default `/data/hfao.duckdb` for `/app/hfao.duckdb` in its own
  container and shows an empty store
  ([details](known-limitations.md#the-duckdb-compose-shape-the-cockpit-does-not-see-ingested-traces)).
- Port 4319 is published, but no shipped entrypoint starts the MCP server
  ([details](known-limitations.md#nothing-starts-the-mcp-server)).
- The overlay sets `HFAO_CONTROL_PLANE_DSN=postgresql://…`, which
  `ControlPlane` rejects
  ([details](known-limitations.md#control-plane-is-sqlite-only)).
- The `worker` image's command, `hfao worker`, does not exist
  ([details](known-limitations.md#container-entrypoints)).

### Kubernetes / Helm (not run)

`helm/hfao` (chart version 0.5.0, appVersion 1.0.0) templates a cockpit
Deployment and Service, an ingest Deployment and Service, an optional Ingress
and a ServiceAccount. It does not install ClickHouse, Postgres or Redis; you
supply their addresses.

| Value | Maps to |
| :-- | :-- |
| `project`, `environment` | `HFAO_PROJECT`, `HFAO_ENVIRONMENT` |
| `hot.backend`, `hot.clickhouseDsn` | `HFAO_BACKEND`, `HFAO_CLICKHOUSE_DSN` |
| `control.dsn` | `HFAO_CONTROL_PLANE_DSN` |
| `redis.url` | `HFAO_REDIS_URL` |
| `bodies.path` | `HFAO_BODIES_PATH` |
| `hfBucket` | `HFAO_HF_BUCKET` |
| `judge.provider`, `judge.model` | `HFAO_JUDGE_PROVIDER`, `HFAO_JUDGE_MODEL` |
| `oidc.issuerUrl`, `oidc.clientId`, `oidc.clientSecretRef` | `HFAO_OIDC_*` |
| `mcp.readOnly` | `HFAO_MCP_READ_ONLY` |
| `cockpit.*`, `ingest.*`, `ingress.*` | replica counts, Service ports, resources, scheduling, ingress hosts |

The chart was not rendered or installed. The container caveats listed for
Compose apply to it as well, since it runs the same images, and the example
values for `control.dsn` (Postgres) and `bodies.path` (`s3://`) name backends
that the code does not implement.
