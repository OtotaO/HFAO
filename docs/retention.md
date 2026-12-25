# Retention & warm tier

## Retention policies

A retention policy is a per-project row in the control plane (SPEC §6.4):

| Field | Default | Meaning |
| :-- | :-- | :-- |
| `hot_days` | 30 | Delete hot-tier rows whose time is older than this many days. `0` disables. |
| `bodies_days` | 90 | Delete offloaded body files older than this many days. `0` disables. |
| `warm_days` | 365 | Stored and displayed; **not enforced** in v1 (see [Warm tier](#warm-tier)). |
| `enabled` | true | A disabled policy is skipped. |

A project with no stored policy is skipped entirely — nothing is deleted until
you create one.

### What a pass does

`hfao.compute.retention.run_once(backend, control, bodies_root=...)`:

1. For every enabled policy with `hot_days > 0`, calls
   `backend.purge_old(project_id, before=now - hot_days)`, which deletes from
   `events`, `scores` and `causal_edges` and returns a count per table. The
   daily [cost totals](cost.md#the-daily-rollup) of those events are kept. On
   ClickHouse this first runs an `ALTER TABLE … UPDATE` on `events` and waits for
   it, which can take long on a very large table.
2. If `bodies_root` is given, walks `{bodies_root}/{project_id}/` and unlinks
   files whose modification time is older than `bodies_days`, then removes
   empty directories.
3. Returns a `RetentionResult` with per-project counts, the number of body
   files pruned and any per-project errors. One project failing does not stop
   the others.

Deletion is permanent. There is no dry-run mode.

### CLI

```console
$ hfao retention set demo --hot-days 30 --bodies-days 90
$ hfao retention show
$ hfao retention run
```

All three were run against a DuckDB file holding fresh data; `run` reported
zero rows pruned, as expected for rows younger than the cutoff. Full option
listings are in the [CLI reference](reference/cli.md#hfao-retention).

`hfao retention run` opens the hot tier selected by `HFAO_BACKEND`. With
`--project X` it applies only project X's stored policy, and exits 1 with
"no stored retention policy for project 'X'; nothing was purged" when X has
none; without `--project` every enabled policy is processed.

### Scheduling

The [background workers](storage.md#background-workers) run a pass when they
start and then every 24 hours, for all projects with an enabled policy. That is
safe to repeat: a pass only deletes what is already past its period.
`hfao retention run` does one pass now. With DuckDB, stop `hfao up` first.

On ClickHouse the worker prunes offloaded bodies only if it sees the directory
ingest writes to. The Compose overlay shares a volume for that; the Helm chart
does not ([Storage](storage.md#kubernetes-helm-not-run)).

## Warm tier

SPEC §6.3 describes an hourly worker that copies closed hour partitions to
Parquet on HF Buckets and registers them in a DuckLake catalog. That worker is
deferred to v1.1 by SPEC §16 Q-13: `storage/parquet_sync.py` and
`storage/ducklake_warm.py` are empty files, and nothing prunes warm shards.

The v1 warm-tier path is a manual export:

```console
$ hfao parquet export ./warm --from 2026-12-09 --to 2026-12-10
```

This wrote one shard per hour that contains data, using the Hive layout from
SPEC §4.4:

```text
warm/project_id=demo/year=2026/month=12/day=09/hour=23/part-0.parquet
```

The project id is percent-encoded in the path, as Hive and DuckDB do: `org/app`
is written to `project_id=org%2Fapp/`. `read_parquet` with
`hive_partitioning = true` decodes it back to `org/app`. Older versions wrote
`project_id=org/app/`. Before you export again into a directory that holds such
shards, delete the old `project_id=org/` tree, or a `**/*.parquet` glob reads
the rows twice.

The shard was read back with DuckDB's `read_parquet` and held the three
observations that had been ingested. Shards contain the current version of
each observation (`events_current`), not superseded versions. Exporting does
not delete anything from the hot tier.

`--hf-bucket <repo>` additionally uploads each shard with
`huggingface_hub.HfApi.upload_file(repo_type="dataset")`. That option was not
run (no Hugging Face access from the environment these docs were built in).

`hfao parquet export` reads DuckDB only. `HFAO_HF_BUCKET` is parsed into the
configuration but nothing reads it; pass `--hf-bucket` explicitly.
