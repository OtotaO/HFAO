"""DuckDB storage backend.

SPEC §4.2 (DDL), §6.1 (storage matrix), §6.2 (protocol), §6.7 (AC).
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Collection, Iterable, Iterator
from contextlib import contextmanager, suppress
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import duckdb
import msgspec

from hfao.schema.causal import CausalEdge, Method
from hfao.schema.events import CostBreakdown, Observation, TokenUsage, ToolCall
from hfao.schema.scores import Score
from hfao.storage import QueryCancelledError, edges_in_scope
from hfao.storage import _sql_guard as guard

log = logging.getLogger(__name__)

# How long close() lets other threads finish, and how long cancelling may take.
_CLOSE_WAIT_S = 1.0
_CANCEL_WAIT_S = 3.0

_DDL_PATH = Path(__file__).parent / "ddl" / "duckdb.sql"

# Rows per column-wise bulk INSERT statement. DuckDB converts the bound lists
# while holding the GIL: a 10,000-row statement stalled every other thread
# (the ingest request handler included) for ~0.5 s. Small chunks bound each
# stall to ~15 ms at the same throughput (§14.3).
_BULK_CHUNK_ROWS = 200

# §6.2 read-only surface. PRAGMA is not offered: it cannot be scoped by the
# CTE rewrite (and never executed successfully behind it).
_ALLOWED_READONLY_PREFIXES = ("select", "with", "show", "describe", "desc")
_FORBIDDEN_READONLY = frozenset(
    {
        "insert", "update", "delete", "drop", "create", "alter", "attach",
        "detach", "copy", "truncate", "pragma", "install", "load", "set",
        "reset", "export", "import", "call", "checkpoint", "vacuum", "use",
    }
)

# Instance hardening (§13.5): user SQL reaches this connection through
# execute_readonly_sql and the list_traces where_sql fragment, so the engine
# must not be able to touch the filesystem or the network, nor fetch
# extensions. TimeZone is pinned so aware datetimes are stored as UTC
# wall-clock in the TIMESTAMP columns regardless of the host zone (§4.2).
_CONNECTION_SETUP = (
    "SET TimeZone='UTC'",
    "SET autoinstall_known_extensions=false",
    "SET autoload_known_extensions=false",
    "SET enable_external_access=false",
)


# The daily costs of stored events, latest version of each. COALESCE folds
# NULL and '' into the single '' group (§4.5 rule 4).
_COST_KEYS = "project_id, date, user_id, agent_id, model, prompt_name"
_HOT_COSTS = """
    SELECT project_id,
           CAST(start_time AS DATE)  AS date,
           COALESCE(user_id, '')     AS user_id,
           COALESCE(agent_id, '')    AS agent_id,
           COALESCE(model, '')       AS model,
           COALESCE(prompt_name, '') AS prompt_name,
           SUM(total_cost_usd)       AS total_cost_usd,
           SUM(total_tokens)         AS total_tokens,
           COUNT(*)                  AS call_count
    FROM events_current
    WHERE {where}
    GROUP BY 1, 2, 3, 4, 5, 6
"""


class DuckDBFileLockedError(duckdb.IOException):
    """Another process holds the DuckDB file's write lock (§6.1).

    Embedded DuckDB admits one read-write process per file. Subclasses
    ``duckdb.IOException`` so existing handlers keep working.
    """


class DuckDBBackend:
    def __init__(self, path: str | Path = ":memory:") -> None:
        self._path = str(path)
        self._lock = threading.RLock()
        self._cancelled = 0  # calls of cancel_queries
        self._running: int | None = None  # its value when the running query came
        self._pk_cache: dict[str, list[int]] = {}
        self._type_cache: dict[str, list[str]] = {}
        try:
            self._con = duckdb.connect(self._path)
        except duckdb.IOException as e:
            if "lock" not in str(e).lower():
                raise
            raise DuckDBFileLockedError(
                f"DuckDB file {self._path!r} is locked by another process. "
                "In the single-binary shape only one HFAO process may open "
                "it (e.g. stop `hfao up` / the ingest server before running "
                f"this command). DuckDB said: {e}"
            ) from e
        for stmt in _CONNECTION_SETUP:
            self._con.execute(stmt)

    def close(self) -> None:
        """Close the file, cancelling what still runs after a moment."""
        if not self._lock.acquire(timeout=_CLOSE_WAIT_S):
            self._cancelled += 1
            deadline = time.monotonic() + _CANCEL_WAIT_S
            while not self._lock.acquire(timeout=0.02):
                if time.monotonic() > deadline:
                    log.error("the DuckDB file is busy; leaving it open")
                    return
                self._con.interrupt()
        try:
            self._con.close()
        finally:
            self._lock.release()

    def cancel_queries(self) -> None:
        """Fail every query now running or waiting for its turn.

        They raise :class:`~hfao.storage.QueryCancelledError`.

        For a stopping process, whose last writes would wait behind them.
        Writes of rows are left alone; rollups and purges are atomic, and are
        repeated by the next process.
        """
        self._cancelled += 1
        deadline = time.monotonic() + _CANCEL_WAIT_S
        # Repeated, because an interrupt just before a statement starts is lost.
        while (
            self._running is not None
            and self._running < self._cancelled
            and time.monotonic() < deadline
        ):
            self._con.interrupt()
            time.sleep(0.01)

    @contextmanager
    def _query(self) -> Iterator[None]:
        """The lock, for work that :meth:`cancel_queries` may cancel."""
        cancelled = self._cancelled
        with self._lock:
            if cancelled != self._cancelled:
                raise QueryCancelledError("cancelled: HFAO is stopping")
            outer, self._running = self._running, cancelled
            try:
                yield
            except duckdb.Error as e:
                if cancelled == self._cancelled:
                    raise
                raise QueryCancelledError("cancelled: HFAO is stopping") from e
            finally:
                self._running = outer

    def init_schema(self) -> None:
        with self._lock, self._transaction():
            upgrade = {"cost_daily"} == self._catalog_relation_names() & {
                "cost_daily", "cost_daily_purged",
            }
            self._con.execute(_DDL_PATH.read_text())
            if upgrade:
                self._derive_purged_costs()

    def _derive_purged_costs(self) -> None:
        """Fill ``cost_daily_purged`` in a file from before it existed.

        Such a file has only the totals of a purged date, in ``cost_daily``.
        What they hold beyond the events still stored was purged.
        """
        self._con.execute(
            f"""
            INSERT INTO cost_daily_purged
            WITH hot AS ({_HOT_COSTS.format(where="true")}),
            dates AS (
                SELECT project_id, date FROM (
                    SELECT project_id, date, call_count AS n FROM cost_daily
                    UNION ALL SELECT project_id, date, -call_count FROM hot
                )
                GROUP BY project_id, date HAVING sum(n) > 0
            )
            SELECT {_COST_KEYS},
                   coalesce(k.total_cost_usd, 0) - coalesce(hot.total_cost_usd, 0),
                   coalesce(k.total_tokens, 0) - coalesce(hot.total_tokens, 0),
                   k.call_count - coalesce(hot.call_count, 0)
            FROM cost_daily AS k SEMI JOIN dates USING (project_id, date)
            LEFT JOIN hot USING ({_COST_KEYS})
            WHERE k.call_count > coalesce(hot.call_count, 0)
            """
        )

    def write_events(self, events: Iterable[Observation]) -> int:
        return self._upsert("events", [_event_row(e) for e in events])

    def write_scores(self, scores: Iterable[Score]) -> int:
        return self._upsert("scores", [_score_row(s) for s in scores])

    def write_causal_edges(self, edges: Iterable[CausalEdge]) -> int:
        return self._upsert("causal_edges", [_edge_row(e) for e in edges])

    def replace_causal_edges(
        self,
        project_id: str,
        trace_id: str,
        edges: Iterable[CausalEdge],
        methods: Collection[Method],
    ) -> int:
        rows = [_edge_row(e) for e in edges_in_scope(project_id, trace_id, edges, methods)]
        with self._lock, self._transaction():
            self._con.execute(
                "DELETE FROM causal_edges WHERE project_id = ? AND trace_id = ? "
                "AND list_contains(?, method)",
                [project_id, trace_id, list(methods)],
            )
            self._upsert_rows("causal_edges", rows)
        return len(rows)

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        """All-or-nothing block (caller holds the lock)."""
        self._con.execute("BEGIN TRANSACTION")
        try:
            yield
            self._con.execute("COMMIT")
        except BaseException:
            # The first error is the one to report. After some of them (a full
            # disk) DuckDB has ended the transaction, and ROLLBACK fails too.
            with suppress(duckdb.Error):
                self._con.execute("ROLLBACK")
            raise

    def _upsert(self, table: str, rows: list[tuple[Any, ...]]) -> int:
        """Bulk ``INSERT OR REPLACE`` (last row per primary key wins).

        ``executemany`` issues one statement per row (~100 rows/s), far below
        the §14.3 ingest budget. Rows are de-duplicated on the table's
        primary key first (DuckDB refuses to touch one key twice in a single
        statement), then staged in column-wise chunks and upserted once, all
        in one transaction.
        """
        if not rows:
            return 0
        with self._lock, self._transaction():
            self._upsert_rows(table, rows)
        return len(rows)

    def _upsert_rows(self, table: str, rows: list[tuple[Any, ...]]) -> None:
        """:meth:`_upsert` inside the caller's transaction."""
        if not rows:
            return
        key_idx = self._pk_indices(table)
        latest: dict[tuple[Any, ...], tuple[Any, ...]] = {}
        for r in rows:
            latest[tuple(r[i] for i in key_idx)] = r
        unique = list(latest.values())
        per_chunk = _BULK_CHUNK_ROWS
        stage = f"_hfao_stage_{table}"
        # Stage into a constraint-free temp table, then upsert once:
        # per-statement primary-key maintenance dominates otherwise.
        self._con.execute(
            f"CREATE OR REPLACE TEMP TABLE {stage} AS SELECT * FROM {table} LIMIT 0"
        )
        # Column-wise binding: one LIST parameter per column, expanded
        # with unnest, then cast to the staged column types.
        types = self._column_types(table)
        cols_sql = ", ".join(f"unnest(CAST(? AS {t}[]))" for t in types)
        for start in range(0, len(unique), per_chunk):
            chunk = unique[start : start + per_chunk]
            params: list[list[Any]] = []
            for i, t in enumerate(types):
                col = [r[i] for r in chunk]
                if t.startswith("MAP("):
                    # Explicit key/value form: DuckDB mis-infers a
                    # list mixing empty and non-empty dicts.
                    col = [_as_duck_map(v) for v in col]
                params.append(col)
            self._con.execute(f"INSERT INTO {stage} SELECT {cols_sql}", params)
        self._con.execute(f"INSERT OR REPLACE INTO {table} SELECT * FROM {stage}")
        self._con.execute(f"DROP TABLE {stage}")

    def _column_types(self, table: str) -> list[str]:
        cached = self._type_cache.get(table)
        if cached is None:
            cached = [
                str(r[0])
                for r in self._con.execute(
                    "SELECT data_type FROM duckdb_columns() "
                    "WHERE table_name = ? AND schema_name = 'main' ORDER BY column_index",
                    [table],
                ).fetchall()
            ]
            self._type_cache[table] = cached
        return cached

    def _pk_indices(self, table: str) -> list[int]:
        cached = self._pk_cache.get(table)
        if cached is not None:
            return cached
        cols = [
            str(r[0])
            for r in self._con.execute(
                "SELECT column_name FROM duckdb_columns() "
                "WHERE table_name = ? AND schema_name = 'main' ORDER BY column_index",
                [table],
            ).fetchall()
        ]
        pk_row = self._con.execute(
            "SELECT constraint_column_names FROM duckdb_constraints() "
            "WHERE table_name = ? AND schema_name = 'main' "
            "AND constraint_type = 'PRIMARY KEY'",
            [table],
        ).fetchone()
        pk = [str(c) for c in pk_row[0]] if pk_row is not None else cols
        idx = [cols.index(c) for c in pk]
        self._pk_cache[table] = idx
        return idx

    def unattributed_failures(
        self,
        project_id: str,
        *,
        since: datetime,
        quiet_since: datetime,
        stalled_since: datetime,
        limit: int,
    ) -> dict[str, int]:
        sql = """
        SELECT trace_id, count(DISTINCT observation_id)
        FROM events
        WHERE project_id = $p AND start_time >= $since AND trace_id IN (
            SELECT trace_id FROM events
            WHERE project_id = $p AND status = 'error' AND start_time >= $since
            UNION
            SELECT trace_id FROM scores
            WHERE project_id = $p AND name = 'success' AND value < 0.5
              AND timestamp >= $since
            EXCEPT
            SELECT trace_id FROM causal_edges WHERE project_id = $p
        )
        GROUP BY trace_id
        HAVING max(ingested_at) <= $quiet AND (
            max(ingested_at) <= $stalled
            OR list_has_all(
                list(observation_id),
                coalesce(
                    list(DISTINCT parent_observation_id)
                        FILTER (WHERE parent_observation_id <> ''),
                    []
                )
            )
        )
        ORDER BY max(start_time) DESC, trace_id
        LIMIT $n
        """
        params = {
            "p": project_id,
            "since": since,
            "quiet": quiet_since,
            "stalled": stalled_since,
            "n": limit,
        }
        with self._query():
            return {str(r[0]): int(r[1]) for r in self._con.execute(sql, params).fetchall()}

    def get_trace(self, project_id: str, trace_id: str) -> list[Observation]:
        with self._query():
            cur = self._con.execute(
                "SELECT * FROM events_current "
                "WHERE project_id = ? AND trace_id = ? "
                "ORDER BY start_time, observation_id",
                [project_id, trace_id],
            )
            cols = [d[0] for d in cur.description]
            rows = cur.fetchall()
        return [_row_to_observation(dict(zip(cols, r, strict=True))) for r in rows]

    def get_observations(
        self,
        keys: Collection[tuple[str, str, str]],
        *,
        started: Collection[datetime] | None = None,
    ) -> list[Observation]:
        if not keys:
            return []
        # ``started`` is of no use here: the key does not contain it, and a
        # copy of a span replaces the stored one whatever its start time.
        projects, traces, ids = zip(*keys, strict=True)
        params: list[Any] = [list(projects), list(traces), list(ids)]
        # Two steps, so that the wide columns are read for the found rows only.
        with self._query():
            found = self._con.execute(
                "WITH k AS (SELECT DISTINCT unnest(CAST(? AS VARCHAR[])) AS p, "
                "unnest(CAST(? AS VARCHAR[])) AS t, unnest(CAST(? AS VARCHAR[])) AS o) "
                "SELECT arg_max(e.rowid, e.event_version) FROM events e JOIN k "
                "ON e.project_id = k.p AND e.trace_id = k.t AND e.observation_id = k.o "
                "GROUP BY k.p, k.t, k.o",
                params,
            ).fetchall()
            if not found:
                return []
            cur = self._con.execute(
                "SELECT * FROM events WHERE rowid IN "
                "(SELECT unnest(CAST(? AS BIGINT[])))",
                [[r[0] for r in found]],
            )
            cols = [d[0] for d in cur.description]
            rows = cur.fetchall()
        return [_row_to_observation(dict(zip(cols, r, strict=True))) for r in rows]

    def list_traces(
        self,
        project_id: str,
        *,
        where_sql: str = "1=1",
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        self._assert_where_fragment(where_sql)
        # The project filter lives in a derived table so the fragment can only
        # narrow the already-scoped rows, never be OR-ed against the scope.
        # It marks spans rather than dropping them: it selects traces, and
        # the summary covers every span of those (Q-41).
        sql = f"""
        SELECT trace_id,
               min(start_time) AS first_start,
               max(coalesce(end_time, start_time)) AS last_end,
               count() AS span_count,
               sum(total_tokens) AS total_tokens,
               sum(total_cost_usd) AS total_cost_usd,
               bool_or(status = 'error') AS has_error,
               any_value(session_id) AS session_id,
               any_value(user_id) AS user_id
        FROM (
            SELECT *, CAST(({where_sql}) AS BOOLEAN) AS is_hit
            FROM (SELECT * FROM events_current WHERE project_id = ?) AS events_current
        )
        GROUP BY trace_id
        HAVING bool_or(is_hit)
        ORDER BY first_start DESC, trace_id
        LIMIT ? OFFSET ?
        """
        with self._query():
            cur = self._con.execute(sql, [project_id, limit, offset])
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]

    def search_traces_text(
        self, project_id: str, query: str, limit: int = 50
    ) -> list[dict[str, Any]]:
        """Traces with a matching span, most recent match first (§9.2).

        One row per trace, with the same columns as :meth:`list_traces`
        computed over the whole trace.
        """
        # Keyword match on the literal query: escape the escape char first,
        # then LIKE wildcards, so '%' / '_' match themselves (§9.2).
        escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        like = f"%{escaped}%"
        sql = """
        SELECT trace_id,
               min(start_time) AS first_start,
               max(coalesce(end_time, start_time)) AS last_end,
               count() AS span_count,
               sum(total_tokens) AS total_tokens,
               sum(total_cost_usd) AS total_cost_usd,
               bool_or(status = 'error') AS has_error,
               any_value(session_id) AS session_id,
               any_value(user_id) AS user_id
        FROM (
            SELECT *, coalesce(input ILIKE ? ESCAPE '\\', false)
                      OR coalesce(output ILIKE ? ESCAPE '\\', false)
                      OR name ILIKE ? ESCAPE '\\' AS is_hit
            FROM events_current
            WHERE project_id = ?
        )
        GROUP BY trace_id
        HAVING bool_or(is_hit)
        ORDER BY max(start_time) FILTER (WHERE is_hit) DESC, trace_id
        LIMIT ?
        """
        with self._query():
            cur = self._con.execute(sql, [like, like, like, project_id, limit])
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]

    def get_causal_edges(self, project_id: str, trace_id: str) -> list[CausalEdge]:
        with self._query():
            cur = self._con.execute(
                "SELECT * FROM causal_edges WHERE project_id = ? AND trace_id = ?",
                [project_id, trace_id],
            )
            cols = [d[0] for d in cur.description]
            rows = cur.fetchall()
        return [
            CausalEdge(
                project_id=r["project_id"],
                trace_id=r["trace_id"],
                source_observation_id=r["source_observation_id"],
                target_observation_id=r["target_observation_id"],
                edge_type=r["edge_type"],
                confidence=r["confidence"],
                method=r["method"],
                evidence=r["evidence"] or "",
                replay_supported=bool(r["replay_supported"]),
                judge_model=r["judge_model"],
                computed_at=r["computed_at"],
            )
            for r in (dict(zip(cols, row, strict=True)) for row in rows)
        ]

    def get_scores(self, project_id: str, trace_id: str) -> list[Score]:
        with self._query():
            cur = self._con.execute(
                "SELECT * FROM scores WHERE project_id = ? AND trace_id = ?",
                [project_id, trace_id],
            )
            cols = [d[0] for d in cur.description]
            rows = cur.fetchall()
        out: list[Score] = []
        for row in rows:
            r = dict(zip(cols, row, strict=True))
            out.append(
                Score(
                    project_id=r["project_id"],
                    trace_id=r["trace_id"],
                    observation_id=r["observation_id"] or None,
                    name=r["name"],
                    value=r["value"],
                    string_value=r["string_value"],
                    source=r["source"],
                    comment=r["comment"],
                    judge_model=r["judge_model"],
                    calibration_bias=r["calibration_bias"] or 0.0,
                    timestamp=r["timestamp"],
                    annotator_id=r["annotator_id"],
                    eval_run_id=r["eval_run_id"],
                )
            )
        return out

    def export_events_to_parquet(
        self,
        project_id: str,
        *,
        start: datetime,
        end: datetime,
        out_path: str,
    ) -> int:
        """Materialise events in ``[start, end)`` for ``project_id`` as Parquet.

        Returns the row count written. Used by ``hfao parquet export`` per
        §16 Q-13. Keeps the COPY ... TO 'foo.parquet' inside the storage
        boundary (Appendix C rule 4).

        The shard carries exactly the §4.2 ``events`` columns (the view's
        ``rn`` helper is excluded). The main connection has external access
        disabled, so rows are read there and written to Parquet from a
        short-lived private in-memory connection built from the same DDL.
        Rows cross between the two connections as an Arrow C stream (the
        PyCapsule protocol, so no pyarrow and no per-row Python objects) and
        are cast to the DDL column types on the way out, so the shard schema
        is exactly §4.2.
        """
        select = (
            "SELECT * EXCLUDE (rn) FROM events_current "
            "WHERE project_id = ? AND start_time >= ? AND start_time < ?"
        )
        params: list[object] = [project_id, start, end]
        safe_path = out_path.replace("'", "''")
        with self._query():
            row = self._con.execute(
                f"SELECT count(*) FROM ({select})", params
            ).fetchone()
            if row is None or int(row[0]) == 0:
                return 0
            writer = duckdb.connect(":memory:")
            try:
                writer.execute("SET TimeZone='UTC'")
                writer.execute(_DDL_PATH.read_text())
                cols = writer.execute(
                    "SELECT column_name, data_type FROM information_schema.columns "
                    "WHERE table_name = 'events' ORDER BY ordinal_position"
                ).fetchall()
                casts = ", ".join(
                    f'CAST("{name}" AS {dtype}) AS "{name}"' for name, dtype in cols
                )
                writer.register(
                    "_hfao_export_src",
                    _ArrowStream(self._con.sql(select, params=params)),
                )
                res = writer.execute(
                    f"COPY (SELECT {casts} FROM _hfao_export_src) "
                    f"TO '{safe_path}' (FORMAT PARQUET)"
                ).fetchone()
            finally:
                writer.close()
        return int(res[0]) if res is not None else 0

    def project_ids(self) -> set[str]:
        """Every project with stored events (retention's directory check, §6.4)."""
        with self._query():
            rows = self._con.execute("SELECT DISTINCT project_id FROM events").fetchall()
        return {str(r[0]) for r in rows}

    def purge_old(
        self, project_id: str, *, before: datetime
    ) -> dict[str, int]:
        """DELETE rows older than ``before`` (§6.4). Returns counts per table.

        The costs of the deleted events move to ``cost_daily_purged`` in the
        same transaction, so each is counted in exactly one place (Q-53).
        An event goes with all its versions if the latest is that old:
        otherwise a superseded one would take its place.
        """
        purge_specs = (
            ("events", "start_time"),
            ("scores", "timestamp"),
            ("causal_edges", "computed_at"),
        )
        counts: dict[str, int] = {}
        with self._query(), self._transaction():
            old = "project_id = ? AND start_time < ?"
            self._con.execute(
                f"INSERT INTO cost_daily_purged {_HOT_COSTS.format(where=old)}",
                [project_id, before],
            )
            self._con.execute(
                "DELETE FROM events WHERE project_id = ? AND start_time >= ? "
                "AND (trace_id, observation_id) IN "
                f"(SELECT (trace_id, observation_id) FROM events_current WHERE {old})",
                [project_id, before, project_id, before],
            )
            for table, column in purge_specs:
                where = f"project_id = ? AND {column} < ?"
                pre = self._con.execute(
                    f"SELECT count() FROM {table} WHERE {where}", [project_id, before]
                ).fetchone()
                self._con.execute(
                    f"DELETE FROM {table} WHERE {where}", [project_id, before]
                )
                counts[table] = int(pre[0]) if pre else 0
            self._rebuild_cost_daily(project_id)
        return counts

    def refresh_cost_rollup(self) -> int:
        """Rebuild cost_daily: stored events plus purged ones (§8.3, Q-27, Q-53).

        Aggregates by (project_id, date, user_id, agent_id, model, prompt_name)
        using empty-string sentinels for NULL group keys (§4.5 rule 4).
        Idempotent and atomic; safe to call from a periodic worker (60s
        cadence per §8.3).
        """
        with self._query():
            with self._transaction():
                self._rebuild_cost_daily()
            row = self._con.execute("SELECT count() FROM cost_daily").fetchone()
        return int(row[0]) if row else 0

    def _rebuild_cost_daily(self, project_id: str | None = None) -> None:
        """Replace the rollup rows (caller holds a transaction)."""
        where = "true" if project_id is None else "project_id = ?"
        params = [] if project_id is None else [project_id]
        self._con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _hfao_stage_cost_daily AS
            SELECT {_COST_KEYS}, SUM(total_cost_usd), SUM(total_tokens), SUM(call_count)
            FROM (
                {_HOT_COSTS.format(where=where)}
                UNION ALL
                SELECT * FROM cost_daily_purged WHERE {where}
            )
            GROUP BY {_COST_KEYS}
            """,
            [*params, *params],
        )
        self._con.execute(f"DELETE FROM cost_daily WHERE {where}", params)
        self._con.execute("INSERT INTO cost_daily SELECT * FROM _hfao_stage_cost_daily")
        self._con.execute("DROP TABLE _hfao_stage_cost_daily")

    def cost_rollup(
        self,
        project_id: str,
        *,
        date_from: datetime,
        date_to: datetime,
        group_by: list[str],
    ) -> list[dict[str, Any]]:
        allowed = {"user_id", "agent_id", "model", "prompt_name", "date"}
        bad = set(group_by) - allowed
        if bad:
            raise ValueError(f"Invalid group_by columns: {sorted(bad)}")
        select_cols = ", ".join(group_by) if group_by else "date"
        group_clause = select_cols
        sql = f"""
        SELECT {select_cols},
               sum(total_cost_usd) AS total_cost_usd,
               sum(total_tokens)   AS total_tokens,
               sum(call_count)     AS call_count
        FROM cost_daily
        WHERE project_id = ? AND date >= ? AND date <= ?
        GROUP BY {group_clause}
        ORDER BY 1
        """
        with self._query():
            cur = self._con.execute(sql, [project_id, date_from.date(), date_to.date()])
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]

    def unpriced_calls(
        self, project_id: str, *, date_from: datetime, date_to: datetime
    ) -> int:
        sql = """
        SELECT count(*)
        FROM events_current
        WHERE project_id = ?
          AND CAST(start_time AS DATE) BETWEEN ? AND ?
          AND type IN ('GENERATION', 'EMBEDDING')
          AND total_tokens > 0
          AND total_cost_usd = 0
        """
        with self._query():
            row = self._con.execute(
                sql, [project_id, date_from.date(), date_to.date()]
            ).fetchone()
        return int(row[0]) if row else 0

    def execute_readonly_sql(self, project_id: str, sql: str) -> list[dict[str, Any]]:
        """Run one read-only query scoped to ``project_id`` (§6.2, §13.5).

        Scoping is the CTE rewrite §6.2 mandates. It is only sound because
        the parsed statement is first checked to reference nothing but the
        bare scoped table names (or the query's own CTEs): no schema- or
        catalog-qualified names, no table functions, no file scans.
        """
        tokens = _assert_read_only(sql)
        if guard.metadata_statement(tokens, _SCOPED_TABLES):
            scoped = sql
        else:
            with self._query():
                self._assert_scoped_refs(sql)
            scoped = _scope_project(sql, tokens, project_id)
        with self._query():
            cur = self._con.execute(scoped)
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]

    def _assert_where_fragment(self, where_sql: str) -> None:
        guard.assert_where_fragment(where_sql, dialect="duckdb")
        self._assert_where_tree(where_sql)

    def _assert_where_tree(self, where_sql: str) -> None:
        """Parse-tree check of a ``where_sql`` fragment, independent of the
        lexical guard (§13.5 defence in depth).

        The fragment, placed in a fixed probe query, must leave every clause
        but WHERE identical to the probe with a trivial predicate, and its
        WHERE subtree may contain neither a sub-query nor any table
        reference. A future lexer gap therefore cannot reach other tables
        or reshape the surrounding statement.
        """
        with self._query():
            probe = self._parse_one(
                f"SELECT 1 FROM events_current WHERE ({where_sql})"
            )
            baseline = self._parse_one("SELECT 1 FROM events_current WHERE (1=1)")
        node = probe.get("node")
        base = baseline.get("node")
        if not isinstance(node, dict) or not isinstance(base, dict):
            raise PermissionError("where_sql could not be validated")
        node_d = cast("dict[str, object]", node)
        base_d = cast("dict[str, object]", base)
        if node_d.get("type") != "SELECT_NODE" or _strip_locations(
            {k: v for k, v in node_d.items() if k != "where_clause"}
        ) != _strip_locations(
            {k: v for k, v in base_d.items() if k != "where_clause"}
        ):
            raise PermissionError("where_sql must be a single boolean predicate")
        where = node_d.get("where_clause")
        if _has_subquery(where):
            raise PermissionError("Sub-queries are not allowed in where_sql")
        _walk_refs(where, set())

    def _parse_one(self, sql: str) -> dict[str, object]:
        """``json_serialize_sql`` of exactly one statement (caller holds lock)."""
        doc = self._parse_doc(sql)
        statements = cast("list[object]", doc["statements"])
        stmt = statements[0]
        if not isinstance(stmt, dict):
            raise PermissionError("Query could not be validated")
        return cast("dict[str, object]", stmt)

    def _parse_doc(self, sql: str) -> dict[str, object]:
        row = self._con.execute("SELECT json_serialize_sql(?)", [sql]).fetchone()
        if row is None:
            raise PermissionError("Query could not be validated")
        tree: object = json.loads(str(row[0]))
        if not isinstance(tree, dict):
            raise PermissionError("Query could not be validated")
        doc = cast("dict[str, object]", tree)
        if doc.get("error"):
            raise PermissionError(
                f"Query could not be validated: {doc.get('error_message', '')}"
            )
        statements = doc.get("statements")
        if not isinstance(statements, list) or len(cast("list[object]", statements)) != 1:
            raise PermissionError("Exactly one SELECT statement is allowed")
        return doc

    def _assert_scoped_refs(self, sql: str) -> None:
        """Parse ``sql`` with DuckDB and allow-list every table reference."""
        doc = self._parse_doc(sql)
        user_ctes = _collect_cte_names(doc)
        if user_ctes & set(_SCOPED_TABLES):
            raise PermissionError("CTE names may not reuse the scoped table names")
        clash = user_ctes & self._catalog_relation_names()
        if clash:
            raise PermissionError(
                f"CTE names may not shadow existing relations: {sorted(clash)}"
            )
        _walk_refs(doc, set(_SCOPED_TABLES) | user_ctes)

    def _catalog_relation_names(self) -> set[str]:
        cur = self._con.execute(
            "SELECT lower(table_name) FROM duckdb_tables() "
            "UNION SELECT lower(view_name) FROM duckdb_views()"
        )
        return {str(r[0]) for r in cur.fetchall()}


def _as_duck_map(v: Any) -> Any:
    if not isinstance(v, dict):
        return v
    d = cast("dict[Any, Any]", v)
    return {"key": list(d.keys()), "value": list(d.values())}


def _children(node: object) -> list[object]:
    if isinstance(node, dict):
        return list(cast("dict[str, object]", node).values())
    if isinstance(node, list):
        return list(cast("list[object]", node))
    return []


class _ArrowStream:
    """Expose a DuckDB relation through the Arrow PyCapsule stream protocol
    so another connection can scan it (the relation object itself is bound
    to its own connection). Needs no pyarrow."""

    def __init__(self, rel: duckdb.DuckDBPyRelation) -> None:
        self._rel = rel

    def __arrow_c_stream__(self, requested_schema: object | None = None) -> object:
        return self._rel.__arrow_c_stream__(requested_schema)


def _collect_cte_names(node: object) -> set[str]:
    names: set[str] = set()
    if isinstance(node, dict):
        cte_map = cast("dict[str, object]", node).get("cte_map")
        for entry in _children(
            cast("dict[str, object]", cte_map).get("map")
            if isinstance(cte_map, dict)
            else None
        ):
            if isinstance(entry, dict):
                key = cast("dict[str, object]", entry).get("key")
                if isinstance(key, str):
                    names.add(key.lower())
    for child in _children(cast("object", node)):
        names |= _collect_cte_names(child)
    return names


def _strip_locations(node: object) -> object:
    """Copy of a parse tree without ``query_location`` offsets."""
    if isinstance(node, dict):
        return {
            k: _strip_locations(v)
            for k, v in cast("dict[str, object]", node).items()
            if k != "query_location"
        }
    if isinstance(node, list):
        return [_strip_locations(v) for v in cast("list[object]", node)]
    return node


def _has_subquery(node: object) -> bool:
    if isinstance(node, dict):
        d = cast("dict[str, object]", node)
        if d.get("class") == "SUBQUERY" or "subquery" in d or "node" in d:
            return True
    return any(_has_subquery(c) for c in _children(cast("object", node)))


def _walk_refs(node: object, allowed: set[str]) -> None:
    if isinstance(node, dict):
        d = cast("dict[str, object]", node)
        ref_type = d.get("type")
        if ref_type == "BASE_TABLE":
            if d.get("catalog_name") or d.get("schema_name"):
                raise PermissionError("Qualified table names are not allowed")
            name = d.get("table_name")
            if not isinstance(name, str) or name.lower() not in allowed:
                raise PermissionError(
                    "Only the project-scoped tables "
                    f"({', '.join(_SCOPED_TABLES)}) can be queried"
                )
        elif ref_type == "TABLE_FUNCTION":
            raise PermissionError("Table functions are not allowed")
        elif ref_type == "SHOW_REF":
            raise PermissionError("SHOW/DESCRIBE is only allowed as a whole statement")
        # The parse tree names the function however it was spelled: quoted,
        # schema-qualified or as a method (``col.stats()``).
        function = d.get("function_name")
        if isinstance(function, str) and function.lower() in guard.FORBIDDEN_FUNCTIONS:
            raise PermissionError(f"Function {function.lower()!r} is not allowed")
    for child in _children(cast("object", node)):
        _walk_refs(child, allowed)


def _assert_read_only(sql: str) -> list[guard.Token]:
    """Statement-level checks on the literal/comment-stripped token stream."""
    tokens = guard.assert_single_statement(guard.tokenize(sql, dialect="duckdb"))
    if guard.leading_keyword(tokens) not in _ALLOWED_READONLY_PREFIXES:
        raise PermissionError("Only SELECT/WITH/SHOW/DESCRIBE queries are allowed")
    guard.assert_no_forbidden_words(tokens, _FORBIDDEN_READONLY)
    return tokens


_SCOPED_TABLES = ("events", "events_current", "scores", "causal_edges", "cost_daily")


def _scope_project(sql: str, tokens: list[guard.Token], project_id: str) -> str:
    """Wrap user SQL in CTEs that shadow base tables with project-filtered views.

    In DuckDB, a CTE named `events` hides the base `events` table within the
    query, so arbitrary user SELECTs against the canonical names stay scoped.
    A user ``WITH`` list is merged after the scoped CTEs.
    """
    safe = project_id.replace("'", "''")
    ctes = ",\n".join(
        f"{t} AS (SELECT * FROM main.{t} WHERE project_id = '{safe}')"
        for t in _SCOPED_TABLES
    )
    if guard.leading_keyword(tokens) == "with":
        recursive, offset = guard.with_body_offset(tokens)
        head = "WITH RECURSIVE" if recursive else "WITH"
        return f"{head} {ctes},\n{sql[offset:]}"
    return f"WITH {ctes}\n{sql}"


def _event_row(e: Observation) -> tuple[Any, ...]:
    usage: TokenUsage = e.usage
    cost: CostBreakdown = e.cost
    return (
        e.project_id,
        e.trace_id,
        e.observation_id,
        e.parent_observation_id,
        e.session_id,
        e.user_id,
        e.environment,
        e.release,
        e.name,
        e.type,
        e.level,
        e.start_time,
        e.end_time,
        e.duration_ms,
        e.status,
        e.status_message,
        e.input,
        e.output,
        e.input_ref,
        e.output_ref,
        e.model,
        dict(e.model_parameters),
        usage.prompt_tokens,
        usage.completion_tokens,
        usage.cache_read_tokens,
        usage.cache_creation_tokens,
        usage.total_tokens,
        cost.input_cost_usd,
        cost.output_cost_usd,
        cost.total_cost_usd,
        dict(e.tool_definitions),
        [msgspec.json.encode(tc).decode() for tc in e.tool_calls],
        list(e.tool_call_names),
        e.agent_id,
        e.agent_role,
        e.handoff_target_agent_id,
        e.prompt_name,
        e.prompt_version,
        e.prompt_label,
        dict(e.metadata),
        list(e.tags),
        e.event_version,
        e.ingested_at,
    )


def _score_row(s: Score) -> tuple[Any, ...]:
    return (
        s.project_id,
        s.trace_id,
        s.observation_id or "",
        s.name,
        s.value,
        s.string_value,
        s.source,
        s.comment,
        s.judge_model,
        s.calibration_bias,
        s.timestamp,
        s.annotator_id,
        s.eval_run_id,
    )


def _edge_row(e: CausalEdge) -> tuple[Any, ...]:
    return (
        e.project_id,
        e.trace_id,
        e.source_observation_id,
        e.target_observation_id,
        e.edge_type,
        e.confidence,
        e.method,
        e.evidence,
        e.replay_supported,
        e.judge_model,
        e.computed_at,
    )


def _row_to_observation(r: dict[str, Any]) -> Observation:
    tool_calls_raw: list[str] = list(r.get("tool_calls") or [])
    tool_calls: list[ToolCall] = []
    for raw in tool_calls_raw:
        try:
            tool_calls.append(msgspec.json.decode(raw.encode(), type=ToolCall))
        except msgspec.DecodeError:
            d: dict[str, Any] = json.loads(raw)
            tool_calls.append(
                ToolCall(
                    id=d.get("id", ""),
                    name=d.get("name", ""),
                    arguments=d.get("arguments", ""),
                    result=d.get("result"),
                    error=d.get("error"),
                )
            )
    return Observation(
        project_id=r["project_id"],
        trace_id=r["trace_id"],
        observation_id=r["observation_id"],
        parent_observation_id=r.get("parent_observation_id"),
        session_id=r.get("session_id"),
        user_id=r.get("user_id"),
        environment=r.get("environment") or "production",
        release=r.get("release"),
        name=r["name"],
        type=r["type"],
        level=r.get("level") or "DEFAULT",
        start_time=r["start_time"],
        end_time=r.get("end_time"),
        duration_ms=r.get("duration_ms"),
        status=r.get("status") or "unset",
        status_message=r.get("status_message"),
        input=r.get("input"),
        output=r.get("output"),
        input_ref=r.get("input_ref"),
        output_ref=r.get("output_ref"),
        model=r.get("model"),
        model_parameters=dict(r.get("model_parameters") or {}),
        usage=TokenUsage(
            prompt_tokens=r.get("prompt_tokens") or 0,
            completion_tokens=r.get("completion_tokens") or 0,
            cache_read_tokens=r.get("cache_read_tokens") or 0,
            cache_creation_tokens=r.get("cache_creation_tokens") or 0,
            total_tokens=r.get("total_tokens") or 0,
        ),
        cost=CostBreakdown(
            input_cost_usd=r.get("input_cost_usd") or 0.0,
            output_cost_usd=r.get("output_cost_usd") or 0.0,
            total_cost_usd=r.get("total_cost_usd") or 0.0,
        ),
        tool_definitions=dict(r.get("tool_definitions") or {}),
        tool_calls=tool_calls,
        tool_call_names=list(r.get("tool_call_names") or []),
        agent_id=r.get("agent_id"),
        agent_role=r.get("agent_role"),
        handoff_target_agent_id=r.get("handoff_target_agent_id"),
        prompt_name=r.get("prompt_name"),
        prompt_version=r.get("prompt_version"),
        prompt_label=r.get("prompt_label"),
        metadata=dict(r.get("metadata") or {}),
        tags=list(r.get("tags") or []),
        event_version=r["event_version"],
        ingested_at=r["ingested_at"],
    )


__all__ = ["DuckDBBackend"]
