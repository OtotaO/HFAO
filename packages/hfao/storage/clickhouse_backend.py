"""ClickHouse storage backend.

SPEC §4.3 (DDL), §6.1 (Docker/K8s shape), §6.2 (StorageBackend protocol),
§6.7 (AC). Uses clickhouse-connect over HTTP(S); DSN is parsed from
HFAO_CLICKHOUSE_DSN.

ReplacingMergeTree dedups on merge, so reads use FINAL for deterministic
behavior. This is the accepted cost for the canonical ``events_current``
semantics documented in §4.2.
"""

from __future__ import annotations

import re
import secrets
import threading
import time
from collections.abc import Collection, Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse
from uuid import uuid4

import msgspec

from hfao.schema.causal import CausalEdge, Method
from hfao.schema.events import CostBreakdown, Observation, TokenUsage, ToolCall
from hfao.schema.scores import Score
from hfao.storage import _sql_guard as guard
from hfao.storage import edges_in_scope

_DDL_PATH = Path(__file__).parent / "ddl" / "clickhouse.sql"

_ALLOWED_READONLY_PREFIXES = ("select", "with", "show", "describe", "desc")
_FORBIDDEN_READONLY = frozenset(
    {
        "insert", "update", "delete", "drop", "create", "alter", "attach",
        "detach", "truncate", "optimize", "rename", "system", "kill", "grant",
        "revoke", "set", "exchange", "use", "settings", "into", "outfile",
        "backup", "restore", "undrop", "move", "check",
    }
)

# Table functions / engines that reach outside the project-scoped tables
# (other databases, the filesystem, the network, other servers).
_FORBIDDEN_FUNCTIONS = frozenset(
    {
        "file", "url", "urlcluster", "remote", "remotesecure", "s3", "s3cluster",
        "gcs", "azureblobstorage", "azureblobstoragecluster", "hdfs",
        "hdfscluster", "mysql", "postgresql", "mongodb", "redis", "sqlite",
        "jdbc", "odbc", "executable", "input", "cluster", "clusterallreplicas",
        "merge", "dictionary", "deltalake", "hudi", "iceberg", "numbers",
        "numbers_mt", "zeros", "zeros_mt", "generaterandom", "view", "loop",
        "fuzzjson", "format", "values", "null", "filecluster", "mergetreeindex",
    }
)

_EVENT_COLUMNS = [
    "project_id",
    "trace_id",
    "observation_id",
    "parent_observation_id",
    "session_id",
    "user_id",
    "environment",
    "release",
    "name",
    "type",
    "level",
    "start_time",
    "end_time",
    "duration_ms",
    "status",
    "status_message",
    "input",
    "output",
    "input_ref",
    "output_ref",
    "model",
    "model_parameters",
    "prompt_tokens",
    "completion_tokens",
    "cache_read_tokens",
    "cache_creation_tokens",
    "total_tokens",
    "input_cost_usd",
    "output_cost_usd",
    "total_cost_usd",
    "tool_definitions",
    "tool_calls",
    "tool_call_names",
    "agent_id",
    "agent_role",
    "handoff_target_agent_id",
    "prompt_name",
    "prompt_version",
    "prompt_label",
    "metadata",
    "tags",
    "event_version",
    "ingested_at",
]

_SCORE_COLUMNS = [
    "project_id",
    "trace_id",
    "observation_id",
    "name",
    "value",
    "string_value",
    "source",
    "comment",
    "judge_model",
    "calibration_bias",
    "timestamp",
    "annotator_id",
    "eval_run_id",
    "event_version",
]

_EDGE_COLUMNS = [
    "project_id",
    "trace_id",
    "source_observation_id",
    "target_observation_id",
    "edge_type",
    "confidence",
    "method",
    "evidence",
    "replay_supported",
    "judge_model",
    "computed_at",
    "event_version",
]

# How the costs of purged events are kept (Q-27, Q-53).
#
# ALTER ... DELETE runs in the background and cannot be combined with an INSERT,
# so :meth:`ClickHouseBackend.purge_old` first marks what it will delete: it sets
# ``ingested_at`` to an instant after the year 2200 that is unique to the purge.
# Events stored later carry no mark, so a mark names a fixed set of rows. Their
# daily costs are then saved in ``cost_daily_mv``; from that moment, and not
# before, readers leave the marked rows of that date out.
#
# Saved rows have a project key of their own. The NUL keeps it apart from real
# ids, so project-scoped SQL never sees these rows. Each save has its own run id:
# the table sums rows of equal key, and an interrupted purge may be saved again
# by the next one. Of several saves of one mark and date the largest is complete.
# Marks (14 digits) and run ids (52 characters) put the parts at fixed offsets.
_MARK_0 = 7_258_118_400_000  # 2200-01-01 in ms, itself the mark of _DISCARD
_MARK_SPAN = 3_000_000_000_000  # DateTime64(3) ends in 2299
_MARK = "toUnixTimestamp64Milli(ingested_at)"
# The mark of rows whose costs are already in an old save (see below).
_DISCARD = _MARK_0
_SAVED_KEY = (
    f"concat(char(0), 'gone', char(0), leftPad(toString({_MARK}), 14, '0'), char(0), "
    "%(run)s, char(0), %(p)s)"
)
_IS_SAVED_KEY = (
    "(startsWith(project_id, concat(char(0), 'gone', char(0))) "
    "AND substring(project_id, 75) = %(p)s)"
)
_COST_READS = 10  # at most, while purges are running
# Saves made before marks existed: each holds a date's complete costs at the time
# in its run id. Events of the date stored since then come on top.
_IS_OLD_KEY = (
    "(startsWith(project_id, concat(char(0), 'purged', char(0))) "
    "AND substring(project_id, 62) = %(p)s)"
)


def _new_run_id() -> str:
    """52 characters, unique, and later ids sort higher."""
    return f"{time.time_ns():020d}{uuid4().hex}"


_SCOPED_TABLES = ("events", "scores", "causal_edges", "cost_daily_mv")
# Relations the scoping rewrite defines on top of the scoped tables, so SQL
# written against the canonical names (§4.2 ``events_current``: latest
# version per observation) runs on both backends. Never real tables here.
_VIRTUAL_TABLES = ("events_current",)
_QUERYABLE = (*_SCOPED_TABLES, *_VIRTUAL_TABLES)


class ClickHouseBackend:
    # clickhouse-connect ships partial type stubs; widening to Any at the
    # library boundary keeps the rest of the backend strictly typed.
    _client: Any

    def __init__(self, dsn: str) -> None:
        self._dsn = dsn
        self._lock = threading.RLock()
        self._database: str = str(parse_dsn(dsn)["database"])
        self._client = self._connect()

    def _connect(self, **options: Any) -> Any:
        import clickhouse_connect  # noqa: PLC0415

        params = parse_dsn(self._dsn)
        # clickhouse-connect stubs leave **kwargs as Unknown; widen here.
        client: Any = clickhouse_connect.get_client(  # pyright: ignore[reportUnknownMemberType]
            host=params["host"],
            port=params["port"],
            username=params["username"],
            password=params["password"],
            database=params["database"],
            secure=params["secure"],
            **options,
        )
        # The server refuses every statement of a session while one runs, also
        # one whose caller has given up. Nothing here needs a session.
        client.params.pop("session_id", None)
        return client

    def close(self) -> None:
        with self._lock:
            self._client.close()

    def init_schema(self) -> None:
        with self._lock:
            self._client.command(f"CREATE DATABASE IF NOT EXISTS `{self._database}`")
            for stmt in _split_ddl(_DDL_PATH.read_text()):
                self._client.command(stmt)
            self._save_unsaved_history()

    def _save_unsaved_history(self) -> None:
        """Save the dates purged by releases that did not save their costs.

        Only ``cost_daily_mv`` still knows them. Once late events arrive they
        could not be told from ordinary dates. Time 0 in the run id: no event
        was stored when the totals were taken. Dates of the last days are left
        out because their first events may be arriving just now.
        """
        self._client.command(
            """
            INSERT INTO cost_daily_mv
            SELECT concat(char(0), 'purged', char(0), %(run)s, char(0), project_id),
                   date, user_id, agent_id, model, prompt_name,
                   total_cost_usd, total_tokens, call_count
            FROM cost_daily_mv
            WHERE NOT startsWith(project_id, char(0)) AND date < today() - 2
              AND (toString(project_id), date) NOT IN (
                  SELECT toString(project_id), toDate(start_time) FROM events
                  UNION DISTINCT
                  SELECT if(startsWith(project_id, concat(char(0), 'gone', char(0))),
                            substring(project_id, 75), substring(project_id, 62)), date
                  FROM cost_daily_mv WHERE startsWith(project_id, char(0))
              )
            """,
            parameters={"run": "0" * 20 + uuid4().hex},
        )

    def write_events(self, events: Iterable[Observation]) -> int:
        rows = [_event_row(e) for e in events]
        if not rows:
            return 0
        with self._lock:
            self._client.insert("events", rows, column_names=_EVENT_COLUMNS)
        return len(rows)

    def write_scores(self, scores: Iterable[Score]) -> int:
        rows = [_score_row(s) for s in scores]
        if not rows:
            return 0
        with self._lock:
            self._client.insert("scores", rows, column_names=_SCORE_COLUMNS)
        return len(rows)

    def write_causal_edges(self, edges: Iterable[CausalEdge]) -> int:
        rows = [_edge_row(e) for e in edges]
        if not rows:
            return 0
        with self._lock:
            self._client.insert("causal_edges", rows, column_names=_EDGE_COLUMNS)
        return len(rows)

    def replace_causal_edges(
        self,
        project_id: str,
        trace_id: str,
        edges: Iterable[CausalEdge],
        methods: Collection[Method],
    ) -> int:
        scoped = edges_in_scope(project_id, trace_id, edges, methods)
        if not methods:
            return 0
        with self._lock:
            self._client.command(
                "DELETE FROM causal_edges WHERE project_id = %(p)s "
                "AND trace_id = %(t)s AND method IN %(m)s",
                parameters={"p": project_id, "t": trace_id, "m": tuple(methods)},
            )
            return self.write_causal_edges(scoped)

    def unattributed_failures(
        self,
        project_id: str,
        *,
        since: datetime,
        quiet_since: datetime,
        stalled_since: datetime,
        limit: int,
    ) -> dict[str, int]:
        failed = """
            SELECT trace_id FROM events
            WHERE project_id = %(p)s AND status = 'error'
              AND start_time >= toDateTime64(%(since)s, 3, 'UTC')
            UNION DISTINCT
            SELECT trace_id FROM scores
            WHERE project_id = %(p)s AND name = 'success' AND value < 0.5
              AND timestamp >= toDateTime64(%(since)s, 3, 'UTC')
        """
        sql = f"""
        SELECT trace_id, uniqExact(observation_id)
        FROM events
        WHERE project_id = %(p)s
          AND start_time >= toDateTime64(%(since)s, 3, 'UTC')
          AND trace_id IN ({failed})
          AND trace_id NOT IN (
              SELECT trace_id FROM causal_edges
              WHERE project_id = %(p)s AND trace_id IN ({failed})
          )
        GROUP BY trace_id
        HAVING max(ingested_at) <= toDateTime64(%(quiet)s, 3, 'UTC') AND (
            max(ingested_at) <= toDateTime64(%(stalled)s, 3, 'UTC')
            OR hasAll(
                groupUniqArray(observation_id),
                groupUniqArrayIf(parent_observation_id, parent_observation_id != '')
            )
        )
        ORDER BY max(start_time) DESC, trace_id
        LIMIT %(n)s
        """
        params = {
            "p": project_id,
            "since": _utc_text(since),
            "quiet": _utc_text(quiet_since),
            "stalled": _utc_text(stalled_since),
            "n": limit,
        }
        with self._lock:
            rows = self._client.query(sql, parameters=params).result_rows
        return {str(r[0]): int(r[1]) for r in rows}

    def get_trace(self, project_id: str, trace_id: str) -> list[Observation]:
        sql = (
            "SELECT * FROM events FINAL "
            "WHERE project_id = %(p)s AND trace_id = %(t)s "
            "ORDER BY start_time, observation_id"
        )
        with self._lock:
            res = self._client.query(sql, parameters={"p": project_id, "t": trace_id})
        cols = list(res.column_names)
        return [_row_to_observation(dict(zip(cols, r, strict=True))) for r in res.result_rows]

    def get_observations(
        self,
        keys: Collection[tuple[str, str, str]],
        *,
        started: Collection[datetime] | None = None,
    ) -> list[Observation]:
        if not keys:
            return []
        from clickhouse_connect.driver.external import ExternalData  # noqa: PLC0415

        # Sent as a table: ten thousand keys in the statement would exceed its
        # size limit and take ten times as long.
        external: Any = ExternalData(
            file_name="wanted.json",
            data=b"\n".join(msgspec.json.encode(k) for k in keys),
            fmt="JSONCompactEachRow",
            structure=["p String", "t String", "o String"],
        )
        params: dict[str, Any] = {}
        hours = ""
        if started is not None:
            # The very expression of the sorting key. A range of start times
            # would not do: toStartOfHour() wraps around in 2106, so the primary
            # index would exclude rows that are inside the range.
            hours = (
                "AND toStartOfHour(start_time) IN "
                "(SELECT toStartOfHour(toDateTime64(arrayJoin(%(hours)s), 3, 'UTC'))) "
            )
            params["hours"] = sorted({int(t.timestamp()) // 3600 * 3600 for t in started})
        sql = (
            "SELECT * FROM events FINAL WHERE project_id IN (SELECT p FROM wanted) "
            f"{hours}"
            "AND (project_id, trace_id, observation_id) IN (SELECT p, t, o FROM wanted)"
        )
        with self._lock:
            res = self._client.query(sql, parameters=params, external_data=external)
        cols = list(res.column_names)
        return [_row_to_observation(dict(zip(cols, r, strict=True))) for r in res.result_rows]

    def list_traces(
        self,
        project_id: str,
        *,
        where_sql: str = "1=1",
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        _assert_where_fragment(where_sql)
        # Project filter in a derived table: the fragment can only narrow the
        # already-scoped rows, never be OR-ed against the scope (§13.5).
        # The query is sent with no bind parameters, so clickhouse-connect
        # neither %-formats it client-side (a '%' or '%(p)s' in the fragment
        # stays literal) nor switches to server-side binding when the
        # fragment holds a '{name:Type}' literal (§9.3). The project id is an
        # escaped string literal instead.
        # The fragment marks spans rather than dropping them: it selects
        # traces, and the summary covers every span of those (Q-41).
        safe = _ch_str_literal(project_id)
        sql = f"""
        SELECT trace_id,
               min(start_time) AS first_start,
               max(coalesce(end_time, start_time)) AS last_end,
               count() AS span_count,
               sum(total_tokens) AS total_tokens,
               sum(total_cost_usd) AS total_cost_usd,
               max(status = 'error') AS has_error,
               anyIf(session_id, session_id != '') AS session_id,
               anyIf(user_id, user_id != '') AS user_id
        FROM (
            SELECT *, if(({where_sql}), 1, 0) AS is_hit
            FROM (SELECT * FROM events FINAL WHERE project_id = {safe}) AS events
        ) AS events
        GROUP BY trace_id
        HAVING max(is_hit) = 1
        ORDER BY first_start DESC, trace_id
        LIMIT {int(limit)} OFFSET {int(offset)}
        """
        with self._lock:
            res = self._client.query(sql)
        cols = list(res.column_names)
        out: list[dict[str, Any]] = []
        for r in res.result_rows:
            d = dict(zip(cols, r, strict=True))
            d["has_error"] = bool(d.get("has_error", 0))
            out.append(d)
        return out

    def search_traces_text(
        self, project_id: str, query: str, limit: int = 50
    ) -> list[dict[str, Any]]:
        """One row per matching trace; see the DuckDB backend (§9.2)."""
        sql = """
        SELECT trace_id,
               min(start_time) AS first_start,
               max(coalesce(end_time, start_time)) AS last_end,
               count() AS span_count,
               sum(total_tokens) AS total_tokens,
               sum(total_cost_usd) AS total_cost_usd,
               max(status = 'error') AS has_error,
               anyIf(session_id, session_id != '') AS session_id,
               anyIf(user_id, user_id != '') AS user_id
        FROM (
            SELECT *, (positionCaseInsensitive(input, %(q)s) > 0
                       OR positionCaseInsensitive(output, %(q)s) > 0
                       OR positionCaseInsensitive(name, %(q)s) > 0) AS is_hit
            FROM events FINAL
            WHERE project_id = %(p)s
        ) AS events
        GROUP BY trace_id
        HAVING max(is_hit) = 1
        ORDER BY maxIf(start_time, is_hit) DESC, trace_id
        LIMIT %(limit)s
        """
        with self._lock:
            res = self._client.query(
                sql, parameters={"p": project_id, "q": query, "limit": limit}
            )
        cols = list(res.column_names)
        rows = [dict(zip(cols, r, strict=True)) for r in res.result_rows]
        for d in rows:
            d["has_error"] = bool(d.get("has_error", 0))
        return rows

    def get_causal_edges(self, project_id: str, trace_id: str) -> list[CausalEdge]:
        sql = (
            "SELECT * FROM causal_edges FINAL "
            "WHERE project_id = %(p)s AND trace_id = %(t)s"
        )
        with self._lock:
            res = self._client.query(sql, parameters={"p": project_id, "t": trace_id})
        cols = list(res.column_names)
        out: list[CausalEdge] = []
        for row in res.result_rows:
            r = dict(zip(cols, row, strict=True))
            out.append(
                CausalEdge(
                    project_id=r["project_id"],
                    trace_id=r["trace_id"],
                    source_observation_id=r["source_observation_id"],
                    target_observation_id=r["target_observation_id"],
                    edge_type=r["edge_type"],
                    confidence=float(r["confidence"]),
                    method=r["method"],
                    evidence=r["evidence"] or "",
                    replay_supported=bool(r["replay_supported"]),
                    judge_model=r["judge_model"] or None,
                    computed_at=r["computed_at"],
                )
            )
        return out

    def get_scores(self, project_id: str, trace_id: str) -> list[Score]:
        sql = (
            "SELECT * FROM scores FINAL "
            "WHERE project_id = %(p)s AND trace_id = %(t)s"
        )
        with self._lock:
            res = self._client.query(sql, parameters={"p": project_id, "t": trace_id})
        cols = list(res.column_names)
        out: list[Score] = []
        for row in res.result_rows:
            r = dict(zip(cols, row, strict=True))
            out.append(
                Score(
                    project_id=r["project_id"],
                    trace_id=r["trace_id"],
                    observation_id=r["observation_id"] or None,
                    name=r["name"],
                    value=r["value"],
                    string_value=r["string_value"] or None,
                    source=r["source"],
                    comment=r["comment"] or None,
                    judge_model=r["judge_model"] or None,
                    calibration_bias=float(r.get("calibration_bias") or 0.0),
                    timestamp=r["timestamp"],
                    annotator_id=r["annotator_id"] or None,
                    eval_run_id=r["eval_run_id"] or None,
                )
            )
        return out

    def project_ids(self) -> set[str]:
        """Every project with stored events (retention's directory check, §6.4)."""
        with self._lock:
            res = self._client.query("SELECT DISTINCT project_id FROM events")
        return {str(r[0]) for r in res.result_rows}

    def purge_old(
        self, project_id: str, *, before: datetime
    ) -> dict[str, int]:
        """Delete rows older than ``before`` (§6.4) via ``ALTER TABLE ...
        DELETE`` mutations (asynchronous, not the lightweight ``DELETE FROM``).

        Returns per-table counts of rows matched when the mutation was
        submitted; ClickHouse applies the mutation in the background. Errors
        propagate so the retention worker records them per project.

        The costs of the deleted events are saved for :meth:`cost_rollup`, as
        described at ``_MARK_0``. A purge that stops half-way loses and doubles
        nothing: what it had marked is finished by the next one.
        """
        covered, old_saves = self._covered_by_old_save(project_id)
        params = {
            "p": project_id,
            "b": _utc_text(before),
            "run": _new_run_id(),
            "mark": _MARK_0 + 1 + secrets.randbelow(_MARK_SPAN),
            **old_saves,
        }
        old = "project_id = %(p)s AND {} < toDateTime64(%(b)s, 3, 'UTC')"
        # The version of an event that counts is the latest within its hour (see
        # the table's sorting key). If that one is purged, the others must go too.
        hour = "toStartOfHour(start_time) = toStartOfHour(toDateTime64(%(b)s, 3, 'UTC'))"
        counts: dict[str, int] = {}
        with self._lock:
            # Listed before marking: the mutation waits for all earlier ones, so
            # these marks are complete afterwards. Another purge's later mark may
            # not be, and is left to that purge.
            marks = [
                int(r[0])
                for r in self._client.query(
                    f"SELECT DISTINCT {_MARK} FROM events "
                    f"WHERE project_id = %(p)s AND {_MARK} >= {_MARK_0}",
                    parameters=params,
                ).result_rows
            ]
            found = self._client.query(
                f"SELECT count() FROM events WHERE {old.format('start_time')} "
                f"AND {_MARK} < {_MARK_0}",
                parameters=params,
            ).result_rows
            counts["events"] = int(found[0][0])
            if marks or counts["events"]:
                self._client.command(
                    f"""
                    ALTER TABLE events UPDATE ingested_at = fromUnixTimestamp64Milli(
                        if({covered}, {_DISCARD}, %(mark)s), 'UTC')
                    WHERE project_id = %(p)s AND {_MARK} < {_MARK_0} AND (
                        {old.format("start_time")}
                        OR {hour} AND (trace_id, observation_id) IN (
                            SELECT trace_id, observation_id FROM events FINAL
                            WHERE {old.format("start_time")} AND {hour}
                        )
                    )
                    """,
                    parameters=params,
                    settings={"mutations_sync": 1},
                )
                params["marks"] = [*marks, params["mark"], _DISCARD]
                self._client.command(
                    f"""
                    INSERT INTO cost_daily_mv
                    SELECT {_SAVED_KEY} AS key, toDate(start_time) AS date,
                           user_id, agent_id, model, prompt_name,
                           sum(total_cost_usd), sum(total_tokens), count()
                    FROM events FINAL
                    WHERE project_id = %(p)s
                      AND {_MARK} IN %(marks)s AND {_MARK} != {_DISCARD}
                    GROUP BY key, date, user_id, agent_id, model, prompt_name
                    """,
                    parameters=params,
                )
                self._client.command(
                    "ALTER TABLE events DELETE "
                    f"WHERE project_id = %(p)s AND {_MARK} IN %(marks)s",
                    parameters=params,
                )
            for table, column in (("scores", "timestamp"), ("causal_edges", "computed_at")):
                where = old.format(column)
                pre = self._client.query(
                    f"SELECT count() FROM {table} WHERE {where}", parameters=params
                )
                rows = pre.result_rows
                counts[table] = int(rows[0][0]) if rows else 0
                self._client.command(
                    f"ALTER TABLE {table} DELETE WHERE {where}", parameters=params
                )
        return counts

    def _covered_by_old_save(self, project_id: str) -> tuple[str, dict[str, Any]]:
        """Whether an event's cost is in an old save: a predicate, its parameters.

        Of the old saves of a date the one that counted the most events stands,
        and of equals the latest. ``old_runs`` names them.
        """
        with self._lock:
            rows = self._client.query(
                f"""
                SELECT toRelativeDayNum(date),
                       argMax(run, (calls, run)) AS best,
                       intDiv(toUInt64(substring(best, 1, 20)), 1000000)
                FROM (
                    SELECT date, substring(project_id, 9, 52) AS run,
                           sum(call_count) AS calls
                    FROM cost_daily_mv WHERE {_IS_OLD_KEY}
                    GROUP BY date, run
                )
                GROUP BY date
                """,
                parameters={"p": project_id},
            ).result_rows
        if not rows:
            return "0", {}
        return (
            f"{_MARK} < transform(toRelativeDayNum(toDate(start_time)), "
            "%(old_days)s, %(old_times)s, 0)",
            {
                "old_days": [int(r[0]) for r in rows],
                "old_runs": [str(r[1]) for r in rows],
                "old_times": [int(r[2]) for r in rows],
            },
        )

    def refresh_cost_rollup(self) -> int:
        """No-op: :meth:`cost_rollup` aggregates the events themselves, and
        ClickHouse maintains ``cost_daily_mv`` on insert (§8.3, Q-27). The
        method exists to satisfy the :class:`StorageBackend` protocol and to
        let cross-backend workers call it without branching."""
        try:
            with self._lock:
                row = self._client.query("SELECT count() FROM cost_daily_mv").result_rows
            return int(row[0][0]) if row else 0
        except Exception:  # noqa: BLE001 — non-fatal informational return
            return 0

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
        covered, old_saves = self._covered_by_old_save(project_id)
        old_run = "''"
        if old_saves:
            old_run = (
                "transform(toRelativeDayNum(date), %(old_days)s, %(old_runs)s, '')"
            )
        # The sum of these sources, by ``src``:
        #   hot    stored events, latest version of each, by mark (0 is none);
        #   saved  costs of a mark: of its runs, the one that counted the most
        #          events. It replaces the hot events with that mark and date;
        #   old    costs saved before there were marks;
        #   view   only for dates with none of the above, purged before costs
        #          were saved. It counts every version of a re-versioned event.
        sql = f"""
        SELECT {select_cols},
               sum(cost)   AS total_cost_usd,
               sum(tokens) AS total_tokens,
               sum(calls)  AS call_count
        FROM (
            SELECT *,
                   max((src = 'saved', src_calls, run)) OVER (PARTITION BY date, mark) AS best,
                   max(src != 'view') OVER (PARTITION BY date) AS known
            FROM (
                SELECT *, sum(calls) OVER (PARTITION BY date, mark, src, run) AS src_calls
                FROM (
                    SELECT 'hot' AS src, '' AS run,
                           if({_MARK} >= {_MARK_0}, {_MARK}, 0) AS mark,
                           toDate(start_time) AS date,
                           user_id, agent_id, model, prompt_name,
                           sum(total_cost_usd) AS cost, sum(total_tokens) AS tokens,
                           count() AS calls
                    FROM events FINAL
                    WHERE project_id = %(p)s
                      AND toDate(start_time) BETWEEN %(df)s AND %(dt)s
                      AND {_MARK} != {_DISCARD} AND NOT ({covered})
                    GROUP BY mark, date, user_id, agent_id, model, prompt_name
                    UNION ALL
                    SELECT multiIf(project_id = %(p)s, 'view', {_IS_SAVED_KEY}, 'saved', 'old')
                               AS src,
                           if(src = 'saved', substring(project_id, 22, 52), '') AS run,
                           multiIf(src = 'saved', toInt64(substring(project_id, 7, 14)),
                                   src = 'old', -1, -2) AS mark,
                           date, user_id, agent_id, model, prompt_name,
                           total_cost_usd, total_tokens, call_count
                    FROM cost_daily_mv
                    WHERE date BETWEEN %(df)s AND %(dt)s
                      AND (project_id = %(p)s OR {_IS_SAVED_KEY}
                           OR {_IS_OLD_KEY} AND substring(project_id, 9, 52) = {old_run})
                )
            )
        )
        WHERE (src = 'saved', run) = (best.1, best.3) AND (src != 'view' OR known = 0)
        GROUP BY {select_cols}
        ORDER BY 1
        """
        params = {
            "p": project_id, "df": date_from.date(), "dt": date_to.date(), **old_saves,
        }
        # A statement does not see both tables at the same instant. If a purge has
        # saved costs meanwhile, it may have counted events twice: ask again.
        saves = self._count_saves(project_id)
        reads = 0
        while True:
            with self._lock:
                res = self._client.query(sql, parameters=params)
            before, saves = saves, self._count_saves(project_id)
            reads += 1
            if saves == before or reads == _COST_READS:
                break
        cols = list(res.column_names)
        return [dict(zip(cols, r, strict=True)) for r in res.result_rows]

    def _count_saves(self, project_id: str) -> int:
        with self._lock:
            rows = self._client.query(
                f"SELECT uniqExact(project_id) FROM cost_daily_mv WHERE {_IS_SAVED_KEY}",
                parameters={"p": project_id},
            ).result_rows
        return int(rows[0][0])

    def unpriced_calls(
        self, project_id: str, *, date_from: datetime, date_to: datetime
    ) -> int:
        sql = """
        SELECT count()
        FROM events FINAL
        WHERE project_id = %(p)s
          AND toDate(start_time) BETWEEN %(df)s AND %(dt)s
          AND type IN ('GENERATION', 'EMBEDDING')
          AND total_tokens > 0
          AND total_cost_usd = 0
        """
        with self._lock:
            res = self._client.query(
                sql,
                parameters={
                    "p": project_id,
                    "df": date_from.date(),
                    "dt": date_to.date(),
                },
            )
        return int(res.result_rows[0][0])

    def execute_readonly_sql(self, project_id: str, sql: str) -> list[dict[str, Any]]:
        """Run one read-only query scoped to ``project_id`` (§6.2, §13.5).

        The lexical guard restricts table references to the bare scoped
        names (or the query's own CTEs) before the CTE rewrite; the server
        additionally runs the statement with ``readonly=1``.
        """
        tokens = _assert_read_only(sql)
        if guard.metadata_statement(tokens, _SCOPED_TABLES):
            scoped = sql
        else:
            self._assert_no_shadowed_relations(tokens)
            scoped = _scope_project(sql, tokens, project_id)
        with self._lock:
            res = self._client.query(scoped, settings={"readonly": 1})
        cols = list(res.column_names)
        return [dict(zip(cols, r, strict=True)) for r in res.result_rows]

    def _assert_no_shadowed_relations(self, tokens: list[guard.Token]) -> None:
        """Refuse names the guard accepts but ClickHouse may resolve to a real,
        unscoped relation.

        The guard compares names case-insensitively and accepts a user CTE
        name everywhere, but ClickHouse identifiers are case-sensitive and a
        CTE's own body sees the real table of the same name. So no relation
        in the database may match (ignoring case) a user CTE name, nor a
        scoped/virtual name other than the physical scoped tables themselves
        (``WITH other AS (SELECT * FROM other)``, ``... FROM FOO`` beside a
        CTE ``foo``, a stray ``EVENTS`` table).
        """
        names = guard.top_level_cte_names(tokens) | set(_QUERYABLE)
        clash = sorted(
            n for n in self._catalog_relation_names()
            if n.lower() in names and n not in _SCOPED_TABLES
        )
        if clash:
            raise PermissionError(
                f"CTE or table names may not shadow existing relations: {clash}"
            )

    def _catalog_relation_names(self) -> list[str]:
        with self._lock:
            res = self._client.query(
                "SELECT name FROM system.tables WHERE database = currentDatabase()"
            )
        return [str(r[0]) for r in res.result_rows]


# clickhouse-connect speaks HTTP(S) only. A ``clickhouse://`` DSN naming
# the native-protocol port (the Appendix A example uses :9000) is mapped
# to the server's matching HTTP port; http(s):// ports are used as given.
_NATIVE_TO_HTTP_PORT = {9000: 8123, 9440: 8443}
_DATABASE_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def parse_dsn(dsn: str) -> dict[str, Any]:
    parsed = urlparse(dsn)
    scheme = parsed.scheme.lower()
    if scheme not in {"clickhouse", "clickhouses", "http", "https"}:
        raise ValueError(f"Unsupported ClickHouse DSN scheme: {scheme}")
    secure = scheme in {"clickhouses", "https"}
    default_port = 8443 if secure else 8123
    port = parsed.port or default_port
    if scheme in {"clickhouse", "clickhouses"}:
        port = _NATIVE_TO_HTTP_PORT.get(port, port)
    database = (parsed.path or "/default").lstrip("/") or "default"
    if not _DATABASE_RE.match(database):
        raise ValueError(
            f"Invalid ClickHouse database name in DSN: {database!r} "
            "(expected a single identifier of letters, digits, '_' or '-')"
        )
    return {
        "host": parsed.hostname or "localhost",
        "port": port,
        "username": unquote(parsed.username) if parsed.username else "default",
        "password": unquote(parsed.password) if parsed.password else "",
        "database": database,
        "secure": secure,
    }


def _utc_text(ts: datetime) -> str:
    """``ts`` for ``toDateTime64(..., 3, 'UTC')``; a naive value is UTC."""
    if ts.tzinfo is not None:
        ts = ts.astimezone(timezone.utc)
    return ts.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def _row_version(ts: datetime) -> int:
    """Monotonic ReplacingMergeTree version for rows without one (§4.3).

    Scores and causal edges carry no ``event_version`` field (§4.1), so
    their wall-clock time in microseconds is used: a re-sent or recomputed
    row with a later timestamp wins by version, not by merge order.
    """
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return max(int(ts.timestamp() * 1_000_000), 0)


def _split_ddl(text: str) -> list[str]:
    parts = [p.strip() for p in text.split(";")]
    return [p for p in parts if p]


def _assert_where_fragment(where_sql: str) -> None:
    tokens = guard.assert_where_fragment(where_sql, dialect="clickhouse")
    guard.assert_table_refs(
        tokens,
        allowed=set(),
        forbidden_functions=_FORBIDDEN_FUNCTIONS,
        clickhouse_in_functions=True,
    )


def _assert_read_only(sql: str) -> list[guard.Token]:
    """Statement checks on the literal/comment-stripped token stream.

    Returns the tokens (without trailing ``;``) for the scoping rewrite.
    """
    tokens = guard.assert_single_statement(guard.tokenize(sql, dialect="clickhouse"))
    if guard.leading_keyword(tokens) not in _ALLOWED_READONLY_PREFIXES:
        raise PermissionError("Only SELECT/WITH/SHOW/DESCRIBE queries are allowed")
    guard.assert_no_forbidden_words(tokens, _FORBIDDEN_READONLY)
    for i, t in enumerate(tokens):
        # FORMAT <name> changes the output format; format(...) is a function.
        if t.kind == "word" and t.text == "format":
            nxt = tokens[i + 1] if i + 1 < len(tokens) else None
            if nxt is None or nxt.kind != "punct" or nxt.text != "(":
                raise PermissionError("FORMAT clauses are not allowed")
    if guard.metadata_statement(tokens, _SCOPED_TABLES):
        return tokens
    # Only CTEs of the leading WITH clause are in scope for every reference;
    # a CTE declared in a sub-query is not visible outside it, where the same
    # name would resolve to a real (unscoped) table.
    user_ctes = guard.top_level_cte_names(tokens)
    if user_ctes & set(_QUERYABLE):
        raise PermissionError("CTE names may not reuse the scoped table names")
    guard.assert_table_refs(
        tokens,
        allowed=set(_QUERYABLE) | user_ctes,
        forbidden_functions=_FORBIDDEN_FUNCTIONS,
        clickhouse_in_functions=True,
    )
    return tokens


def _ch_str_literal(value: str) -> str:
    """A ClickHouse single-quoted string literal for ``value``."""
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


def _scope_project(sql: str, tokens: list[guard.Token], project_id: str) -> str:
    safe = _ch_str_literal(project_id)
    ctes = ",\n".join(
        [
            f"{t} AS (SELECT * FROM {t} FINAL WHERE project_id = {safe})"
            for t in _SCOPED_TABLES
        ]
        # Reads the already scoped, FINAL ``events`` CTE above, so it must
        # come after it.
        + ["events_current AS (SELECT * FROM events)"]
    )
    body = sql[: tokens[-1].end]  # drop any trailing ';'
    if guard.leading_keyword(tokens) == "with":
        recursive, offset = guard.with_body_offset(tokens)
        head = "WITH RECURSIVE" if recursive else "WITH"
        return f"{head} {ctes},\n{body[offset:]}"
    return f"WITH {ctes}\n{body}"


def _event_row(e: Observation) -> list[Any]:
    usage: TokenUsage = e.usage
    cost: CostBreakdown = e.cost
    return [
        e.project_id,
        e.trace_id,
        e.observation_id,
        e.parent_observation_id or "",
        e.session_id or "",
        e.user_id or "",
        e.environment,
        e.release or "",
        e.name,
        e.type,
        e.level,
        e.start_time,
        e.end_time,
        e.duration_ms or 0,
        e.status,
        e.status_message or "",
        e.input or "",
        e.output or "",
        e.input_ref or "",
        e.output_ref or "",
        e.model or "",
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
        e.agent_id or "",
        e.agent_role or "",
        e.handoff_target_agent_id or "",
        e.prompt_name or "",
        e.prompt_version or 0,
        e.prompt_label or "",
        dict(e.metadata),
        list(e.tags),
        e.event_version,
        e.ingested_at,
    ]


def _score_row(s: Score) -> list[Any]:
    return [
        s.project_id,
        s.trace_id,
        s.observation_id or "",
        s.name,
        s.value,
        s.string_value or "",
        s.source,
        s.comment or "",
        s.judge_model or "",
        s.calibration_bias,
        s.timestamp,
        s.annotator_id or "",
        s.eval_run_id or "",
        _row_version(s.timestamp),  # event_version
    ]


def _edge_row(e: CausalEdge) -> list[Any]:
    return [
        e.project_id,
        e.trace_id,
        e.source_observation_id,
        e.target_observation_id,
        e.edge_type,
        e.confidence,
        e.method,
        e.evidence,
        e.replay_supported,
        e.judge_model or "",
        e.computed_at,
        _row_version(e.computed_at),  # event_version
    ]


def _row_to_observation(r: dict[str, Any]) -> Observation:
    import json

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
        parent_observation_id=r.get("parent_observation_id") or None,
        session_id=r.get("session_id") or None,
        user_id=r.get("user_id") or None,
        environment=r.get("environment") or "production",
        release=r.get("release") or None,
        name=r["name"],
        type=r["type"],
        level=r.get("level") or "DEFAULT",
        start_time=r["start_time"],
        end_time=r.get("end_time"),
        duration_ms=r.get("duration_ms"),
        status=r.get("status") or "unset",
        status_message=r.get("status_message") or None,
        input=r.get("input") or None,
        output=r.get("output") or None,
        input_ref=r.get("input_ref") or None,
        output_ref=r.get("output_ref") or None,
        model=r.get("model") or None,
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
        agent_id=r.get("agent_id") or None,
        agent_role=r.get("agent_role") or None,
        handoff_target_agent_id=r.get("handoff_target_agent_id") or None,
        prompt_name=r.get("prompt_name") or None,
        prompt_version=r.get("prompt_version") or None,
        prompt_label=r.get("prompt_label") or None,
        metadata=dict(r.get("metadata") or {}),
        tags=list(r.get("tags") or []),
        event_version=int(r["event_version"]),
        ingested_at=r["ingested_at"],
    )


__all__ = ["ClickHouseBackend", "parse_dsn"]
