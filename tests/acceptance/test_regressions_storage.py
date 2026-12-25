"""Regression tests for storage-layer defects (SPEC §6.2, §13.5, Appendix C).

Each test reproduces a confirmed defect and pins the fixed behaviour. These
are additive to the §14 / §6.7 minimum.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import duckdb
import msgspec
import pytest
from hfao.compute.anomaly import DEFAULT_PROBES
from hfao.compute.monitor import KeywordTemplateGenerator
from hfao.schema.events import CostBreakdown, Observation, TokenUsage
from hfao.storage import clickhouse_backend as chb
from hfao.storage.duckdb_backend import DuckDBBackend

_T0 = datetime(2026, 4, 1, 12, 0, 0, tzinfo=timezone.utc)


def _obs(
    project_id: str,
    trace_id: str,
    observation_id: str = "o1",
    *,
    input: str | None = None,  # noqa: A002 — matches SPEC §4.1 Observation.input
    status: str = "ok",
    name: str = "test",
) -> Observation:
    return Observation(
        project_id=project_id,
        trace_id=trace_id,
        observation_id=observation_id,
        name=name,
        type="GENERATION",
        start_time=_T0,
        end_time=_T0 + timedelta(milliseconds=120),
        duration_ms=120,
        ingested_at=_T0,
        status=status,  # type: ignore[arg-type] — test helper passes literals
        input=input,
        usage=TokenUsage(total_tokens=10),
        cost=CostBreakdown(total_cost_usd=1.0),
        event_version=1,
    )


@pytest.fixture
def two_tenants() -> DuckDBBackend:
    b = DuckDBBackend(":memory:")
    b.init_schema()
    b.write_events(
        [
            _obs("p1", "t1", input="hello"),
            _obs("p2", "t2", input="SECRET-P2"),
        ]
    )
    return b


# --------------------------------------------------------------------------- #
# execute_readonly_sql: qualified names / table functions / file scans
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM main.events",
        "SELECT project_id, input FROM memory.main.events",
        'SELECT * FROM "main"."events"',
        "SELECT * FROM main . events_current",
        "SELECT (SELECT count(*) FROM main.scores) FROM events",
        "SELECT * FROM events WHERE trace_id IN (SELECT trace_id FROM main.causal_edges)",
        "SELECT * FROM query_table('events')",
        "SELECT * FROM read_csv('/etc/hostname')",
        "SELECT * FROM information_schema.tables",
        "SELECT * FROM 'x.parquet'",
        "SELECT * FROM duckdb_settings()",
        "SELECT * FROM duckdb_tables",
        "WITH duckdb_tables AS (SELECT 1) SELECT * FROM events",
        "SELECT * FROM (FROM main.events)",
    ],
)
def test_readonly_sql_rejects_qualified_and_function_refs(
    two_tenants: DuckDBBackend, sql: str
) -> None:
    with pytest.raises(PermissionError):
        two_tenants.execute_readonly_sql("p1", sql)


def test_readonly_sql_bare_names_stay_scoped(two_tenants: DuckDBBackend) -> None:
    rows = two_tenants.execute_readonly_sql(
        "p1",
        "SELECT e.project_id, e.input FROM events e "
        "JOIN events_current c ON c.trace_id = e.trace_id "
        "WHERE e.trace_id IN (SELECT trace_id FROM events)",
    )
    assert rows == [{"project_id": "p1", "input": "hello"}]


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT content FROM read_text('/etc/passwd')",
        "SELECT * FROM read_csv('/etc/passwd', header=false, sep='\\n')",
        "SELECT * FROM glob('/*')",
        "SELECT * FROM read_parquet('https://example.com/x.parquet')",
        "SELECT * FROM '/etc/passwd'",
    ],
)
def test_readonly_sql_rejects_external_access(
    two_tenants: DuckDBBackend, sql: str
) -> None:
    with pytest.raises(PermissionError):
        two_tenants.execute_readonly_sql("p1", sql)


def test_engine_external_access_is_disabled(two_tenants: DuckDBBackend) -> None:
    """Defence in depth: even SQL that slipped past the guard cannot read files."""
    con = two_tenants._con  # noqa: SLF001 — asserting the instance hardening
    with pytest.raises(duckdb.Error):
        con.execute("SELECT * FROM read_text('/etc/passwd')").fetchall()


# --------------------------------------------------------------------------- #
# list_traces where_sql injection
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "where",
    [
        "1=1) OR (1=1",
        "EXISTS (SELECT 1 FROM events e2 WHERE e2.project_id='p2' "
        "AND e2.input LIKE 'SECRET%')",
        "EXISTS (FROM main.events e2 WHERE e2.project_id='p2')",
        "1=0) GROUP BY trace_id UNION ALL SELECT trace_id, NULL, NULL, 0, 0, 0, "
        "false, NULL, NULL FROM main.events WHERE (1=1",
        "1=1 -- x",
        "EXISTS (SELECT 1 FROM main.events x WHERE x.project_id='p2')",
        "CAST((SELECT content FROM read_text('/etc/passwd')) AS INT) = 1",
        "length(input) > 0 OR trace_id IN (SELECT trace_id FROM main.events)",
        "trace_id = ?",
        "status = $$ok$$",
    ],
)
def test_list_traces_rejects_injected_where(
    two_tenants: DuckDBBackend, where: str
) -> None:
    with pytest.raises(PermissionError) as exc:
        two_tenants.list_traces("p1", where_sql=where)
    assert "root:" not in str(exc.value)


def test_list_traces_where_paren_inside_literal(two_tenants: DuckDBBackend) -> None:
    rows = two_tenants.list_traces(
        "p1", where_sql="status = 'ok' AND (name = 'test' OR name = ')')"
    )
    assert [r["trace_id"] for r in rows] == ["t1"]


def test_list_traces_plain_filters_still_work(two_tenants: DuckDBBackend) -> None:
    assert two_tenants.list_traces("p1", where_sql="status = 'error'") == []
    assert [r["trace_id"] for r in two_tenants.list_traces("p1")] == ["t1"]


# --------------------------------------------------------------------------- #
# execute_readonly_sql: advertised statement kinds / false positives
# --------------------------------------------------------------------------- #


def test_readonly_sql_accepts_with_show_describe(two_tenants: DuckDBBackend) -> None:
    rows = two_tenants.execute_readonly_sql(
        "p1", "WITH x AS (SELECT * FROM events) SELECT count(*) AS n FROM x"
    )
    assert rows == [{"n": 1}]
    assert two_tenants.execute_readonly_sql("p1", "SHOW TABLES")
    described = two_tenants.execute_readonly_sql("p1", "DESCRIBE events")
    assert any(r["column_name"] == "project_id" for r in described)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT count(*) AS n FROM events WHERE name = 'delete user'",
        'SELECT count(*) AS "update" FROM events',
        "SELECT 'a;b' AS a",
        "-- c\nSELECT 1 AS a",
        "SELECT 1 AS a;",
    ],
)
def test_readonly_sql_ignores_keywords_in_literals_and_comments(
    two_tenants: DuckDBBackend, sql: str
) -> None:
    assert two_tenants.execute_readonly_sql("p1", sql)


@pytest.mark.parametrize(
    "sql",
    [
        "WITH x AS (SELECT 1) INSERT INTO events SELECT * FROM events",
        "/* c */ DELETE FROM events",
        "SELECT 1 /* ' */; DROP TABLE events",
        "PRAGMA table_info('events')",
        "SHOW ALL TABLES",
        "DESCRIBE main.events",
        "DESCRIBE SELECT * FROM main.events",
        "SELECT 1; SELECT 2",
        "SET enable_external_access=true",
        "WITH events AS (SELECT * FROM main.events) SELECT * FROM events",
    ],
)
def test_readonly_sql_rejects_more_writes(
    two_tenants: DuckDBBackend, sql: str
) -> None:
    with pytest.raises(PermissionError):
        two_tenants.execute_readonly_sql("p1", sql)


def test_builtin_monitor_and_anomaly_sql_still_accepted(
    two_tenants: DuckDBBackend,
) -> None:
    gen = KeywordTemplateGenerator()
    for desc in ("error rate", "total cost", "latency p95", "token usage", "count"):
        sql = gen.generate(description=desc, window="1h").sql
        two_tenants.execute_readonly_sql("p1", sql)
    # The templates target the DuckDB ``events_current`` view; the same
    # shapes against the ClickHouse table names must pass the CH guard.
    for probe in DEFAULT_PROBES:
        chb._assert_read_only(  # noqa: SLF001 — server-free guard check
            probe.sql.replace("events_current", "events")
        )


# --------------------------------------------------------------------------- #
# ClickHouse guard (server-free)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM hfao.events",
        "SELECT * FROM `default`.events",
        "SELECT * FROM system.tables",
        "SELECT * FROM system.query_log",
        "SELECT * FROM url('http://169.254.169.254/', 'RawBLOB')",
        "SELECT * FROM file('x', 'LineAsString')",
        "SELECT * FROM remote('h', 'db', 't')",
        "SELECT * FROM merge('hfao', '^events$')",
        "SELECT * FROM events, system.tables",
        "SELECT * FROM events e JOIN system.tables t ON 1",
        "SELECT * FROM events WHERE trace_id IN system.tables",
        "SELECT * FROM events WHERE trace_id IN (SELECT name FROM system.tables)",
        "SELECT (SELECT count() FROM hfao.events) AS n",
        "SELECT file('/etc/passwd')",
        "SELECT dictGet('d', 'a', 1)",
        "SELECT 1 SETTINGS readonly=0",
        "SELECT 1 INTO OUTFILE 'x'",
        "SELECT 1 FORMAT TabSeparated",
        "SELECT 1 # comment",
        "SELECT 'a\\' FROM system.tables",
        "SHOW DATABASES",
        "DESCRIBE system.tables",
        "SELECT 1; DROP TABLE events",
        "WITH events AS (SELECT * FROM events) SELECT * FROM events",
        "SELECT * FROM (SELECT * FROM events) AS x, system.tables",
    ],
)
def test_clickhouse_readonly_guard_rejects(sql: str) -> None:
    with pytest.raises(PermissionError):
        chb._assert_read_only(sql)  # noqa: SLF001 — server-free guard check


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT count() AS n FROM events",
        "SELECT e.trace_id, s.value FROM events e JOIN scores s ON s.trace_id = e.trace_id",
        "WITH x AS (SELECT trace_id FROM events) SELECT count() FROM x",
        "SELECT count() FROM events WHERE name = 'a.b(' AND trace_id IN ('t1')",
        "SELECT extract(DAY FROM start_time) AS d FROM events",
        "SELECT * FROM events FINAL",
        "SHOW TABLES",
        "DESCRIBE TABLE events",
        "SELECT formatDateTime(start_time, '%F') FROM events;",
    ],
)
def test_clickhouse_readonly_guard_accepts(sql: str) -> None:
    chb._assert_read_only(sql)  # noqa: SLF001


# CTE scope and functional IN forms (review finding): a CTE declared inside a
# sub-query is not visible outside it, so an outer reference to that name
# reaches a real, unscoped table (e.g. the MV inner table ``.inner_id.<uuid>``
# that SHOW TABLES lists). ``in(x, tbl)`` and friends take a table on the
# right-hand side just like the keyword form ``x IN tbl``.
@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM (WITH users AS (SELECT 1) SELECT 1) AS s, users",
        "SELECT * FROM (WITH `.inner_id.abc` AS (SELECT 1) SELECT 1) AS s, `.inner_id.abc`",
        "SELECT * FROM events WHERE trace_id IN (WITH u AS (SELECT 1) SELECT 1) OR 1 IN u",
        "WITH `.inner_id.abc` AS (SELECT 1) SELECT * FROM `.inner_id.abc`",
        "WITH x AS (SELECT 1) SELECT * FROM (WITH y AS (SELECT 1) SELECT 1) AS s, y",
        "SELECT * FROM events WHERE in(trace_id, users)",
        "SELECT * FROM events WHERE in(trace_id, (users))",
        "SELECT * FROM events WHERE in(trace_id, system.tables)",
        "SELECT * FROM events WHERE trace_id IN (users)",
        "SELECT * FROM events WHERE notIn(trace_id, users)",
        "SELECT * FROM events WHERE globalIn(trace_id, users)",
        "SELECT * FROM events WHERE globalNotIn(trace_id, users)",
        "SELECT * FROM events WHERE nullIn(trace_id, users)",
        "SELECT * FROM events WHERE inIgnoreSet(trace_id, users)",
    ],
)
def test_clickhouse_readonly_guard_rejects_scope_and_in_function_bypass(sql: str) -> None:
    with pytest.raises(PermissionError):
        chb._assert_read_only(sql)  # noqa: SLF001


@pytest.mark.parametrize(
    "sql",
    [
        "WITH x AS (SELECT 1 AS a), y AS (SELECT a FROM x) SELECT * FROM y",
        "WITH x AS (SELECT trace_id FROM events) "
        "SELECT * FROM (SELECT * FROM x) AS s WHERE trace_id IN x",
        "WITH 5 AS k SELECT count() FROM events WHERE total_tokens > k",
        "SELECT * FROM events WHERE trace_id IN ('a', 'b')",
        "SELECT * FROM events WHERE trace_id IN (SELECT trace_id FROM scores)",
    ],
)
def test_clickhouse_readonly_guard_accepts_top_level_ctes(sql: str) -> None:
    chb._assert_read_only(sql)  # noqa: SLF001


@pytest.mark.parametrize(
    "where",
    [
        "in(trace_id, users)",
        "in(trace_id, (users))",
        "trace_id IN (users)",
        "notIn(trace_id, users)",
        "globalIn(trace_id, users)",
        "globalNotNullIn(trace_id, users)",
    ],
)
def test_clickhouse_where_guard_rejects_in_function_forms(where: str) -> None:
    with pytest.raises(PermissionError):
        chb._assert_where_fragment(where)  # noqa: SLF001


def test_clickhouse_scope_merges_user_with() -> None:
    sql = "WITH x AS (SELECT * FROM events) SELECT count() FROM x;"
    tokens = chb._assert_read_only(sql)  # noqa: SLF001
    scoped = chb._scope_project(sql, tokens, "p'1\\")  # noqa: SLF001
    assert scoped.startswith("WITH events AS (")
    assert "project_id = 'p\\'1\\\\'" in scoped
    assert scoped.rstrip().endswith("FROM x")
    assert scoped.count("WITH") == 1


@pytest.mark.parametrize(
    "where",
    [
        "1=1) OR (1=1",
        "EXISTS (SELECT 1 FROM events e2 WHERE e2.project_id='p2')",
        "1=1 -- x",
        "trace_id IN system.tables",
        "file('/etc/passwd') != ''",
        "1=1 SETTINGS readonly=0",
        "name = 'x\\' OR 1=1",
    ],
)
def test_clickhouse_where_guard_rejects(where: str) -> None:
    with pytest.raises(PermissionError):
        chb._assert_where_fragment(where)  # noqa: SLF001


def test_clickhouse_where_guard_accepts_plain_filters() -> None:
    chb._assert_where_fragment("status = 'error'")  # noqa: SLF001
    chb._assert_where_fragment("model IN ('a', 'b') AND total_tokens > 3")  # noqa: SLF001


# --------------------------------------------------------------------------- #
# Parquet export: no helper column, still works with external access off
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("file_backed", [False, True])
def test_parquet_export_matches_events_schema(tmp_path: Path, file_backed: bool) -> None:
    path = str(tmp_path / "hfao.duckdb") if file_backed else ":memory:"
    b = DuckDBBackend(path)
    b.init_schema()
    v1 = _obs("p1", "t1", "o1")
    b.write_events([v1, _obs("p1", "t1", "o2")])
    b.write_events(
        [
            Observation(
                **{
                    f: getattr(v1, f)
                    for f in v1.__struct_fields__
                    if f not in {"event_version", "status"}
                },
                event_version=2,
                status="error",
            )
        ]
    )
    out = tmp_path / "shard.parquet"
    n = b.export_events_to_parquet(
        "p1", start=_T0 - timedelta(hours=1), end=_T0 + timedelta(hours=1),
        out_path=str(out),
    )
    assert n == 2
    b.close()

    check = duckdb.connect(":memory:")
    cols = check.execute(f"SELECT * FROM read_parquet('{out}') LIMIT 0").description
    names = [c[0] for c in cols]
    assert "rn" not in names
    ddl = (
        Path(__file__).parents[2] / "packages" / "hfao" / "storage" / "ddl" / "duckdb.sql"
    ).read_text()
    check.execute(ddl)
    expected = [
        r[0]
        for r in check.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name = 'events' ORDER BY ordinal_position"
        ).fetchall()
    ]
    assert names == expected
    check.execute(f"INSERT INTO events SELECT * FROM read_parquet('{out}')")
    rows = check.execute(
        "SELECT observation_id, event_version, status FROM events ORDER BY 1"
    ).fetchall()
    assert rows == [("o1", 2, "error"), ("o2", 1, "ok")]

    if file_backed:
        reopened = DuckDBBackend(path)
        reopened.init_schema()
        assert len(reopened.get_trace("p1", "t1")) == 2
        reopened.write_events([_obs("p1", "t9")])
        assert reopened.list_traces("p1", where_sql="trace_id = 't9'")
        reopened.close()


def test_parquet_export_streams_large_shard(tmp_path: Path) -> None:
    """Export must not round-trip every row through Python (review finding:
    fetchall + executemany ran at ~450 rows/s). 20k rows must export well
    inside the budget and keep the full §4.2 schema."""
    import time

    b = DuckDBBackend(":memory:")
    b.init_schema()
    b.write_events([_obs("p1", "t1", "seed")])
    b._con.execute(  # noqa: SLF001 — bulk fixture rows without the ingest path
        "INSERT INTO events SELECT e.* REPLACE "
        "('o' || r.range AS observation_id, 't' || (r.range % 97) AS trace_id) "
        "FROM events e, range(20000) r"
    )
    out = tmp_path / "big.parquet"
    t = time.perf_counter()
    n = b.export_events_to_parquet(
        "p1", start=_T0 - timedelta(hours=1), end=_T0 + timedelta(hours=1),
        out_path=str(out),
    )
    elapsed = time.perf_counter() - t
    b.close()
    assert n == 20001
    assert elapsed < 15.0, f"export took {elapsed:.1f}s for {n} rows"
    check = duckdb.connect(":memory:")
    got = check.execute(f"SELECT count(*) FROM read_parquet('{out}')").fetchone()
    assert got == (20001,)


# --------------------------------------------------------------------------- #
# Timestamps are stored as UTC regardless of the host time zone
# --------------------------------------------------------------------------- #

_TZ_PROBE = """
from datetime import datetime, timezone
from hfao.schema.causal import CausalEdge
from hfao.schema.events import Observation
from hfao.schema.scores import Score
from hfao.storage.duckdb_backend import DuckDBBackend

t0 = datetime(2026, 4, 1, 12, 0, 0, tzinfo=timezone.utc)
b = DuckDBBackend(":memory:")
b.init_schema()
b.write_events([Observation(project_id="p1", trace_id="t1", observation_id="o1",
    name="n", type="SPAN", start_time=t0, ingested_at=t0, event_version=1)])
b.write_scores([Score(project_id="p1", trace_id="t1", name="q", value=1.0,
    source="ANNOTATION", timestamp=t0)])
b.write_causal_edges([CausalEdge(project_id="p1", trace_id="t1",
    source_observation_id="a", target_observation_id="b", edge_type="HANDOFF",
    confidence=0.5, method="STATIC", evidence="", replay_supported=False,
    computed_at=t0)])
naive = datetime(2026, 4, 1, 12, 0)
assert b.get_trace("p1", "t1")[0].start_time.replace(tzinfo=None) == naive
assert b.get_scores("p1", "t1")[0].timestamp.replace(tzinfo=None) == naive
assert b.get_causal_edges("p1", "t1")[0].computed_at.replace(tzinfo=None) == naive
n = b.execute_readonly_sql("p1",
    "SELECT count(*) AS n FROM events WHERE start_time >= TIMESTAMP '2026-04-01 11:59:00'")
assert n == [{"n": 1}], n
print("ok")
"""


def test_duckdb_timestamps_are_utc_on_non_utc_host() -> None:
    import os
    import subprocess
    import sys

    env = {**os.environ, "TZ": "America/New_York"}
    proc = subprocess.run(
        [sys.executable, "-c", _TZ_PROBE],
        env=env, capture_output=True, text=True, timeout=120, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"


# --------------------------------------------------------------------------- #
# Cost rollup: NULL and '' fold into one sentinel group; rebuild is atomic
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("field", ["user_id", "agent_id", "model", "prompt_name"])
def test_cost_rollup_folds_null_and_empty_keys(field: str) -> None:
    b = DuckDBBackend(":memory:")
    b.init_schema()
    base = _obs("p1", "t1", "o1")
    fields = {f: getattr(base, f) for f in base.__struct_fields__}
    b.write_events(
        [
            Observation(**{**fields, "observation_id": "a", field: None}),
            Observation(**{**fields, "observation_id": "b", field: ""}),
        ]
    )
    assert b.refresh_cost_rollup() == 1
    rows = b.cost_rollup(
        "p1", date_from=_T0 - timedelta(days=1), date_to=_T0 + timedelta(days=1),
        group_by=[field],
    )
    assert rows == [
        {field: "", "total_cost_usd": 2.0, "total_tokens": 20, "call_count": 2}
    ]


def test_cost_rollup_failed_rebuild_keeps_previous_rows() -> None:
    b = DuckDBBackend(":memory:")
    b.init_schema()
    b.write_events([_obs("p1", "t1")])
    assert b.refresh_cost_rollup() == 1
    lo, hi = _T0 - timedelta(days=1), _T0 + timedelta(days=1)
    before = b.cost_rollup("p1", date_from=lo, date_to=hi, group_by=["date"])
    assert before
    b._con.execute("DROP VIEW events_current")  # noqa: SLF001 — force INSERT failure
    with pytest.raises(duckdb.Error):
        b.refresh_cost_rollup()
    assert b.cost_rollup("p1", date_from=lo, date_to=hi, group_by=["date"]) == before


# --------------------------------------------------------------------------- #
# ClickHouse purge_old (stub client, no server)
# --------------------------------------------------------------------------- #


class _StubResult:
    def __init__(self, n: int) -> None:
        self.result_rows = [(n,)]


class _StubClient:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[tuple[str, dict[str, object]]] = []

    def close(self) -> None: ...

    def query(self, sql: str, parameters: dict[str, object]) -> _StubResult:
        self.calls.append((sql, parameters))
        res = _StubResult(3)
        if "SELECT count()" not in sql:
            res.result_rows = []  # no saved costs, no unfinished purge
        return res

    def command(
        self, sql: str, parameters: dict[str, object], settings: object = None
    ) -> None:
        self.calls.append((sql, parameters))
        if self.fail:
            raise RuntimeError("mutation rejected")


def _stub_ch(client: _StubClient) -> chb.ClickHouseBackend:
    import threading

    b = object.__new__(chb.ClickHouseBackend)
    b._client = client  # noqa: SLF001
    b._connect = lambda **_: client  # type: ignore[method-assign]  # noqa: SLF001 — no server
    b._lock = threading.RLock()  # noqa: SLF001
    return b


def test_clickhouse_purge_binds_params_and_returns_counts() -> None:
    client = _StubClient()
    payload = "x' OR '1'='1"
    before = datetime(2026, 4, 1, 21, 0, 0, tzinfo=timezone(timedelta(hours=9)))
    counts = _stub_ch(client).purge_old(payload, before=before)
    assert counts == {"events": 3, "scores": 3, "causal_edges": 3}
    deletes = [c for c in client.calls if c[0].startswith("ALTER TABLE") and "DELETE" in c[0]]
    assert len(deletes) == 3
    for sql, params in client.calls:
        assert payload not in sql
        assert params["p"] == payload
        if "%(b)s" in sql:
            assert params["b"] == "2026-04-01 12:00:00.000"  # UTC instant


def test_clickhouse_purge_cutoff_is_parsed_as_utc() -> None:
    """The bound cutoff is a UTC wall-clock string; ClickHouse parses a bare
    ``toDateTime64(s, 3)`` in the server/session zone, which shifts the
    cutoff by the zone offset on a non-UTC server. The parse must pin UTC
    to match the DateTime64(3, 'UTC') columns (§4.3, §6.4)."""
    client = _StubClient()
    _stub_ch(client).purge_old("p1", before=datetime(2026, 4, 1, tzinfo=timezone.utc))
    dated = [sql for sql, _params in client.calls if "%(b)s" in sql]
    assert len(dated) == 6  # count + mark for events, count + delete for the others
    for sql in dated:
        assert sql.count("%(b)s") == sql.count("toDateTime64(%(b)s, 3, 'UTC')")


def test_clickhouse_purge_propagates_errors_to_retention(tmp_path: Path) -> None:
    from hfao.compute.retention import run_once
    from hfao.storage.control_plane import ControlPlane

    cp = ControlPlane(f"sqlite:///{tmp_path / 'cp.db'}")
    cp.init_schema()
    ws = cp.create_workspace(slug="acme", name="Acme")
    cp.create_project_with_id(
        project_id="p1", workspace_id=ws["id"], slug="p1", name="p1"
    )
    cp.upsert_retention_policy(project_id="p1", hot_days=10)
    b = _stub_ch(_StubClient(fail=True))
    with pytest.raises(RuntimeError):
        b.purge_old("p1", before=_T0)
    result = run_once(b, cp, now=_T0)
    assert "p1" not in result.per_project
    assert len(result.errors) == 1 and result.errors[0].startswith("p1:")
    cp.close()


# --------------------------------------------------------------------------- #
# Bulk upsert: §14.3 ingest throughput needs column-wise writes, not
# executemany (~100 rows/s). Pins MAP columns mixing empty and non-empty
# dicts, and last-write-wins on a primary key repeated within one batch.
# --------------------------------------------------------------------------- #


def test_bulk_write_mixed_maps_and_duplicate_keys() -> None:
    import time

    b = DuckDBBackend(":memory:")
    b.init_schema()
    rows = [
        msgspec.structs.replace(
            _obs("p1", f"t{i % 50}", f"o{i}", name=f"n{i}"),
            metadata={"k": str(i)} if i % 2 else {},
        )
        for i in range(5000)
    ]
    # Same key as o0 later in the batch: the later row must win.
    rows.append(msgspec.structs.replace(rows[0], name="replaced", event_version=2))
    started = time.perf_counter()
    b.write_events(rows)
    elapsed = time.perf_counter() - started
    assert elapsed < 10.0, f"5,001-row write took {elapsed:.1f}s"

    got = b.execute_readonly_sql("p1", "SELECT count(*) AS n FROM events_current")
    assert got[0]["n"] == 5000
    trace0 = {o.observation_id: o for o in b.get_trace("p1", "t0")}
    assert trace0["o0"].name == "replaced"
    assert trace0["o50"].metadata == {}
    assert {o.observation_id: o for o in b.get_trace("p1", "t1")}["o1"].metadata == {"k": "1"}


def test_search_returns_one_whole_trace_row_per_trace() -> None:
    """§9.2 ``search_traces -> list[TraceSummary]``: a chatty trace used to
    fill the limit with one row per matching span."""
    now = datetime(2026, 1, 15, tzinfo=timezone.utc)

    def _span(trace: str, i: int, name: str, status: Any = "ok") -> Observation:
        return Observation(
            project_id="p",
            trace_id=trace,
            observation_id=f"{trace}-{i}",
            name=name,
            type="SPAN",
            status=status,
            start_time=now + timedelta(seconds=i),
            ingested_at=now,
        )

    backend = DuckDBBackend(":memory:")
    backend.init_schema()
    try:
        backend.write_events(
            [
                *(_span("chatty", i, "needle") for i in range(10, 20)),
                _span("chatty", 20, "other", "error"),
                _span("quiet", 1, "needle"),
                _span("miss", 2, "other"),
            ]
        )
        rows = backend.search_traces_text("p", "NEEDLE", limit=2)
        listed = {r["trace_id"]: r for r in backend.list_traces("p")}
    finally:
        backend.close()
    assert [r["trace_id"] for r in rows] == ["chatty", "quiet"]
    assert rows[0]["span_count"] == 11
    assert rows[0]["has_error"] is True
    assert rows == [listed["chatty"], listed["quiet"]]


@pytest.mark.parametrize(
    "call", ["stats(input)", "input.stats()", '"STATS"(input)', "system.main.stats(input)"]
)
def test_column_statistics_do_not_cross_projects(call: str) -> None:
    """§13.5: DuckDB's stats() prints the min/max of the unfiltered table."""
    now = datetime(2026, 1, 15, tzinfo=timezone.utc)
    backend = DuckDBBackend(":memory:")
    backend.init_schema()
    try:
        backend.write_events(
            Observation(
                project_id=p,
                trace_id=p,
                observation_id=p,
                name="n",
                type="SPAN",
                start_time=now,
                ingested_at=now,
                input=f"secret of {p}",
            )
            for p in ("mine", "victim")
        )
        for sql in (
            f"SELECT {call} FROM events",
            f"SELECT 1 FROM events ORDER BY {call}",
            f"WITH x AS (SELECT {call} AS s FROM scores s2, events) SELECT * FROM x",
        ):
            with pytest.raises(PermissionError):
                backend.execute_readonly_sql("mine", sql)
        with pytest.raises(PermissionError):
            backend.list_traces("mine", where_sql=f"error({call}) IS NULL")
        assert backend.project_ids() == {"mine", "victim"}
    finally:
        backend.close()
