"""Regression tests for storage-layer defects (SPEC §6.2, §13.5, Appendix C).

Each test reproduces a confirmed defect and pins the fixed behaviour. These
are additive to the §14 / §6.7 minimum.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import duckdb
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
