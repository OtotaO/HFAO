"""Regression: the portable SQL the CLI dashboard, monitor templates and
anomaly probes send through ``execute_readonly_sql`` must pass the
ClickHouse guard (SPEC §4.2 ``events_current`` semantics, §6.2, §8.4, §13.5).

``events_current`` is the canonical de-duplicated view. ClickHouse has no
such relation; the backend's scoping rewrite provides it as a CTE over the
already project-scoped, FINAL ``events`` CTE. Server-free, except for the last
test, which runs the SQL on ClickHouse when ``HFAO_TEST_CLICKHOUSE_DSN`` is set.
"""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from hfao import cli
from hfao.compute.anomaly import DEFAULT_PROBES
from hfao.compute.monitor import KeywordTemplateGenerator
from hfao.config import HFAOConfig
from hfao.schema.events import Observation
from hfao.storage import clickhouse_backend as chb
from hfao.storage.duckdb_backend import DuckDBBackend

_CH_DSN = os.environ.get("HFAO_TEST_CLICKHOUSE_DSN")


class _RecordingBackend:
    def __init__(self) -> None:
        self.sql: list[str] = []

    def execute_readonly_sql(self, project_id: str, sql: str) -> list[dict[str, Any]]:
        self.sql.append(sql)
        return []


def _portable_queries() -> list[str]:
    out = [p.sql for p in DEFAULT_PROBES]
    gen = KeywordTemplateGenerator()
    for desc in ("error rate", "total cost", "latency p95", "token usage", "count"):
        out.append(gen.generate(description=desc, window="1h").sql)
    rec = _RecordingBackend()
    cfg = HFAOConfig.from_env()
    cli._collect_stats(rec, cfg)  # type: ignore[arg-type]  # duck-typed stand-in
    cli._compute_redaction_rate(rec, cfg)  # type: ignore[arg-type]  # duck-typed stand-in
    out.extend(rec.sql)
    return out


def test_portable_sql_passes_clickhouse_guard() -> None:
    queries = _portable_queries()
    assert any("events_current" in q for q in queries)
    for sql in queries:
        chb._assert_read_only(sql)  # pyright: ignore[reportPrivateUsage]


def test_scope_defines_events_current_over_scoped_events() -> None:
    sql = "SELECT count() AS n FROM events_current"
    toks = chb._assert_read_only(sql)  # pyright: ignore[reportPrivateUsage]
    scoped = chb._scope_project(sql, toks, "p'1")  # pyright: ignore[reportPrivateUsage]
    assert "events_current AS (SELECT * FROM events)" in scoped
    # events_current must come after the scoped events CTE it reads.
    assert scoped.index("events AS (") < scoped.index("events_current AS (")
    assert "project_id = 'p\\'1'" in scoped


@pytest.mark.parametrize(
    "sql",
    [
        "WITH events_current AS (SELECT 1) SELECT * FROM events_current",
        "SELECT * FROM system.tables",
        "SELECT * FROM default.events_current",
        "DESCRIBE events_current",
    ],
)
def test_events_current_name_cannot_be_abused(sql: str) -> None:
    with pytest.raises(PermissionError):
        chb._assert_read_only(sql)  # pyright: ignore[reportPrivateUsage]


# --------------------------------------------------------------------------- #
# §8.4: monitor SQL is written once and must give the same value on both
# --------------------------------------------------------------------------- #

_P95 = "quantileExactInclusiveOrNull(0.95)"


@pytest.mark.parametrize(
    ("written", "sent"),
    [
        ("quantile_cont(duration_ms, 0.95)", f"{_P95}(duration_ms)"),
        ("QUANTILE_CONT(if(a, b, c), 0.95)", f"{_P95}(if(a, b, c))"),
        ("percentile_cont(0.95) WITHIN GROUP (ORDER BY a + 1)", f"{_P95}(a + 1)"),
        ("percentile_cont(0.95) WITHIN GROUP (ORDER BY a ASC)", f"{_P95}(a)"),
        (
            "count(*) FILTER (WHERE a = 'count(*) filter')",
            "count() FILTER (WHERE a = 'count(*) filter')",
        ),
        # Not the same thing, or not valid: left to the server to refuse.
        ("percentile_cont(0.95) WITHIN GROUP (ORDER BY a DESC)", None),
        ("percentile_cont(0.95) WITHIN GROUP (ORDER BY a, b)", None),
        ("quantile_cont(a, [0.5, 0.95])", None),
        ("quantile_cont(a, b, 0.95)", None),
        ("quantile_cont(0.95)", None),
        ("quantile_cont()", None),
        ("count(*)", None),
        ("'quantile_cont(a, 0.95)'", None),
    ],
)
def test_duckdb_aggregates_are_translated(written: str, sent: str | None) -> None:
    def query(value: str) -> str:
        return f"SELECT COALESCE({value}, 0) AS value FROM events_current"

    sql = query(written)
    out = chb._translate_aggregate(sql, chb._assert_read_only(sql))  # pyright: ignore[reportPrivateUsage]
    assert out == (None if sent is None else query(sent))


def _monitor_sql() -> dict[str, str]:
    rows = "FROM events_current WHERE start_time >= now() - INTERVAL '1 hour' AND type = 'TOOL'"
    gen = KeywordTemplateGenerator()
    out = {
        d: gen.generate(description=d, window="1h").sql
        for d in ("error rate", "total cost", "latency p95", "token usage", "count")
    }
    # As judge models write them.
    out["percentile"] = (
        f"SELECT PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY duration_ms) AS value {rows}"
    )
    out["filter"] = (
        "SELECT 100.0 * COUNT(*) FILTER (WHERE status = 'error') / NULLIF(COUNT(*), 0)"
        f" AS value {rows}"
    )
    return out


@pytest.mark.skipif(not _CH_DSN, reason="HFAO_TEST_CLICKHOUSE_DSN not set")
@pytest.mark.parametrize("count", [0, 40])
def test_monitor_sql_gives_the_same_value_on_clickhouse(count: int) -> None:
    now = datetime.now(timezone.utc)
    project = f"portable-{uuid.uuid4().hex}"
    events = [
        Observation(
            project_id=project, trace_id="t", observation_id=f"o{i}", name="x",
            type="TOOL" if i % 2 else "GENERATION", start_time=now - timedelta(minutes=5),
            duration_ms=i * 7, status="error" if i % 5 == 0 else "ok",
            ingested_at=now, event_version=1,
        )
        for i in range(count)
    ]
    duck, click = DuckDBBackend(":memory:"), chb.ClickHouseBackend(_CH_DSN or "")
    try:
        got: list[dict[str, float | None]] = []
        for backend in (duck, click):
            backend.init_schema()
            if events:
                backend.write_events(events)
            for probe in _portable_queries():
                backend.execute_readonly_sql(project, probe)
            values = {
                name: backend.execute_readonly_sql(project, sql)[0]["value"]
                for name, sql in _monitor_sql().items()
            }
            got.append({k: None if v is None else round(float(v), 6) for k, v in values.items()})
        assert got[0] == got[1]
        assert got[0]["latency p95"] == (pytest.approx(259.35) if count else 0)
    finally:
        duck.close()
        click.close()
