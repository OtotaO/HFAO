"""Regression: the portable SQL the CLI dashboard, monitor templates and
anomaly probes send through ``execute_readonly_sql`` must pass the
ClickHouse guard (SPEC §4.2 ``events_current`` semantics, §6.2, §8.4, §13.5).

``events_current`` is the canonical de-duplicated view. ClickHouse has no
such relation; the backend's scoping rewrite provides it as a CTE over the
already project-scoped, FINAL ``events`` CTE. Server-free.
"""

from __future__ import annotations

from typing import Any

import pytest
from hfao import cli
from hfao.compute.anomaly import DEFAULT_PROBES
from hfao.compute.monitor import KeywordTemplateGenerator
from hfao.config import HFAOConfig
from hfao.storage import clickhouse_backend as chb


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
