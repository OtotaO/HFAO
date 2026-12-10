"""Regression tests for storage-layer ``where_sql`` hardening (§6.7, §9.2,
Appendix C rule 4).

``list_traces(where_sql=...)`` is reachable from the cockpit Traces tab and
the §9.2 ``list_traces`` MCP tool. The fragment must stay a predicate over
the project-scoped row: DuckDB's SELECT-less subquery forms (``TABLE``,
``PIVOT``, ``UNPIVOT``, ``VALUES``) and replacement scans on string
literals (``TABLE '/path/file.csv'``) must not let a caller read another
project's rows or local files.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from hfao.schema.events import CostBreakdown, Observation, TokenUsage
from hfao.storage._where import assert_where_fragment
from hfao.storage.duckdb_backend import DuckDBBackend


def _obs(project_id: str, trace_id: str, model: str) -> Observation:
    now = datetime(2026, 4, 1, 12, 0, 0, tzinfo=timezone.utc)
    return Observation(
        project_id=project_id,
        trace_id=trace_id,
        observation_id=f"{trace_id}-o1",
        name="s",
        type="GENERATION",
        start_time=now,
        end_time=now + timedelta(milliseconds=10),
        duration_ms=10,
        ingested_at=now,
        status="ok",
        model=model,
        usage=TokenUsage(total_tokens=1),
        cost=CostBreakdown(),
    )


@pytest.fixture
def backend(tmp_path: Path) -> DuckDBBackend:
    b = DuckDBBackend(str(tmp_path / "hfao.duckdb"))
    b.init_schema()
    b.write_events([_obs("a", "ta", "m-a"), _obs("secret", "ts", "m-secret")])
    return b


@pytest.fixture
def secret_csv(tmp_path: Path) -> Path:
    p = tmp_path / "secret.csv"
    p.write_text("col\nTOPSECRET\n")
    return p


def _bypass_fragments(csv: Path) -> list[str]:
    return [
        # cross-project oracle via SELECT-less subqueries
        "('s','m-secret') IN (PIVOT events ON project_id IN ('secret') "
        "USING max(model) GROUP BY name)",
        "('s','m-secret') IN (pivot_wider events ON project_id "
        "USING max(model) GROUP BY name)",
        "'m-secret' IN (UNPIVOT events ON model INTO NAME k VALUE v)",
        "exists(TABLE events)",
        "model IN (TABLE events_current)",
        "1 IN (VALUES (1))",
        "model IN events",
        "model IN (events)",
        # local file read via replacement scans on string literals
        f"'TOPSECRET' IN (TABLE '{csv}')",
        f"'TOPSECRET' IN (PIVOT '{csv}' ON col USING count(*))",
    ]


def test_where_fragment_rejects_selectless_subqueries(
    backend: DuckDBBackend, secret_csv: Path
) -> None:
    for frag in _bypass_fragments(secret_csv):
        with pytest.raises(PermissionError):
            backend.list_traces("a", where_sql=frag)


def test_where_fragment_validator_rejects_selectless_subqueries(
    secret_csv: Path,
) -> None:
    for frag in _bypass_fragments(secret_csv):
        with pytest.raises(PermissionError):
            assert_where_fragment(frag)


def test_where_fragment_still_accepts_plain_predicates(backend: DuckDBBackend) -> None:
    ok = [
        "status = 'error'",
        "model IN ('m-a', 'm-secret')",
        "name = 'table' OR name = 'values'",
        "total_tokens > 0.5 AND model LIKE 'm-%'",
        # columns that share a prefix with table names stay usable
        "prompt_tokens >= 0 AND prompt_name IS NULL AND prompt_version IS NULL",
        "prompt_label IS NULL OR tool_call_names IS NOT NULL",
    ]
    for frag in ok:
        assert_where_fragment(frag)
    rows = backend.list_traces("a", where_sql="model IN ('m-a', 'm-secret')")
    assert [r["trace_id"] for r in rows] == ["ta"]
