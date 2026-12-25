"""ClickHouse backend regressions checked against a stub client (no server).

- execute_readonly_sql: a user CTE must not shadow a real relation in the
  database, and a reference spelled in another case than a scoped table
  must not reach a real table of that name (SPEC §6.2, §13.5).
- list_traces: the fragment must reach ClickHouse verbatim, with no
  client-side or server-side bind processing (SPEC §6.2, §9.2, §9.3).
"""

from __future__ import annotations

import threading
from typing import Any

import pytest
from hfao.storage import clickhouse_backend as chb


class _Res:
    def __init__(self, rows: list[tuple[Any, ...]], cols: tuple[str, ...] = ()) -> None:
        self.result_rows = rows
        self.column_names = cols


class _StubClient:
    def __init__(self, tables: list[str]) -> None:
        self.tables = tables
        self.queries: list[tuple[str, dict[str, Any] | None]] = []
        self.bound: list[tuple[str, Any]] = []

    def query(
        self,
        sql: str,
        parameters: dict[str, Any] | None = None,
        settings: dict[str, Any] | None = None,
    ) -> _Res:
        from clickhouse_connect.driver.binding import bind_query

        self.queries.append((sql, parameters))
        self.bound.append(bind_query(sql, parameters))
        if "system.tables" in sql:
            return _Res([(t,) for t in self.tables])
        return _Res([])


def _backend(tables: list[str]) -> tuple[chb.ClickHouseBackend, _StubClient]:
    b = object.__new__(chb.ClickHouseBackend)
    client = _StubClient(tables)
    b._client = client  # pyright: ignore[reportPrivateUsage]
    b._lock = threading.RLock()  # pyright: ignore[reportPrivateUsage]
    return b, client


_HFAO = ["events", "scores", "causal_edges", "cost_daily_mv", ".inner_id.1234"]


@pytest.mark.parametrize(
    "sql",
    [
        "WITH other AS (SELECT * FROM other) SELECT * FROM other",
        "WITH foo AS (SELECT 1 AS x) SELECT * FROM FOO",
        "SELECT * FROM EVENTS",
    ],
)
def test_readonly_cte_or_case_cannot_reach_unscoped_tables(sql: str) -> None:
    b, client = _backend([*_HFAO, "other", "FOO", "EVENTS"])
    with pytest.raises(PermissionError):
        b.execute_readonly_sql("p1", sql)
    assert not any("other" in q or "FOO" in q for q, _ in client.queries[1:])


def test_readonly_harmless_cte_still_runs() -> None:
    b, client = _backend([*_HFAO, "other"])
    b.execute_readonly_sql("p1", "WITH t AS (SELECT trace_id FROM events) SELECT * FROM t")
    b.execute_readonly_sql("p1", "SELECT count() FROM events_current")
    assert client.queries[-1][0].startswith("WITH events AS (")


@pytest.mark.parametrize(
    "frag",
    [
        "name = '{p:String}'",
        "name LIKE '%a%' AND name = '{x:UInt8}'",
        "name LIKE '%(p)s'",
    ],
)
def test_list_traces_fragment_is_sent_verbatim(frag: str) -> None:
    b, client = _backend(_HFAO)
    b.list_traces("demo", where_sql=frag)
    final, params = client.bound[-1]
    assert "project_id = 'demo'" in final
    assert "project_id = %(p)s" not in final
    assert not params
    assert f"if(({frag}), 1, 0) AS is_hit" in final
    assert "%%" not in final


def test_list_traces_project_literal_is_escaped() -> None:
    b, client = _backend(_HFAO)
    b.list_traces("a'b\\c", where_sql="1=1")
    final, _ = client.bound[-1]
    assert "project_id = 'a\\'b\\\\c'" in final
