"""Regression tests: lexical mismatches between the storage SQL guard and the
engines (SPEC §6.2, §9.3, §13.5, Appendix C rule 4).

The guard in ``hfao.storage._sql_guard`` must fail closed on any lexical
form it does not model exactly as the engine does; otherwise text the
engine reads as code can hide inside what the guard thinks is a literal.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

import pytest
from hfao.schema.events import Observation
from hfao.storage import _sql_guard as guard
from hfao.storage import clickhouse_backend as chb
from hfao.storage.duckdb_backend import DuckDBBackend

Dialect = Literal["duckdb", "clickhouse"]

# -- Unicode quotes (ClickHouse lexes U+2018/2019/201C/201D as quotes) -------

_SMART = ["“'”", "‘'’", "“a'”"]


@pytest.mark.parametrize("q", _SMART)
def test_ch_readonly_rejects_unicode_quote_smuggling(q: str) -> None:
    sql = (
        f"SELECT 1 AS {q}, (SELECT groupArray(input) FROM d.events) AS leak, 2 AS “a'” FROM events"
    )
    with pytest.raises(PermissionError):
        chb._assert_read_only(sql)  # pyright: ignore[reportPrivateUsage]


def test_ch_readonly_rejects_unicode_quote_merge() -> None:
    sql = (
        "SELECT 1 AS “'”, (SELECT groupArray(x) FROM "
        "merge(currentDatabase(), char(94,111))) AS l, 2 AS “a'” FROM events"
    )
    with pytest.raises(PermissionError):
        chb._assert_read_only(sql)  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(
    "where",
    [
        "(1 AS “'”) = 1 AND (SELECT count() FROM events WHERE "
        "project_id = char(66)) > 0 AND (2 AS “a'”) = 2",
        "(1 AS ‘'’) = 1 AND (SELECT 1 FROM events) = 1 AND (2 AS ‘a'’) = 2",
        # other non-ASCII outside literals: no-break space, fullwidth quote,
        # and ASCII control characters the engines may not treat as blanks
        "name\u00a0= 'x'",
        "name = ＇x＇",
        "name = 'x'\x1cOR 1=1",
    ],
)
def test_ch_where_rejects_non_ascii_outside_literals(where: str) -> None:
    with pytest.raises(PermissionError):
        chb._assert_where_fragment(where)  # pyright: ignore[reportPrivateUsage]


def test_non_ascii_inside_literals_still_allowed() -> None:
    chb._assert_where_fragment("name = 'café “x”'")  # pyright: ignore[reportPrivateUsage]
    chb._assert_read_only("SELECT 'café' AS \"né\" FROM events")  # pyright: ignore[reportPrivateUsage]


def _duck() -> DuckDBBackend:
    now = datetime(2026, 4, 1, tzinfo=timezone.utc)

    def mk(p: str, t: str, i: str) -> Observation:
        return Observation(
            project_id=p,
            trace_id=t,
            observation_id=t + "o",
            name="n",
            type="SPAN",
            start_time=now,
            ingested_at=now,
            input=i,
        )

    b = DuckDBBackend(":memory:")
    b.init_schema()
    b.write_events([mk("A", "ta", "alpha"), mk("B", "tb", "SECRET_B")])
    return b


@pytest.mark.parametrize("q", _SMART)
def test_duckdb_rejects_unicode_quotes_outside_literals(q: str) -> None:
    b = _duck()
    with pytest.raises(PermissionError):
        b.execute_readonly_sql("A", f"SELECT 1 AS {q} FROM events")
    with pytest.raises(PermissionError):
        b.list_traces("A", where_sql=f"(1 AS {q}) = 1")


# -- DuckDB prefixed strings and digit-glued keywords -------------------------


@pytest.mark.parametrize(
    "frag",
    [
        "input = E'\\'' OR EXISTS (SELECT 1 FROM events WHERE project_id = chr(66)) /* ' */",
        "input = e'\\'' OR CAST((SELECT string_agg(input) FROM events) AS INT) = 1 /* ' */",
        "input = U&'x' OR 1=1",
        'input = u&"x" OR 1=1',
        "input = X'41'",
        "input = b'01'",
        "input = N'x'",
        "x = 1from",
        "x = 1.5from",
        "x = 1e3from",
        "x = 0x1F",
    ],
)
def test_duckdb_where_lexer_bypass_rejected(frag: str) -> None:
    with pytest.raises(PermissionError):
        _duck().list_traces("A", where_sql=frag)


def test_duckdb_readonly_rejects_estring_smuggling() -> None:
    b = _duck()
    with pytest.raises(PermissionError):
        b.execute_readonly_sql("A", "SELECT E'\\'' AS a, 1from events")


@pytest.mark.parametrize(
    "frag",
    [
        "EXISTS (SELECT 1 FROM events)",
        "input IN (SELECT input FROM events_current)",
        "(SELECT 1) = 1",
        "x = 1) UNION ALL SELECT 1 FROM events WHERE (1=1",
        "x = 1) GROUP BY trace_id HAVING (1=1",
    ],
)
def test_duckdb_where_structure_check_independent_of_lexer(frag: str) -> None:
    """Even if a lexer gap let a fragment through, the parse-tree check alone
    must refuse sub-queries and any table reference in the WHERE subtree."""
    b = _duck()
    with pytest.raises(PermissionError):
        b._assert_where_tree(frag)  # pyright: ignore[reportPrivateUsage]


def test_duckdb_where_plain_filters_still_work() -> None:
    b = _duck()
    rows = b.list_traces("A", where_sql="input = 'it''s' OR 1e3 > 1")
    assert [r["trace_id"] for r in rows] == ["ta"]
    assert b.list_traces("A", where_sql="input LIKE 'al%' AND 1_000 > 1.5") != []
    assert b.list_traces("A", where_sql="lower(input) IN ('alpha', 'beta')") != []
    assert b.list_traces("B", where_sql="input = 'alpha'") == []


def test_tokenizer_numbers() -> None:
    toks = guard.tokenize("1.5e-3 + 2E10 - 1_000", dialect="duckdb")
    assert [t.kind for t in toks] == ["num", "punct", "num", "punct", "num"]
    ch = guard.tokenize("0x1F + 0b101 + 1e5", dialect="clickhouse")
    assert [t.kind for t in ch] == ["num", "punct", "num", "punct", "num"]


# -- ClickHouse quoted function names -----------------------------------------


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT `file`('/etc/hostname') FROM events",
        "SELECT \"file\"('/etc/hostname') FROM events",
        "SELECT `joinGet`('d.j','v','k') FROM events",
        "SELECT \"dictGet\"('d','v',1) FROM events",
        "SELECT `JOINGET`('d.j','v','k') FROM events",
        "SELECT 1 FROM events WHERE x `notIn`(other)",
        "SELECT 1 FROM events WHERE x `in`(other)",
        "SELECT 1 FROM events WHERE `in`(x, other)",
        "SELECT `merge`(currentDatabase(), '^o') FROM events",
    ],
)
def test_clickhouse_guard_rejects_quoted_function_names(sql: str) -> None:
    with pytest.raises(PermissionError):
        chb._assert_read_only(sql)  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(
    "where",
    [
        "`file`('/etc/passwd') != ''",
        "\"joinGet\"('d.j','v','k') = 'x'",
        "`dictGet`('d','v',1) = 1",
    ],
)
def test_clickhouse_where_rejects_quoted_forbidden_function(where: str) -> None:
    with pytest.raises(PermissionError):
        chb._assert_where_fragment(where)  # pyright: ignore[reportPrivateUsage]


def test_clickhouse_quoted_extract_from_is_a_table_reference() -> None:
    # ClickHouse parses FROM-in-arguments only for the bare keyword form, so
    # a quoted name gets no exemption from the table-reference check.
    chb._assert_read_only("SELECT extract(name FROM 'x') FROM events")  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(PermissionError):
        chb._assert_read_only("SELECT `extract`(name FROM d.t) FROM events")  # pyright: ignore[reportPrivateUsage]


# -- Comment / blank mismatches ------------------------------------------------


@pytest.mark.parametrize("dialect", ["duckdb", "clickhouse"])
def test_line_comment_with_carriage_return_rejected(dialect: Dialect) -> None:
    # DuckDB ends ``--`` comments at CR: ``, (SELECT ...)`` would be code to
    # the engine but comment to a guard that only stops at LF.
    with pytest.raises(PermissionError):
        guard.tokenize(
            "SELECT 1 --x\r, (SELECT 1 FROM d.events)\nFROM events",
            dialect=dialect,
        )
    # A CRLF line ending is not a mismatch: both engines end the comment.
    toks = guard.tokenize("SELECT 1 -- note\r\nFROM events", dialect=dialect)
    assert [t.text for t in toks] == ["select", "1", "from", "events"]


def test_duckdb_readonly_rejects_cr_comment_smuggling() -> None:
    with pytest.raises(PermissionError):
        _duck().execute_readonly_sql("A", "SELECT 1 --x\r, getenv('HOME')\nFROM events")


@pytest.mark.parametrize("dialect", ["duckdb", "clickhouse"])
def test_vertical_tab_rejected(dialect: Dialect) -> None:
    with pytest.raises(PermissionError):
        guard.tokenize("SELECT\v1", dialect=dialect)


# -- Nested comment opener sharing its '*' with the closer ---------------------

_OVERLAP_SMUGGLE = "SELECT 1 /*/*/ ' */ */ , (SELECT secret FROM other) AS x /* ' */ FROM events"


@pytest.mark.parametrize("dialect", ["duckdb", "clickhouse"])
@pytest.mark.parametrize("sql", ["SELECT 1 /*/*/ FROM events", "SELECT 1 /* x /*/ FROM events"])
def test_overlapping_nested_comment_opener_rejected(dialect: Dialect, sql: str) -> None:
    # In ``/*/*/`` the inner ``/*`` shares its ``*`` with the ``*/``. Both
    # engines read it as a nested opener and stay inside the comment.
    with pytest.raises(PermissionError):
        guard.tokenize(sql, dialect=dialect)


def test_ch_readonly_rejects_overlapping_nested_comment_smuggling() -> None:
    with pytest.raises(PermissionError):
        chb._assert_read_only(_OVERLAP_SMUGGLE)  # pyright: ignore[reportPrivateUsage]


def test_plain_block_comments_still_allowed() -> None:
    toks = guard.tokenize("SELECT 1 /* a * / b */ /**/ /***/ FROM events", dialect="clickhouse")
    assert [t.text for t in toks] == ["select", "1", "from", "events"]
