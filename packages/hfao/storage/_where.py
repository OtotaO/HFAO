"""Validation of caller-supplied ``where_sql`` fragments (Appendix C rule 4).

``StorageBackend.list_traces(where_sql=...)`` accepts a SQL WHERE fragment
from the cockpit Traces tab and the §9.2 ``list_traces`` MCP tool. The
fragment must be a *predicate over the scoped row's columns* — nothing
else. Both backends evaluate it against a project-filtered subquery, but
that alone does NOT stop a fragment that names a table itself (a nested
query sees the unscoped table), so this check must reject every escape:
subqueries including DuckDB's SELECT-less ``TABLE`` / ``PIVOT`` /
``UNPIVOT`` / ``VALUES`` forms, bare table names, table functions that
read local files or env vars, and schema-qualified references to unscoped
tables.
"""

from __future__ import annotations

import re

_STRING_LITERAL = re.compile(r"'(?:[^']|'')*'")

_FORBIDDEN_KEYWORDS = re.compile(
    r"\b(select|from|union|intersect|except|with|join|insert|update|delete|"
    r"drop|create|alter|attach|detach|copy|export|import|truncate|install|"
    r"load|pragma|set|reset|call|describe|show|summarize|use|"
    # DuckDB SELECT-less subquery forms: ``(TABLE t)``, ``(PIVOT t ...)``,
    # ``(UNPIVOT t ...)``, ``(VALUES ...)``. ``TABLE '/x.csv'`` / ``PIVOT
    # '/x.csv'`` also trigger replacement scans that read local files.
    r"table|pivot|pivot_wider|pivot_longer|unpivot|values)\b",
    re.IGNORECASE,
)

# Functions that read files / URLs / the environment or query other tables.
# DuckDB: read_*, *_scan, glob, getenv, query/query_table, sniff_csv,
# duckdb_* metadata functions; ClickHouse: file, url, s3, remote, ...
_FORBIDDEN_FUNCTIONS = re.compile(
    r"\b(read_\w+|\w+_scan|glob|getenv|query|query_table|sniff_csv|"
    r"duckdb_\w+|pragma_\w+|current_setting|file|url|s3\w*|gcs|hdfs|"
    r"remote\w*|cluster\w*|mysql|postgresql|sqlite|jdbc|odbc|executable|"
    r"input|dictget\w*|dictionary|merge|azureblobstorage|iceberg\w*|"
    r"deltalake\w*|hudi|numbers|system)\s*\(",
    re.IGNORECASE,
)

# Bare references to storage tables / views. A predicate only needs the
# scoped row's columns (none of which share these names); naming a table
# reaches unscoped rows (``x IN events`` in ClickHouse, ``exists(TABLE
# events)`` in DuckDB).
_TABLE_NAMES = re.compile(
    r"\b(events|events_current|causal_edges|scores|cost_daily|insights|"
    r"monitors|monitor_alerts|datasets|dataset_items|experiments|"
    r"experiment_definitions|experiment_pairings|experiment_runs|"
    r"experiment_verdicts|annotation_items|annotation_queues|prompt_labels|"
    r"prompt_versions|projects|workspaces|"
    r"api_keys|audit_log|retention_policies|subscriptions)\b",
    re.IGNORECASE,
)

# ``schema.table`` / ``db.table`` references (``0.5`` and ``'a.b'`` are fine:
# literals are stripped first and the left side must be an identifier).
_QUALIFIED_NAME = re.compile(r"\b[A-Za-z_]\w*\s*\.\s*[A-Za-z_]")


def assert_where_fragment(where_sql: str) -> None:
    """Raise :class:`PermissionError` unless ``where_sql`` is a plain predicate."""
    if ";" in where_sql:
        raise PermissionError("Semicolons are not allowed in where_sql")
    if "\\" in where_sql or "$" in where_sql:
        # Backslash string escapes (ClickHouse, DuckDB E'...') and dollar-
        # quoted strings would make the literal-stripping below disagree
        # with the engine's tokenizer.
        raise PermissionError("Backslashes and '$' are not allowed in where_sql")
    # Strip string literals; drop double quotes so a quoted identifier such
    # as "getenv" is checked like the bare word.
    code = _STRING_LITERAL.sub(" _lit_ ", where_sql)
    if "'" in code:
        raise PermissionError("Unterminated string literal in where_sql")
    if "--" in code or "/*" in code:
        raise PermissionError("Comments are not allowed in where_sql")
    code = code.replace('"', " ").replace("`", " ")
    depth = 0
    for ch in code:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                break
    if depth != 0:
        raise PermissionError("Unbalanced parentheses in where_sql")
    if _FORBIDDEN_KEYWORDS.search(code):
        raise PermissionError(
            "where_sql must be a predicate over trace columns "
            "(no subqueries, statements or set operations)"
        )
    if _FORBIDDEN_FUNCTIONS.search(code):
        raise PermissionError("Table / file / environment functions are not allowed in where_sql")
    if _TABLE_NAMES.search(code):
        raise PermissionError("Table references are not allowed in where_sql")
    if _QUALIFIED_NAME.search(code):
        raise PermissionError("Qualified table references are not allowed in where_sql")


__all__ = ["assert_where_fragment"]
