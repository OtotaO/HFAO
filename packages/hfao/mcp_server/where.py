"""Allow-list validator for the ``list_traces`` ``where`` fragment (SPEC §9.2, §9.3).

The MCP ``list_traces`` tool accepts a caller-supplied SQL WHERE fragment that
the storage backend splices into ``WHERE project_id = ? AND (<fragment>)``.
A fragment that is merely "read-only" is not safe there: an unbalanced
parenthesis (``1=0) OR (1=1``) escapes the project predicate, subqueries reach
other tenants' rows, and engine table functions (``read_text``, ``read_blob``)
read server files. Workspace isolation (§9.3) therefore requires the fragment
to stay inside a tiny, explicitly allowed grammar.

This module is pure Python (no SQL is executed here; Appendix C rule 4). It
tokenises the fragment and rejects anything that is not:

- a single-quoted string literal (``''`` escapes only; backslashes are
  rejected because ClickHouse treats them as escapes) or a numeric literal;
- a column of ``events_current`` from the allow-list below (``project_id`` is
  deliberately absent: scoping is the backend's job, not the caller's);
- one of a handful of boolean / comparison keywords;
- one of three scalar functions (``lower``, ``upper``, ``coalesce``);
- parentheses, commas and the comparison / arithmetic operators.

Parenthesis depth must never drop below zero and must end at zero, which is
what keeps the fragment inside its ``AND ( ... )`` wrapper.
"""

from __future__ import annotations

import re

# Scalar columns of events_current (SPEC §4 Observation, flattened as in the
# storage DDL). project_id is intentionally excluded.
ALLOWED_COLUMNS: frozenset[str] = frozenset(
    {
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
        "prompt_tokens",
        "completion_tokens",
        "cache_read_tokens",
        "cache_creation_tokens",
        "total_tokens",
        "input_cost_usd",
        "output_cost_usd",
        "total_cost_usd",
        "agent_id",
        "agent_role",
        "handoff_target_agent_id",
        "prompt_name",
        "prompt_version",
        "prompt_label",
        "tags",
        "event_version",
        "ingested_at",
    }
)

ALLOWED_KEYWORDS: frozenset[str] = frozenset(
    {
        "and",
        "or",
        "not",
        "in",
        "like",
        "ilike",
        "is",
        "null",
        "between",
        "true",
        "false",
        "timestamp",
        "date",
    }
)

ALLOWED_FUNCTIONS: frozenset[str] = frozenset({"lower", "upper", "coalesce"})

_TOKEN_RE = re.compile(
    r"""
    (?P<ws>\s+)
  | (?P<string>'(?:[^'\\]|'')*')
  | (?P<number>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)
  | (?P<ident>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<op><>|!=|<=|>=|=|<|>|\+|-|\*|/|%)
  | (?P<lparen>\()
  | (?P<rparen>\))
  | (?P<comma>,)
    """,
    re.VERBOSE,
)


class WhereFragmentError(PermissionError):
    """Raised when a ``where`` fragment falls outside the allowed grammar."""


def validate_where_fragment(where_sql: str) -> str:
    """Return ``where_sql`` unchanged if it is inside the allowed grammar.

    Raises :class:`WhereFragmentError` (a :class:`PermissionError`) otherwise.
    """
    if "--" in where_sql or "/*" in where_sql or "*/" in where_sql:
        raise WhereFragmentError("comments are not allowed in where")
    tokens: list[tuple[str, str]] = []
    pos = 0
    while pos < len(where_sql):
        match = _TOKEN_RE.match(where_sql, pos)
        if match is None:
            raise WhereFragmentError(
                f"unsupported character in where at offset {pos}"
            )
        kind = match.lastgroup or ""
        if kind != "ws":
            tokens.append((kind, match.group()))
        pos = match.end()
    if not tokens:
        raise WhereFragmentError("where must not be empty")

    depth = 0
    for i, (kind, text) in enumerate(tokens):
        if kind == "lparen":
            depth += 1
        elif kind == "rparen":
            depth -= 1
            if depth < 0:
                raise WhereFragmentError("unbalanced parentheses in where")
        elif kind == "ident":
            word = text.lower()
            followed_by_call = i + 1 < len(tokens) and tokens[i + 1][0] == "lparen"
            if word in ALLOWED_FUNCTIONS:
                if not followed_by_call:
                    raise WhereFragmentError(f"{text!r} must be called")
            elif word in ALLOWED_KEYWORDS:
                pass
            elif word in ALLOWED_COLUMNS:
                if followed_by_call:
                    raise WhereFragmentError(f"{text!r} is not a function")
            else:
                raise WhereFragmentError(f"identifier {text!r} is not allowed in where")
    if depth != 0:
        raise WhereFragmentError("unbalanced parentheses in where")
    return where_sql


__all__ = [
    "ALLOWED_COLUMNS",
    "ALLOWED_FUNCTIONS",
    "ALLOWED_KEYWORDS",
    "WhereFragmentError",
    "validate_where_fragment",
]
