"""Regression tests for the MCP / auth subsystem (beyond the §14 minimum)."""

from __future__ import annotations

import pytest
from hfao.mcp_server.where import WhereFragmentError, validate_where_fragment

# --------------------------------------------------------------------------- #
# list_traces ``where`` grammar (§9.2 / §9.3 workspace isolation)
# --------------------------------------------------------------------------- #

_REJECTED = [
    "1=0) OR (1=1",
    "1=1) /* x */ OR (1=1",
    "1=1) --",
    "(1=1",
    ")(",
    "trace_id IN (SELECT trace_id FROM main.events)",
    "CAST((SELECT input FROM main.events LIMIT 1) AS INTEGER) = 1",
    "CAST((SELECT content FROM read_text('/etc/hostname')) AS INTEGER) = 1",
    "(SELECT count(*) FROM read_blob('/etc/passwd')) > 0",
    "project_id <> ''",
    "main.events.trace_id = 'x'",
    "\"trace_id\" = 'x'",
    "`trace_id` = 'x'",
    "1=1; DROP TABLE events",
    "name = 'x\\' ) OR (1=1 OR name = ('",
    "trace_id = 'a' UNION SELECT 1",
    "status(1) = 1",
    "lower = 1",
    "",
]

_ACCEPTED = [
    "1=1",
    "status = 'error'",
    "total_tokens > 10 AND model IN ('a','b')",
    "name = 'it''s' OR NOT (duration_ms BETWEEN 1 AND 5)",
    "lower(model) LIKE 'gpt%' AND coalesce(user_id, '') <> ''",
    "start_time >= TIMESTAMP '2026-01-01 00:00:00'",
    "total_cost_usd * 2.5e3 >= .5",
]


@pytest.mark.parametrize("where", _REJECTED)
def test_where_validator_rejects_escapes(where: str) -> None:
    with pytest.raises(WhereFragmentError):
        validate_where_fragment(where)


def test_where_validator_error_is_permission_error() -> None:
    # Same exception family as the storage-layer guard.
    assert issubclass(WhereFragmentError, PermissionError)


@pytest.mark.parametrize("where", _ACCEPTED)
def test_where_validator_accepts_plain_filters(where: str) -> None:
    assert validate_where_fragment(where) == where
