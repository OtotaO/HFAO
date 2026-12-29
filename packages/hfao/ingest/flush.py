"""Storing a batch some of whose rows the backend may refuse.

SPEC §7.2, §16 Q-44. A backend rejects a whole batch over one bad row, so a
failing batch is split until only the rows that fail on their own are left. A
connection failure is not the rows' fault: they are then kept together.
"""

from __future__ import annotations

import logging
import math
import re
import time
from collections.abc import Callable
from typing import TypeVar

log = logging.getLogger(__name__)

T = TypeVar("T")

_PROGRESS_INTERVAL_S = 30.0

# ClickHouse reports these as a plain ``DatabaseError``. They are about the
# state of the server, so every part of the batch would be refused as well.
_SERVER_STATE_CODES = frozenset(
    {
        202,  # TOO_MANY_SIMULTANEOUS_QUERIES
        209,  # SOCKET_TIMEOUT
        210,  # NETWORK_ERROR
        236,  # ABORTED (shutting down)
        242,  # TABLE_IS_READ_ONLY
        243,  # NOT_ENOUGH_SPACE
        252,  # TOO_MANY_PARTS
        319,  # UNKNOWN_STATUS_OF_INSERT
        999,  # KEEPER_EXCEPTION
    }
)
_MEMORY_LIMIT_EXCEEDED = 241
_SERVER_CODE = re.compile(r"Code: (\d+)\. DB::")


def is_connection_error(exc: BaseException) -> bool:
    """Whether ``exc`` means the backend is unavailable rather than the data bad.

    Both drivers use the DB-API name ``OperationalError`` for that (lost
    connection, overload, disk or lock failure). They share no base class, and
    neither is imported here. ClickHouse's own overload errors are recognised by
    their code.
    """
    if isinstance(exc, OSError) or any(
        c.__name__ == "OperationalError" for c in type(exc).__mro__
    ):
        return True
    found = _SERVER_CODE.search(str(exc))
    if found is None:
        return False
    code = int(found.group(1))
    if code == _MEMORY_LIMIT_EXCEEDED:
        return "(total)" in str(exc)  # a limit per query may admit a smaller batch
    return code in _SERVER_STATE_CODES


def store_rows(
    write: Callable[[list[T]], object],
    rows: list[T],
    *,
    deadline: Callable[[], float] = lambda: math.inf,
) -> list[T]:
    """Write ``rows`` and return those that could not be stored."""
    if not rows:
        return []
    try:
        write(rows)
    except Exception as e:  # noqa: BLE001 — drivers raise anything
        log.warning("storing %d row(s) failed: %s", len(rows), e)
        if is_connection_error(e):
            return rows
        return bisect_rows(write, rows, deadline=deadline)
    return []


def bisect_rows(
    write: Callable[[list[T]], object],
    rows: list[T],
    *,
    deadline: Callable[[], float] = lambda: math.inf,
    clock: Callable[[], float] = time.monotonic,
) -> list[T]:
    """Store what can be stored of ``rows``, known to fail as one batch.

    Returns the rows that fail on their own, plus everything not yet tried when
    the connection fails or ``clock()`` passes ``deadline()``. It may take
    minutes, during which the progress is logged (§16 Q-55).
    """
    started = clock()
    next_report = started + _PROGRESS_INTERVAL_S
    stored = 0
    failed: list[T] = []
    parts = [rows]
    while parts:
        part = parts.pop()
        if len(part) == 1:
            failed.extend(part)
            continue
        mid = len(part) // 2
        halves = [part[:mid], part[mid:]]
        while halves:
            half = halves.pop(0)
            try:
                if clock() >= deadline():
                    raise TimeoutError("no time left to split the batch further")
                write(half)
                stored += len(half)
            except Exception as e:  # noqa: BLE001 — drivers raise anything
                if is_connection_error(e):
                    log.warning("stopped splitting a failed batch: %s", e)
                    return [*failed, *half, *_flat(halves), *_flat(parts)]
                parts.append(half)
            if (now := clock()) >= next_report:
                next_report = now + _PROGRESS_INTERVAL_S
                log.warning(
                    "still splitting a refused batch after %.0f s: "
                    "%d of %d row(s) stored, %d refused so far",
                    now - started,
                    stored,
                    len(rows),
                    len(failed),
                )
    return failed


def _flat(parts: list[list[T]]) -> list[T]:
    return [row for part in parts for row in part]


__all__ = ["bisect_rows", "is_connection_error", "store_rows"]
