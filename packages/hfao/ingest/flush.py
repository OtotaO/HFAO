"""Storing a batch some of whose rows the backend may refuse.

SPEC §7.2, §16 Q-44. A backend rejects a whole batch over one bad row, so a
failing batch is split until only the rows that fail on their own are left. A
connection failure is not the rows' fault: they are then kept together.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from typing import TypeVar

log = logging.getLogger(__name__)

T = TypeVar("T")


def is_connection_error(exc: BaseException) -> bool:
    """Whether ``exc`` means the backend is unavailable rather than the data bad.

    Both drivers use the DB-API name ``OperationalError`` for that (lost
    connection, overload, disk or lock failure). They share no base class, and
    neither is imported here.
    """
    return isinstance(exc, OSError) or any(
        c.__name__ == "OperationalError" for c in type(exc).__mro__
    )


def store_rows(write: Callable[[list[T]], object], rows: list[T]) -> list[T]:
    """Write ``rows`` and return those that could not be stored."""
    if not rows:
        return []
    try:
        write(rows)
    except Exception as e:  # noqa: BLE001 — drivers raise anything
        log.warning("storing %d row(s) failed: %s", len(rows), e)
        return rows if is_connection_error(e) else bisect_rows(write, rows)
    return []


def bisect_rows(
    write: Callable[[list[T]], object],
    rows: list[T],
    *,
    deadline: Callable[[], float] = lambda: math.inf,
) -> list[T]:
    """Store what can be stored of ``rows``, known to fail as one batch.

    Returns the rows that fail on their own, plus everything not yet tried when
    the connection fails or the monotonic time passes ``deadline()``.
    """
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
                if time.monotonic() >= deadline():
                    raise TimeoutError("no time left to split the batch further")
                write(half)
            except Exception as e:  # noqa: BLE001 — drivers raise anything
                if is_connection_error(e):
                    log.warning("stopped splitting a failed batch: %s", e)
                    return [*failed, *half, *_flat(halves), *_flat(parts)]
                parts.append(half)
    return failed


def _flat(parts: list[list[T]]) -> list[T]:
    return [row for part in parts for row in part]


__all__ = ["bisect_rows", "is_connection_error", "store_rows"]
