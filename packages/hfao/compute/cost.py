"""Cost rollup engine (SPEC §8.3).

The ``cost_daily`` rollup feeds the cockpit Costs tab (PR #10) and the §9.2
``get_cost_by`` MCP tool. DuckDB needs a periodic refresh worker because the
table is rebuilt by an aggregation query (the single-binary shape doesn't run
a streaming aggregator); ClickHouse aggregates the latest event versions at
query time. Both keep the daily costs of events retention has purged (§16
Q-27).

This module is a thin façade over :meth:`StorageBackend.refresh_cost_rollup`
plus a worker loop. The aggregation SQL lives in the backend (Appendix C
rule 4 — no SQL outside ``packages/hfao/storage``).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

from hfao.compute.periodic import PeriodicWorker

if TYPE_CHECKING:
    from hfao.storage import StorageBackend


log = logging.getLogger(__name__)

DEFAULT_REFRESH_INTERVAL_SECONDS = 60


@dataclass(frozen=True)
class RefreshResult:
    """What :func:`refresh` returns. ``row_count`` is informational."""

    row_count: int
    duration_ms: float
    refreshed_at: datetime


def refresh(backend: StorageBackend) -> RefreshResult:
    """Rebuild the cost rollup once. Cross-backend safe (ClickHouse no-op)."""
    started = time.perf_counter()
    rows = backend.refresh_cost_rollup()
    duration_ms = (time.perf_counter() - started) * 1000
    log.debug("cost rollup refreshed in %.1f ms (%d rows)", duration_ms, rows)
    return RefreshResult(
        row_count=rows,
        duration_ms=duration_ms,
        refreshed_at=datetime.now(timezone.utc),
    )


class CostRollupWorker(PeriodicWorker):
    """Background thread that calls :func:`refresh` every ``interval_s``.

    Failures are logged and **do not** crash the loop — the rollup is
    best-effort, not a write path.
    """

    def __init__(
        self,
        backend: StorageBackend,
        *,
        interval_s: int = DEFAULT_REFRESH_INTERVAL_SECONDS,
    ) -> None:
        super().__init__(name="hfao-cost-rollup", interval_s=max(1, int(interval_s)))
        self._backend = backend
        self._last_result: RefreshResult | None = None

    @property
    def last_result(self) -> RefreshResult | None:
        return self._last_result

    def tick(self) -> None:
        self._last_result = refresh(self._backend)


def staleness(result: RefreshResult | None) -> timedelta | None:
    """How long ago the last refresh ran. ``None`` means never."""
    if result is None:
        return None
    return datetime.now(timezone.utc) - result.refreshed_at


__all__ = [
    "DEFAULT_REFRESH_INTERVAL_SECONDS",
    "CostRollupWorker",
    "RefreshResult",
    "refresh",
    "staleness",
]
