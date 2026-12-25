"""Storage backend protocol.

SPEC §6.2. The StorageBackend Protocol is the boundary between the rest of
the system and concrete hot-tier backends (DuckDB, ClickHouse). No SQL is
allowed outside this package (Appendix C rule 4).
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime
from typing import Any, Protocol, runtime_checkable

from hfao.schema.causal import CausalEdge
from hfao.schema.events import Observation
from hfao.schema.scores import Score


@runtime_checkable
class StorageBackend(Protocol):
    def init_schema(self) -> None: ...

    def close(self) -> None: ...

    def write_events(self, events: Iterable[Observation]) -> int: ...

    def write_scores(self, scores: Iterable[Score]) -> int: ...

    def write_causal_edges(self, edges: Iterable[CausalEdge]) -> int: ...

    def get_trace(self, project_id: str, trace_id: str) -> list[Observation]: ...

    def list_traces(
        self,
        project_id: str,
        *,
        where_sql: str = "1=1",
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]: ...

    def search_traces_text(
        self, project_id: str, query: str, limit: int = 50
    ) -> list[dict[str, Any]]: ...


    def get_causal_edges(self, project_id: str, trace_id: str) -> list[CausalEdge]: ...

    def get_scores(self, project_id: str, trace_id: str) -> list[Score]: ...

    def project_ids(self) -> set[str]: ...

    def purge_old(self, project_id: str, *, before: datetime) -> dict[str, int]:
        """Delete rows from events / scores / causal_edges where the row's
        primary timestamp is strictly older than ``before`` (§6.4 retention).

        Returns ``{'events': N, 'scores': N, 'causal_edges': N}`` row counts.
        Project-scoped: callers loop across projects so each can have its own
        retention policy. SQL stays in the storage backend (Appendix C rule 4).
        Daily costs of the purged events stay available in :meth:`cost_rollup`.
        """
        ...

    def refresh_cost_rollup(self) -> int:
        """Bring the cost rollup up to date with the stored events.

        DuckDB rebuilds ``cost_daily`` for every date still present in hot
        events and keeps the rows of purged dates (§8.3, Q-27). A no-op on
        ClickHouse, whose :meth:`cost_rollup` aggregates the events. Returns
        the number of rollup rows (informational; callers usually ignore it).
        """
        ...

    def cost_rollup(
        self,
        project_id: str,
        *,
        date_from: datetime,
        date_to: datetime,
        group_by: list[str],
    ) -> list[dict[str, Any]]:
        """Cost per ``group_by`` key over the UTC dates in the window.

        Counts the latest version of each event once, and covers dates
        :meth:`purge_old` has removed from hot storage (Q-27).
        """
        ...

    def execute_readonly_sql(self, project_id: str, sql: str) -> list[dict[str, Any]]:
        """Read-only SQL for monitor engine and console SQL playground.

        MUST enforce project_id scoping by query rewrite. MUST reject any
        statement that is not a SELECT / WITH / SHOW / DESCRIBE.
        """
        ...


__all__ = ["StorageBackend"]
