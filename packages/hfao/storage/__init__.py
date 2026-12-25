"""Storage backend protocol.

SPEC §6.2. The StorageBackend Protocol is the boundary between the rest of
the system and concrete hot-tier backends (DuckDB, ClickHouse). No SQL is
allowed outside this package (Appendix C rule 4).
"""

from __future__ import annotations

from collections.abc import Collection, Iterable
from datetime import datetime
from typing import Any, Protocol, runtime_checkable

from hfao.schema.causal import CausalEdge, Method
from hfao.schema.events import Observation
from hfao.schema.scores import Score


class QueryCancelledError(Exception):
    """The backend gave up a query because the process is stopping.

    Not a failure: whoever handles one project or probe at a time lets it
    pass, so that no further query starts.
    """


@runtime_checkable
class StorageBackend(Protocol):
    def init_schema(self) -> None: ...

    def close(self) -> None: ...

    def write_events(self, events: Iterable[Observation]) -> int: ...

    def write_scores(self, scores: Iterable[Score]) -> int: ...

    def write_causal_edges(self, edges: Iterable[CausalEdge]) -> int: ...

    def replace_causal_edges(
        self,
        project_id: str,
        trace_id: str,
        edges: Iterable[CausalEdge],
        methods: Collection[Method],
    ) -> int:
        """Make ``edges`` the trace's only edges of the given ``methods``.

        Edges of other methods are kept, so a re-run passes just the methods
        whose stage ran (§16 Q-31). Returns the number of edges written.
        Raises ``ValueError``, changing nothing, if an edge belongs to
        another project, trace or method. Atomic on DuckDB; on ClickHouse a
        reader may briefly see none of the edges.
        """
        ...

    def unattributed_failures(
        self,
        project_id: str,
        *,
        since: datetime,
        quiet_since: datetime,
        stalled_since: datetime,
        limit: int,
    ) -> dict[str, int]:
        """Recent failing traces without causal edges, newest first (§8.1, Q-28).

        Each comes with its number of spans, which tells when it has grown.

        A trace qualifies when a span started at or after ``since``, and a
        span has status ``error`` or a ``success`` score is below 0.5. It must
        be complete: nothing was stored for it after ``quiet_since``, and
        every span's parent is present. A parent that never arrives (it may
        be recorded elsewhere) stops counting after ``stalled_since``.

        Superseded span versions count too, which may name a trace whose
        latest version no longer failed; ``attribute_failure`` checks that.
        """
        ...

    def get_trace(self, project_id: str, trace_id: str) -> list[Observation]: ...

    def get_observations(
        self,
        keys: Collection[tuple[str, str, str]],
        *,
        started: Collection[datetime] | None = None,
    ) -> list[Observation]:
        """The stored observations among ``keys``, in no particular order.

        A key is ``(project_id, trace_id, observation_id)``. One query for all
        of them: the ingest plane looks up whole batches (§16 Q-23).
        ``started`` holds the start times of copies of these observations. It
        spares a backend whose storage key contains the start time from reading
        the whole table: that one may then leave out rows which such copies
        would not replace.
        """
        ...

    def list_traces(
        self,
        project_id: str,
        *,
        where_sql: str = "1=1",
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Trace summaries, newest first.

        ``where_sql`` is a predicate over spans (latest versions). It selects
        the traces with at least one matching span; each summary covers the
        whole trace (§16 Q-41).
        """
        ...

    def search_traces_text(
        self, project_id: str, query: str, limit: int = 50
    ) -> list[dict[str, Any]]: ...

    def get_causal_edges(self, project_id: str, trace_id: str) -> list[CausalEdge]: ...

    def get_scores(self, project_id: str, trace_id: str) -> list[Score]: ...

    def project_ids(self) -> set[str]:
        """Every project with stored events, registered or not."""
        ...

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

        DuckDB rebuilds ``cost_daily`` from the stored events and the saved
        costs of the purged ones (§8.3, Q-27, Q-53). A no-op on ClickHouse,
        whose :meth:`cost_rollup` aggregates the events. Returns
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

        Counts the latest version of each stored event once, plus the events
        :meth:`purge_old` has removed (Q-27). An event that arrives, or is
        delivered again, after its date was purged is added (Q-53).
        """
        ...

    def unpriced_calls(
        self, project_id: str, *, date_from: datetime, date_to: datetime
    ) -> int:
        """Model calls with tokens but no cost, by whole days as
        :meth:`cost_rollup` (§16 Q-43)."""
        ...

    def execute_readonly_sql(self, project_id: str, sql: str) -> list[dict[str, Any]]:
        """Read-only SQL for monitor engine and console SQL playground.

        MUST enforce project_id scoping by query rewrite. MUST reject any
        statement that is not a SELECT / WITH / SHOW / DESCRIBE.
        """
        ...


def edges_in_scope(
    project_id: str,
    trace_id: str,
    edges: Iterable[CausalEdge],
    methods: Collection[Method],
) -> list[CausalEdge]:
    """``edges`` as a list, checked for :meth:`~StorageBackend.replace_causal_edges`."""
    out = list(edges)
    if any(
        e.project_id != project_id or e.trace_id != trace_id or e.method not in methods
        for e in out
    ):
        raise ValueError("edges outside the replaced project, trace or methods")
    return out


__all__ = ["QueryCancelledError", "StorageBackend", "edges_in_scope"]
