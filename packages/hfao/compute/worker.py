"""The background worker set (SPEC §8.1, §8.3, §8.4, §6.4, §16 Q-28).

``hfao worker`` runs it as a process of its own on ClickHouse; with DuckDB
``hfao up`` runs it in-process, because one process owns the file (Q-25).

=================  ========  ==================================================
Worker             Every     Does
=================  ========  ==================================================
cost rollup        60 s      refreshes the daily costs
monitors           60 s      evaluates each monitor that is due
anomaly            5 min     looks for insights nobody asked for
retention          daily     purges per stored policy; first pass at start
causal attribution 60 s      explains recent failing traces
projects           60 s      registers new projects while ingest is open (Q-57)
=================  ========  ==================================================

Run one set per deployment: a second one would send every alert twice.
"""

from __future__ import annotations

import logging
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from itertools import chain, zip_longest
from pathlib import Path
from typing import TYPE_CHECKING

from hfao.compute.anomaly import (
    DEFAULT_PROBES,
    AnomalyEngine,
    AnomalyWorker,
    ReplayVerifiedScanner,
    default_detectors,
)
from hfao.compute.causal.judge import (
    Judge,
    count_requests,
    select_usable_judge,
    why_no_judge,
)
from hfao.compute.causal.pipeline import attribute_failure
from hfao.compute.cost import CostRollupWorker
from hfao.compute.monitor import MonitorEngine, MonitorWorker
from hfao.compute.periodic import PeriodicWorker
from hfao.compute.retention import RetentionWorker
from hfao.compute.routing import InsightRouter
from hfao.storage import QueryCancelledError

if TYPE_CHECKING:
    from hfao.config import HFAOConfig
    from hfao.storage import StorageBackend
    from hfao.storage.control_plane import ControlPlane

log = logging.getLogger(__name__)

CAUSAL_INTERVAL_S = 60
# "Recent": older failures are only attributed by hand (§10.2 button).
CAUSAL_LOOKBACK = timedelta(hours=24)
# A trace is still being written until nothing new was stored for this long.
CAUSAL_QUIET = timedelta(seconds=60)
# How long to wait for a parent span that has not arrived: spans are exported
# when they end, so a trace whose root is missing is usually still running.
CAUSAL_STALLED = timedelta(minutes=10)
# Traces per tick, over all projects. HFAO_AUTO_JUDGE_DAILY_LIMIT bounds what
# they may spend (Q-52).
CAUSAL_BATCH = 10
# More than a day of full batches, so that no trace is forgotten (and billed
# again) while it still counts as recent.
_TRIED_MAX = 20_000
_MAX_ATTEMPTS = 3
PROJECTS_INTERVAL_S = 60
# New projects per tick: each is a transaction on the control plane.
PROJECTS_BATCH = 500


class JudgeLimitError(RuntimeError):
    """The day's judge calls are used up."""


class JudgeBudget:
    """The requests automatic attribution may still send this UTC day (Q-52)."""

    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._day: date | None = None
        self._used = 0
        self._announced = False

    def spent(self) -> bool:
        today = datetime.now(timezone.utc).date()
        if today != self._day:
            self._day, self._used, self._announced = today, 0, False
        if self._used < self._limit:
            return False
        if not self._announced:
            self._announced = True
            log.warning(
                "automatic attribution has used its %d judge calls of %s (UTC); the "
                "judge stage is skipped until tomorrow (HFAO_AUTO_JUDGE_DAILY_LIMIT)",
                self._limit,
                today,
            )
        return True

    def spend(self) -> None:
        """Count one request that is about to be sent, or refuse it."""
        if self.spent():
            raise JudgeLimitError("the daily limit of automatic judge calls is reached")
        self._used += 1


class CausalAttributionWorker(PeriodicWorker):
    """Runs §8.1 attribution on recent failing traces that have no edges.

    A trace may yield no edges (a single span and no judge), so which ones
    were tried is remembered in memory: such a trace is tried again only when
    more of its spans have arrived, or after a restart while it is still
    recent. Storage errors are retried, up to
    three attempts; a failed judge call is not, use the cockpit's button.

    Past the day's judge limit (Q-52) a trace gets the other stages only. It
    then counts as tried like any other, so it is not judged the next day.
    """

    def __init__(
        self,
        backend: StorageBackend,
        control: ControlPlane,
        config: HFAOConfig,
        *,
        interval_s: int = CAUSAL_INTERVAL_S,
    ) -> None:
        super().__init__(name="hfao-causal", interval_s=max(1, int(interval_s)))
        self._backend = backend
        self._control = control
        self._config = config
        self._budget = JudgeBudget(config.auto_judge_daily_limit)
        # Trace -> (attempts, spans it had then).
        self._attempts: OrderedDict[tuple[str, str], tuple[int, int]] = OrderedDict()
        self._turn = 0

    def tick(self) -> None:
        projects = sorted(self._control.project_ids())
        if not projects:
            return
        # Take turns, so that a project full of failures starves no other.
        first = self._turn % len(projects)
        self._turn += CAUSAL_BATCH
        tried = Counter(project_id for project_id, _ in self._attempts)
        pending = [
            [(p, trace_id, spans) for trace_id, spans in self._pending(p, tried[p])]
            for p in projects[first:] + projects[:first]
        ]
        batch = [t for t in chain.from_iterable(zip_longest(*pending)) if t is not None]
        for project_id, trace_id, spans in batch[:CAUSAL_BATCH]:
            if self._stop.is_set():
                return
            self._attribute(project_id, trace_id, spans)

    def _pending(self, project_id: str, tried: int) -> list[tuple[str, int]]:
        now = datetime.now(timezone.utc)
        try:
            found = self._backend.unattributed_failures(
                project_id,
                since=now - CAUSAL_LOOKBACK,
                quiet_since=now - CAUSAL_QUIET,
                stalled_since=now - CAUSAL_STALLED,
                # Enough to reach past every trace already tried.
                limit=CAUSAL_BATCH + tried,
            )
        except QueryCancelledError:
            raise
        except Exception:  # noqa: BLE001 — the other projects still run
            log.exception("causal scan of project %s failed; will retry", project_id)
            return []
        return [
            (t, spans)
            for t, spans in found.items()
            if self._attempts_at((project_id, t), spans) < _MAX_ATTEMPTS
        ]

    def _attempts_at(self, key: tuple[str, str], spans: int) -> int:
        """How often the trace was tried with all of its present spans."""
        attempts, seen = self._attempts.get(key, (0, 0))
        return attempts if spans <= seen else 0

    def _attribute(self, project_id: str, trace_id: str, spans: int) -> None:
        key = (project_id, trace_id)
        self._attempts[key] = (self._attempts_at(key, spans) + 1, spans)
        self._attempts.move_to_end(key)
        if len(self._attempts) > _TRIED_MAX:
            self._attempts.popitem(last=False)
        try:
            judge = self._judge()
            result = attribute_failure(
                self._backend,
                project_id=project_id,
                trace_id=trace_id,
                config=self._config,
                judge=judge,
                skip_judge=judge is None,
            )
        except QueryCancelledError:
            raise
        except Exception:  # noqa: BLE001 — the other traces still run
            log.exception("attribution of trace %s (%s) failed", trace_id, project_id)
            return
        self._attempts[key] = (_MAX_ATTEMPTS, spans)
        log.info("attributed trace %s (%s): %d edge(s)", trace_id, project_id, len(result.edges))


    def _judge(self) -> Judge | None:
        """A judge whose requests are counted, while there are any left."""
        if self._config.auto_judge_daily_limit <= 0:
            return None
        judge = select_usable_judge(self._config)
        if judge is None or self._budget.spent():
            return None
        return count_requests(judge, self._budget.spend)


class ProjectRegistrar(PeriodicWorker):
    """Gives projects that exist only in events a control-plane row (Q-57).

    Only while ingest is open: without a live API key a client may write to any
    project id, and the workers see registered projects only. The rows go to the
    ``default`` workspace. Issuing a key ends this.
    """

    def __init__(self, backend: StorageBackend, control: ControlPlane) -> None:
        super().__init__(name="hfao-projects", interval_s=PROJECTS_INTERVAL_S)
        self._backend = backend
        self._control = control
        # Ids the control plane cannot store (NUL or excessive length in
        # Postgres). An empty id names no project.
        self._refused = {""}

    def tick(self) -> None:
        if self._control.has_live_api_key():
            return
        new = self._backend.project_ids() - self._control.project_ids() - self._refused
        for project_id in sorted(new)[:PROJECTS_BATCH]:
            if self._stop.is_set():
                return
            try:
                self._control.ensure_project(project_id)
            except Exception as e:  # noqa: BLE001 — the other projects still count
                # Raises if the control plane itself is the problem.
                self._control.project_ids()
                self._refused.add(project_id)
                log.warning("cannot register project %.100r: %s", project_id, e)
            else:
                log.info("registered project %.100r, found in events", project_id)


class WorkerSet:
    """The Q-28 workers over one backend and one control plane.

    The configured default project may have no control-plane row, because
    ingest accepts it without one. :meth:`start` registers it (in the
    ``default`` workspace, as the cockpit does), so that it is covered too.
    """

    def __init__(
        self,
        backend: StorageBackend,
        control: ControlPlane,
        config: HFAOConfig,
        *,
        bodies_root: Path | str | None = None,
    ) -> None:
        self._control = control
        self._config = config
        self._registrar = ProjectRegistrar(backend, control)
        router = InsightRouter(control)
        self._workers: list[PeriodicWorker] = [
            CostRollupWorker(backend),
            MonitorWorker(MonitorEngine(backend, control, router=router)),
            AnomalyWorker(
                AnomalyEngine(
                    backend,
                    control,
                    detectors=default_detectors(),
                    probes=list(DEFAULT_PROBES),
                    replay_scanner=ReplayVerifiedScanner(),
                    router=router,
                )
            ),
            RetentionWorker(backend, control, bodies_root=bodies_root),
            CausalAttributionWorker(backend, control, config),
            self._registrar,
        ]

    def start(self) -> None:
        self._control.ensure_project(self._config.project)
        try:
            # Before the others start: some of them do not look again for a day.
            self._registrar.tick()
        except Exception:  # noqa: BLE001 — it is repeated every minute
            log.exception("looking for projects in events failed; will retry")
        limit = self._config.auto_judge_daily_limit
        judge = select_usable_judge(self._config) if limit > 0 else None
        for worker in self._workers:
            worker.start()
        log.info(
            "background workers ready: cost rollup, monitors, anomaly, retention, "
            "causal attribution (judge: %s)",
            f"{judge.model}, at most {limit} calls a day"
            if judge is not None
            else "off, static edges only"
            if limit <= 0
            else f"none usable, static edges only: {why_no_judge(self._config)}",
        )

    def stop(self) -> None:
        """Stop every worker, waiting a few seconds for the current ticks."""
        with ThreadPoolExecutor(len(self._workers)) as pool:
            for worker in self._workers:
                pool.submit(worker.stop)


__all__ = ["CausalAttributionWorker", "WorkerSet"]
