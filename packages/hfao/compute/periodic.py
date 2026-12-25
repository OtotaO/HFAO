"""The daemon thread every background worker runs on (SPEC §16 Q-28)."""

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING

from hfao.storage import QueryCancelledError

if TYPE_CHECKING:
    from hfao.storage.control_plane import ControlPlane

log = logging.getLogger(__name__)


class PeriodicWorker:
    """Calls :meth:`tick` at once and then every ``interval_s`` seconds.

    A tick that raises is logged and the next one still runs, so one worker's
    failure reaches neither its own schedule nor the other workers. A cancelled
    query ends the tick and is no failure: the process is stopping.
    """

    def __init__(self, *, name: str, interval_s: int) -> None:
        self._name = name
        self._interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def tick(self) -> None:
        raise NotImplementedError

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name=self._name, daemon=True)
        self._thread.start()

    def stop(self, *, timeout: float = 5.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.tick()
            except QueryCancelledError:
                log.debug("%s: tick cancelled", self._name)
            except Exception:  # noqa: BLE001 — log and keep ticking
                log.exception("%s: tick failed; will retry", self._name)
            self._stop.wait(self._interval_s)


class ProjectWorker(PeriodicWorker):
    """A :class:`PeriodicWorker` that handles one project at a time.

    ``project_id=None`` covers every project of the control plane. The list is
    read on each tick, so a new project is picked up without a restart, and a
    project that fails does not stop the ones after it.
    """

    def __init__(
        self,
        control: ControlPlane,
        *,
        project_id: str | None,
        name: str,
        interval_s: int,
    ) -> None:
        super().__init__(name=name, interval_s=interval_s)
        self._projects = control
        self._project_id = project_id

    def run_project(self, project_id: str) -> None:
        raise NotImplementedError

    def tick(self) -> None:
        one = self._project_id
        for project_id in sorted(self._projects.project_ids()) if one is None else [one]:
            if self._stop.is_set():
                return
            try:
                self.run_project(project_id)
            except QueryCancelledError:
                raise
            except Exception:  # noqa: BLE001 — the other projects still run
                log.exception("%s: project %s failed; will retry", self._name, project_id)


__all__ = ["PeriodicWorker", "ProjectWorker"]
