"""API-key authentication for the OTLP endpoints.

SPEC §7.1, §9.3, §13.4, §16 Q-22. Keys are resolved by the MCP server's
API-key mode (``Bearer hfao_pat_…`` or ``Basic slug:key``). Until the control
plane holds a live key, requests without a PAT are accepted, so a fresh local
install needs no configuration.

Answers are cached for :data:`CACHE_TTL_S`, because the §14.3 latency budget
has no room for a control-plane round trip (and a ``last_used_at`` write) per
request. That TTL is also the longest a revoked key keeps working and the
longest ingest stays open after the first key is issued.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from starlette.concurrency import run_in_threadpool

from hfao.auth.rbac import Permission
from hfao.mcp_server.auth import (
    AuthError,
    Identity,
    authorize_project_permission,
    bind_identity,
    resolve_identity,
)
from hfao.storage.control_plane import ControlPlane

log = logging.getLogger(__name__)

CACHE_TTL_S = 5.0
# After a control-plane failure, refuse straight away for this long instead of
# queueing every request behind a connection attempt.
_FAILURE_BACKOFF_S = 1.0
# How long one lookup may keep the others waiting: a control-plane connection
# that went silent (5 s) and its replacement.
_LOOKUP_TIMEOUT_S = 6.0
_WRITER_ROLES = ("member", "admin", "owner")
_SQLITE_PREFIX = "sqlite:///"


class IngestDenied(Exception):  # noqa: N818 — an answer to the client, not a fault
    """The request must be refused with ``status``."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


class IngestAuth:
    """Decides who may write, and to which projects."""

    def __init__(self, control_plane_dsn: str) -> None:
        self._dsn = control_plane_dsn
        self._control: ControlPlane | None = None
        self._lock = threading.Lock()
        self._locked_at: float | None = None
        self._down_until = 0.0
        # Each value is (or starts with) the monotonic time it expires at.
        self._required: tuple[float, bool] = (0.0, True)
        self._identities: dict[str, tuple[float, Identity]] = {}
        self._projects: dict[tuple[str, str], float] = {}

    async def identify(self, authorization: str | None) -> Identity | None:
        """The caller, or ``None`` when ingest is open.

        Raises :class:`IngestDenied` with 401 (missing, invalid or revoked
        key), 403 (role may not write) or 503 (control plane unreachable).
        """
        header = authorization or ""
        cached = self._identities.get(header)
        if cached is not None and cached[0] > time.monotonic():
            return cached[1]
        if not _is_pat(header):
            expires, required = self._required
            if expires <= time.monotonic():
                required = await run_in_threadpool(self._lookup_required)
            if not required:
                return None
        return await run_in_threadpool(self._lookup_identity, header)

    async def denied_projects(
        self, identity: Identity | None, project_ids: set[str]
    ) -> set[str]:
        """The subset of ``project_ids`` the caller may not write to."""
        if identity is None:
            return set()
        now = time.monotonic()
        unknown = {
            p for p in project_ids if self._projects.get((identity.key_id, p), 0.0) <= now
        }
        if not unknown:
            return unknown
        return await run_in_threadpool(self._lookup_denied, identity, unknown)

    def close(self) -> None:
        with self._lock:
            self._disconnect()

    # ---- control-plane lookups (worker threads) ----

    @contextmanager
    def _lookup(self) -> Iterator[None]:
        """One lookup at a time; refuses once the current one is overdue.

        Everybody waits for the same moment, so a stalled control plane does
        not leave a queue that is answered one timeout after the other.
        """
        if not self._lock.acquire(blocking=False):
            now = time.monotonic()
            overdue_at = (self._locked_at or now) + _LOOKUP_TIMEOUT_S
            if not self._lock.acquire(timeout=max(overdue_at - now, 0.0)):
                log.error("refusing ingest: the control plane does not answer")
                raise IngestDenied(503, "control plane unreachable")
        self._locked_at = time.monotonic()
        try:
            yield
        finally:
            self._locked_at = None
            self._lock.release()

    def _lookup_required(self) -> bool:
        started = time.monotonic()
        with self._lookup():
            control = self._connect()
            try:
                required = control is not None and any(
                    key["revoked_at"] is None
                    for ws in control.list_workspaces()
                    for key in control.list_api_keys(ws["id"])
                )
            except Exception as e:  # noqa: BLE001 — any failure must fail closed
                raise self._unreachable(e) from e
        self._required = (started + CACHE_TTL_S, required)
        return required

    def _lookup_identity(self, header: str) -> Identity:
        started = time.monotonic()
        with self._lookup():
            control = self._connect()
            try:
                identity = (
                    resolve_identity(control, authorization=header)
                    if control is not None
                    else None
                )
            except Exception as e:  # noqa: BLE001 — any failure must fail closed
                raise self._unreachable(e) from e
            if identity is None:
                raise IngestDenied(
                    401, "authentication required: present a valid hfao_pat_ API key"
                )
            if identity.role not in _WRITER_ROLES:
                raise IngestDenied(403, f"role {identity.role!r} may not write telemetry")
            # Only live keys get here, so dropping expired entries bounds this.
            self._identities = {
                h: v for h, v in self._identities.items() if v[0] > started
            } | {header: (started + CACHE_TTL_S, identity)}
        return identity

    def _lookup_denied(self, identity: Identity, project_ids: set[str]) -> set[str]:
        started = time.monotonic()
        denied: set[str] = set()
        with self._lookup():
            control = self._connect()
            allowed: dict[tuple[str, str], float] = {}
            with bind_identity(identity):
                for project_id in project_ids:
                    try:
                        # NUL is the one character Postgres cannot look up.
                        if control is None or "\0" in project_id:
                            raise AuthError(project_id)
                        authorize_project_permission(
                            control, project_id, Permission.SCORE_WRITE
                        )
                    except AuthError:
                        denied.add(project_id)
                    except Exception as e:  # noqa: BLE001 — must fail closed
                        raise self._unreachable(e) from e
                    else:
                        allowed[(identity.key_id, project_id)] = started + CACHE_TTL_S
            self._projects = {
                k: expires for k, expires in self._projects.items() if expires > started
            } | allowed
        return denied

    def _connect(self) -> ControlPlane | None:
        """The open control plane; ``None`` when its SQLite file does not exist.

        No file means no key was ever issued. It is not created here: that is
        up to the process that administers the control plane.
        """
        if self._control is not None:
            return self._control
        if time.monotonic() < self._down_until:
            raise IngestDenied(503, "control plane unreachable")
        path = self._dsn.removeprefix(_SQLITE_PREFIX)
        if path != self._dsn and path != ":memory:" and not Path(path).exists():
            return None
        try:
            control = ControlPlane(self._dsn)
            self._control = control
            control.init_schema()
        except Exception as e:  # noqa: BLE001 — any failure must fail closed
            raise self._unreachable(e) from e
        return control

    def _unreachable(self, err: Exception) -> IngestDenied:
        """Drop the connection (the next request reopens it) and refuse."""
        log.error("refusing ingest: control plane unreachable: %s", err)
        self._disconnect()
        self._down_until = time.monotonic() + _FAILURE_BACKOFF_S
        return IngestDenied(503, "control plane unreachable")

    def _disconnect(self) -> None:
        control, self._control = self._control, None
        if control is not None:
            try:
                control.close()
            except Exception as e:  # noqa: BLE001 — already broken
                log.debug("closing the control plane failed: %s", e)


def _is_pat(header: str) -> bool:
    scheme, _, token = header.partition(" ")
    return scheme.lower() == "bearer" and token.strip().startswith("hfao_pat_")


__all__ = ["CACHE_TTL_S", "IngestAuth", "IngestDenied"]
