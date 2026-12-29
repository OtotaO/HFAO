"""``hfao up``: a deployment shape's servers in one process (SPEC §1.3, §16 Q-25).

DuckDB lets one process own the file, so in that shape this process runs the
cockpit, OTLP ingest, the MCP server and the background workers, all on one
backend object: its lock makes each see what the others wrote. On ClickHouse
ingest and the workers are containers of their own, and this process keeps
the cockpit and the MCP server.

Ingest and MCP run under uvicorn, in a thread each. The standalone ingest
server keeps Granian (§7.1), which cannot serve from a thread of a process it
does not own except through an experimental API.
"""

from __future__ import annotations

import contextlib
import errno
import logging
import socket
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import uvicorn

from hfao.compute.worker import WorkerSet
from hfao.config import HFAOConfig, with_local_paths
from hfao.ingest.server import build_app, open_backend
from hfao.mcp_server.server import build_asgi_app
from hfao.storage.control_plane import ControlPlane
from hfao.storage.duckdb_backend import DuckDBBackend

if TYPE_CHECKING:
    from hfao.storage import StorageBackend

log = logging.getLogger(__name__)

_START_TIMEOUT_S = 15.0
# In-flight requests get this long; streaming MCP clients never finish alone.
_REQUEST_GRACE_S = 3
# Beyond that, ingest writes the spans it has accepted (IngestWriter.stop).
_STOP_TIMEOUT_S = 30.0


class ServiceError(Exception):
    """A server could not start, or stopped on its own."""


def _listen(host: str, port: int, what: str, option: str) -> list[socket.socket]:
    """Sockets bound to ``host:port``, or a :class:`ServiceError` naming ``option``."""
    bound: list[socket.socket] = []
    error: OSError | None = None
    try:
        addresses = socket.getaddrinfo(
            host or None, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE
        )
    except OSError as e:
        raise ServiceError(f"{what}: cannot resolve host {host!r}: {e}") from e
    for family, kind, proto, _, address in dict.fromkeys(addresses):
        try:
            sock = socket.socket(family, kind, proto)
        except OSError as e:  # e.g. "localhost" is also ::1, but IPv6 is off
            error = e
            continue
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if family == socket.AF_INET6:
                sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
            sock.bind(address)
        except OSError as e:
            sock.close()
            error = e
            if e.errno == errno.EADDRNOTAVAIL:
                continue
            break
        bound.append(sock)
    else:
        if bound:
            return bound
    for sock in bound:
        sock.close()
    raise ServiceError(
        f"{what} cannot listen on {host or '*'}:{port}: {error}. Stop what uses "
        f"it, or choose another port with {option}."
    )


class _Server:
    """An ASGI app on its own thread and event loop."""

    def __init__(self, name: str, app: Any, sockets: list[socket.socket]) -> None:
        self.name = name
        self._sockets = sockets
        self._server = uvicorn.Server(
            uvicorn.Config(
                app,
                lifespan="on",
                log_config=None,
                log_level="warning",
                access_log=False,
                timeout_graceful_shutdown=_REQUEST_GRACE_S,
            )
        )
        self._thread = threading.Thread(
            target=self._server.run, args=(sockets,), name=f"hfao-{name}", daemon=True
        )

    @property
    def alive(self) -> bool:
        return self._thread.is_alive()

    def start(self) -> None:
        self._thread.start()
        deadline = time.monotonic() + _START_TIMEOUT_S
        while not self._server.started:
            if not self.alive or time.monotonic() > deadline:
                raise ServiceError(f"the {self.name} server failed to start; see the log")
            time.sleep(0.01)

    def stop(self) -> None:
        self._server.should_exit = True
        if self._thread.ident is not None:
            self._thread.join(_STOP_TIMEOUT_S)
            if self.alive:
                log.error("the %s server did not stop in time", self.name)


def run_up(
    config: HFAOConfig,
    *,
    host: str,
    port: int,
    ingest_host: str,
    mcp_port: int,
    start_cockpit: Callable[[StorageBackend | None], Callable[[], None]],
    stop: threading.Event,
    on_ready: Callable[[dict[str, str]], None],
) -> None:
    """Serve until ``stop`` is set. Nothing keeps running after an error.

    ``start_cockpit`` gets the backend it must share, or ``None`` when it may
    open its own, and returns the function that stops it. ``on_ready`` gets
    the URL of each server.
    """
    config = with_local_paths(config)
    single = config.backend == "duckdb"
    # Undone in reverse order. Ingest stops after everything that queries the
    # database, so that nothing holds up the spans it still has to write, and
    # the stores close last.
    with contextlib.ExitStack() as cleanup:

        def reserve(host: str, port: int, what: str, option: str) -> list[socket.socket]:
            sockets = _listen(host, port, what, option)
            for sock in sockets:
                cleanup.callback(sock.close)
            return sockets

        urls = {"cockpit": _url(host, port)}
        for sock in _listen(host, port, "the cockpit", "--port"):
            sock.close()  # Gradio binds it itself, a moment later
        mcp_sockets = reserve(host, mcp_port, "the MCP server", "--mcp-port")
        ingest_sockets = (
            reserve(ingest_host, config.ingest_port, "OTLP ingest", "HFAO_INGEST_PORT")
            if single
            else []
        )

        try:
            backend = open_backend(config)
            cleanup.callback(backend.close)
            control = ControlPlane(config.control_plane_dsn)
            cleanup.callback(control.close)
            control.init_schema()

            servers: list[_Server] = []

            def serve(server: _Server) -> None:
                servers.append(server)
                cleanup.callback(server.stop)
                server.start()

            cancel_queries = (
                backend.cancel_queries if isinstance(backend, DuckDBBackend) else lambda: None
            )
            if single:
                urls["OTLP"] = _url(ingest_host, config.ingest_port)
                serve(_Server("ingest", build_app(config, backend), ingest_sockets))
                cleanup.callback(cancel_queries)
                workers = WorkerSet(backend, control, config, bodies_root=config.bodies_path)
                cleanup.callback(workers.stop)
                workers.start()
            serve(_Server("MCP", build_asgi_app(config, backend, control), mcp_sockets))
            urls["MCP"] = _url(host, mcp_port) + "/mcp"
            # Once the cockpit is gone, or the MCP server and the workers would
            # wait for its queries as well.
            cleanup.callback(cancel_queries)
            cleanup.callback(start_cockpit(backend if single else None))
        except ServiceError:
            raise
        except Exception as e:
            log.debug("start-up failed", exc_info=True)
            raise ServiceError(str(e) or repr(e)) from e

        on_ready(urls)
        while not stop.wait(0.5):
            for server in servers:
                if not server.alive:
                    raise ServiceError(f"the {server.name} server stopped; see the log")
        log.info("stopping")


def _url(host: str, port: int) -> str:
    if host in ("", "0.0.0.0", "::"):
        host = "localhost"
    return f"http://[{host}]:{port}" if ":" in host else f"http://{host}:{port}"


__all__ = ["ServiceError", "run_up"]
