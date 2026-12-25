"""Regressions found by reviewing the merged §16 Q-22 / Q-26 / Q-39 work."""

from __future__ import annotations

import asyncio
import contextlib
import select
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import pytest
from hfao.ingest.auth import IngestAuth, IngestDenied
from hfao.storage.control_plane import ControlPlane


@pytest.fixture
def control(control_dsn: str) -> Iterator[ControlPlane]:
    c = ControlPlane(control_dsn)
    c.init_schema()
    yield c
    c.close()


# --------------------------------------------------------------------------- #
# Q-22, Q-26: a Postgres link that goes silent without closing
# --------------------------------------------------------------------------- #


class _Proxy:
    """TCP proxy whose links can stop forwarding while the sockets stay open."""

    def __init__(self, dsn: str) -> None:
        url = urlsplit(dsn)
        self._target = (url.hostname or "127.0.0.1", url.port or 5432)
        self._listener = socket.create_server(("127.0.0.1", 0))
        netloc = f"{url.username}:{url.password}@127.0.0.1:{self._listener.getsockname()[1]}"
        self.dsn = urlunsplit(url._replace(netloc=netloc))
        self.freeze_new = False
        self._links: list[threading.Event] = []
        self._closing = False
        threading.Thread(target=self._accept, daemon=True).start()

    def freeze(self, *, new: bool) -> None:
        """Silence the open links, and with ``new`` the later ones too."""
        self.freeze_new = new
        for frozen in self._links:
            frozen.set()

    def close(self) -> None:
        self._closing = True
        self._listener.close()

    def _accept(self) -> None:
        with contextlib.suppress(OSError):
            while True:
                client, _ = self._listener.accept()
                frozen = threading.Event()
                if self.freeze_new:
                    frozen.set()
                self._links.append(frozen)
                threading.Thread(
                    target=self._pump, args=(client, frozen), daemon=True
                ).start()

    def _pump(self, client: socket.socket, frozen: threading.Event) -> None:
        with (
            contextlib.suppress(OSError),
            client,
            socket.create_connection(self._target) as server,
        ):
            while not self._closing:
                if frozen.is_set():
                    time.sleep(0.05)
                    continue
                for ready in select.select([client, server], [], [], 0.05)[0]:
                    if frozen.is_set():
                        break
                    data = ready.recv(65536)
                    if not data:
                        return
                    (server if ready is client else client).sendall(data)


@pytest.fixture
def proxy(postgres_dsn: str) -> Iterator[_Proxy]:
    p = _Proxy(postgres_dsn)
    yield p
    p.close()


@pytest.fixture
def _short_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("psycopg")
    monkeypatch.setattr("hfao.storage._postgres.TIMEOUT_S", 1)


def _in_time(fn, limit: float = 8.0):  # noqa: ANN001, ANN202
    """``fn()``'s result, or a failure instead of a hung test run."""
    out: list[object] = []

    def run() -> None:
        try:
            out.append(fn())
        except Exception as e:  # noqa: BLE001 — handed to the caller
            out.append(e)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(limit)
    assert out, f"no answer within {limit} s"
    return out[0]


@pytest.mark.usefixtures("_short_timeout")
def test_silent_postgres_connection_is_replaced(proxy: _Proxy) -> None:
    cp = ControlPlane(proxy.dsn)
    cp.init_schema()
    proxy.freeze(new=False)
    assert _in_time(cp.list_workspaces) == []  # read
    proxy.freeze(new=False)
    ws = _in_time(lambda: cp.create_workspace(slug="w", name="W"))  # write
    assert cp.list_workspaces() == [ws]
    cp.close()


@pytest.mark.usefixtures("_short_timeout")
def test_postgres_that_never_answers_is_an_error(proxy: _Proxy) -> None:
    import psycopg

    cp = ControlPlane(proxy.dsn)
    cp.init_schema()
    proxy.freeze(new=True)
    assert isinstance(_in_time(cp.list_workspaces), psycopg.OperationalError)
    assert isinstance(_in_time(lambda: ControlPlane(proxy.dsn)), psycopg.OperationalError)


@pytest.mark.usefixtures("_short_timeout")
def test_slow_statement_does_not_lose_the_connection_early(postgres_dsn: str) -> None:
    cp = ControlPlane(postgres_dsn)
    con = cp._con  # noqa: SLF001
    con.execute("SELECT pg_sleep(0.5)")
    before = con.execute("SELECT pg_backend_pid() AS pid").fetchone()
    assert con.execute("SELECT pg_backend_pid() AS pid").fetchone() == before
    cp.close()


@pytest.mark.usefixtures("_short_timeout")
def test_ingest_answers_when_the_control_plane_goes_silent(
    proxy: _Proxy, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("hfao.ingest.auth.CACHE_TTL_S", 0.0)
    cp = ControlPlane(proxy.dsn)
    cp.init_schema()
    ws = cp.create_workspace(slug="acme", name="A")["id"]
    raw, _ = cp.issue_api_key(workspace_id=ws, role="member", name="k")
    cp.close()
    auth = IngestAuth(proxy.dsn)

    def identify() -> object:
        return _in_time(lambda: asyncio.run(auth.identify(f"Bearer {raw}")))

    first = identify()
    assert getattr(first, "workspace_slug", None) == "acme"
    proxy.freeze(new=False)
    assert identify() == first
    proxy.freeze(new=True)
    denied = identify()
    assert isinstance(denied, IngestDenied)
    assert denied.status == 503
    proxy.freeze_new = False
    time.sleep(1.1)  # the back-off after a failure
    assert identify() == first
    auth.close()


def test_ingest_lookups_do_not_queue_behind_a_stuck_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("hfao.ingest.auth._LOOKUP_TIMEOUT_S", 0.5)
    dsn = f"sqlite:///{tmp_path / 'cp.db'}"
    ControlPlane(dsn).init_schema()
    started, release = threading.Event(), threading.Event()

    def stuck(_: ControlPlane) -> list[dict[str, object]]:
        started.set()
        release.wait(20)
        return []

    monkeypatch.setattr(ControlPlane, "list_workspaces", stuck)
    auth = IngestAuth(dsn)
    holder = threading.Thread(target=lambda: asyncio.run(auth.identify(None)))
    holder.start()
    assert started.wait(5)
    waited: list[float] = []
    for _ in range(3):
        begun = time.monotonic()
        denied = _in_time(lambda: asyncio.run(auth.identify(None)))
        waited.append(time.monotonic() - begun)
        assert isinstance(denied, IngestDenied)
        assert denied.status == 503
    # Only the first one waits; the lookup is overdue for the others.
    assert waited[1] < 0.4
    assert waited[2] < 0.4
    release.set()
    holder.join()
    assert _in_time(lambda: asyncio.run(auth.identify(None))) is None
    auth.close()


# --------------------------------------------------------------------------- #
# Q-26: Postgres and SQLite answer alike
# --------------------------------------------------------------------------- #


def test_nul_in_a_lookup_matches_nothing(control: ControlPlane) -> None:
    """Postgres text cannot hold a NUL, so no stored value can equal one."""
    ws = control.create_workspace(slug="w", name="W")["id"]
    control.create_project_with_id(project_id="p", workspace_id=ws, slug="p", name="p")
    with pytest.raises(KeyError):
        control.get_project("p\0")
    assert control.get_user("p\0") is None
    assert control.get_password_hash("p\0") is None
    assert control.get_workspace_by_slug("w\0") is None
    assert control.list_datasets(project_id="p\0") == []
    assert control.get_prompt(project_id="p", name="x\0") is None
    assert control.list_subscriptions(project_id="p", match_signal_name="s\0") == []
    control.delete_subscription(project_id="p", subscription_id="s\0")


def test_postgres_refuses_to_store_nul_with_a_readable_error(postgres_dsn: str) -> None:
    """``ValueError`` is what the cockpit shows next to the form."""
    cp = ControlPlane(postgres_dsn)
    cp.init_schema()
    ws = cp.create_workspace(slug="w", name="W")["id"]
    cp.create_project_with_id(project_id="p", workspace_id=ws, slug="p", name="p")
    ds = cp.create_dataset(project_id="p", name="d")["id"]
    with pytest.raises(ValueError, match="NUL"):
        cp.add_dataset_item(project_id="p", dataset_id=ds, input="a\0b")
    with pytest.raises(ValueError, match="NUL"):  # inside a transaction
        cp.create_prompt_version(
            project_id="p", name="x", type="text", content="a\0b", created_by="t"
        )
    assert cp.list_dataset_items(project_id="p", dataset_id=ds) == []
    assert cp.list_prompts(project_id="p") == []
    cp.close()


def test_audit_target_match_is_case_sensitive(control: ControlPlane) -> None:
    ws = control.create_workspace(slug="w", name="W")["id"]
    action = "create_prompt_version"
    control.record_audit(workspace_id=ws, actor="ann", action=action, target="demo/p@v1")

    def actor(**match: str) -> str | None:
        return control.latest_audit_actor(workspace_id=ws, action=action, **match)

    assert actor(target_prefix="demo/p@") == "ann"
    assert actor(target_prefix="Demo/p@") is None
    assert actor(target_contains="/p@") == "ann"
    assert actor(target_contains="/P@") is None


# --------------------------------------------------------------------------- #
# §6.1: several processes create the SQLite control plane together
# --------------------------------------------------------------------------- #

_START = """
import sys, time
from hfao.storage.control_plane import ControlPlane
print("ready", flush=True)
for dsn in sys.stdin:
    try:
        cp = ControlPlane(dsn.strip())
        cp.init_schema()
        cp.list_workspaces()
        cp.close()
        print("ok", flush=True)
    except Exception as e:
        print(repr(e), flush=True)
"""


def test_processes_starting_together_share_a_new_sqlite_file(tmp_path: Path) -> None:
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", _START],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        for _ in range(4)
    ]
    try:
        answers: set[str] = set()
        for p in procs:
            assert p.stdout is not None
            assert p.stdout.readline() == "ready\n"
        for i in range(60):
            for p in procs:
                assert p.stdin is not None
                p.stdin.write(f"sqlite:///{tmp_path / f'{i}.db'}\n")
                p.stdin.flush()
            for p in procs:
                assert p.stdout is not None
                answers.add(p.stdout.readline())
    finally:
        for p in procs:
            p.communicate()
    assert answers == {"ok\n"}


def test_a_locked_sqlite_file_is_waited_for(tmp_path: Path) -> None:
    """Switching to WAL fails at once on a lock: SQLite skips its busy timeout."""
    import sqlite3

    path = tmp_path / "cp.db"
    holder = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
    holder.execute("CREATE TABLE t (x)")
    holder.execute("BEGIN IMMEDIATE")
    timer = threading.Timer(0.5, lambda: holder.execute("COMMIT"))
    timer.start()
    cp = ControlPlane(f"sqlite:///{path}")
    mode = cp._con.execute("PRAGMA journal_mode").fetchone()  # noqa: SLF001
    assert mode is not None
    assert mode[0] == "wal"
    cp.close()
    timer.join()
    holder.close()
