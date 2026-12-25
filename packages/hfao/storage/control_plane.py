"""Control plane: workspaces, projects, API keys, prompts, datasets, settings.

SPEC §6.1 (SQLite for single-binary, Postgres for Docker/K8s), §13 (auth),
§4.1 (prompt/dataset/annotation Structs), Appendix A (HFAO_CONTROL_PLANE_DSN).

SQLite is the default per §6.1. A ``postgresql://`` DSN uses psycopg 3, the
optional extra ``hfao[postgres]`` (§16 Q-26). Both run the same statements
against the same tables: timestamps are ISO-8601 text, JSON is text.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import re
import secrets
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import psycopg

from hfao.webhooks import validate_channels

_SCHEMA = """
CREATE TABLE IF NOT EXISTS workspaces (
    id           TEXT PRIMARY KEY,
    slug         TEXT NOT NULL UNIQUE,
    name         TEXT NOT NULL,
    created_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS projects (
    id           TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    slug         TEXT NOT NULL,
    name         TEXT NOT NULL,
    created_at   TEXT NOT NULL,
    UNIQUE (workspace_id, slug)
);

CREATE TABLE IF NOT EXISTS api_keys (
    id            TEXT PRIMARY KEY,
    workspace_id  TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    key_hash      TEXT NOT NULL UNIQUE,
    prefix        TEXT NOT NULL,
    role          TEXT NOT NULL CHECK (role IN ('owner','admin','member','viewer')),
    name          TEXT NOT NULL,
    created_at    TEXT NOT NULL,
    last_used_at  TEXT,
    revoked_at    TEXT
);

-- §16 Q-39 cockpit logins. A workspace that still has users cannot be deleted:
-- removing the last user would switch the cockpit login off.
CREATE TABLE IF NOT EXISTS users (
    username      TEXT PRIMARY KEY,
    workspace_id  TEXT NOT NULL REFERENCES workspaces(id),
    role          TEXT NOT NULL CHECK (role IN ('owner','admin','member','viewer')),
    password_hash TEXT NOT NULL,                       -- hfao.auth.users
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS prompt_versions (
    project_id     TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    name           TEXT NOT NULL,
    version        INTEGER NOT NULL,
    type           TEXT NOT NULL CHECK (type IN ('text','chat')),
    content        TEXT NOT NULL,
    config         TEXT NOT NULL DEFAULT '{}',
    created_at     TEXT NOT NULL,
    created_by     TEXT NOT NULL,
    commit_message TEXT,
    PRIMARY KEY (project_id, name, version)
);

CREATE TABLE IF NOT EXISTS prompt_labels (
    project_id TEXT NOT NULL,
    name       TEXT NOT NULL,
    label      TEXT NOT NULL,
    version    INTEGER NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (project_id, name, label),
    FOREIGN KEY (project_id, name, version)
        REFERENCES prompt_versions(project_id, name, version) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS datasets (
    project_id  TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    id          TEXT NOT NULL,
    name        TEXT NOT NULL,
    description TEXT,
    created_at  TEXT NOT NULL,
    PRIMARY KEY (project_id, id)
);

CREATE TABLE IF NOT EXISTS dataset_items (
    project_id            TEXT NOT NULL,
    dataset_id            TEXT NOT NULL,
    id                    TEXT NOT NULL,
    input                 TEXT NOT NULL,
    expected_output       TEXT,
    metadata              TEXT NOT NULL DEFAULT '{}',
    source_trace_id       TEXT,
    source_observation_id TEXT,
    created_at            TEXT NOT NULL,
    PRIMARY KEY (project_id, dataset_id, id),
    FOREIGN KEY (project_id, dataset_id) REFERENCES datasets(project_id, id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS audit_log (
    id          TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL,
    actor       TEXT NOT NULL,
    action      TEXT NOT NULL,
    target      TEXT NOT NULL,
    details     TEXT NOT NULL DEFAULT '{}',
    at          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS annotation_queues (
    project_id   TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    id           TEXT NOT NULL,
    name         TEXT NOT NULL,
    filter_query TEXT NOT NULL,
    score_schema TEXT NOT NULL DEFAULT '[]',   -- JSON array of score names
    created_at   TEXT NOT NULL,
    PRIMARY KEY (project_id, id)
);

CREATE TABLE IF NOT EXISTS annotation_items (
    queue_id       TEXT NOT NULL,
    trace_id       TEXT NOT NULL,
    observation_id TEXT NOT NULL DEFAULT '',   -- '' sentinel for trace-level items (§4.5)
    assigned_to    TEXT,
    status         TEXT NOT NULL DEFAULT 'pending'
                     CHECK (status IN ('pending','in_progress','completed','skipped')),
    completed_at   TEXT,
    PRIMARY KEY (queue_id, trace_id, observation_id)
);

CREATE TABLE IF NOT EXISTS monitors (
    project_id          TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    id                  TEXT NOT NULL,
    name                TEXT NOT NULL,
    nl_description      TEXT NOT NULL,
    sql_query           TEXT NOT NULL,
    threshold           DOUBLE PRECISION NOT NULL,
    operator            TEXT NOT NULL CHECK (operator IN ('gt','lt','gte','lte','eq')),
    "window"            TEXT NOT NULL,   -- reserved word in Postgres
    channels            TEXT NOT NULL DEFAULT '[]',   -- JSON list[str]
    enabled             INTEGER NOT NULL DEFAULT 1,
    created_at          TEXT NOT NULL,
    last_evaluated_at   TEXT,
    PRIMARY KEY (project_id, id)
);

CREATE TABLE IF NOT EXISTS monitor_alerts (
    id                  TEXT PRIMARY KEY,
    project_id          TEXT NOT NULL,
    monitor_id          TEXT NOT NULL,
    fired_at            TEXT NOT NULL,
    actual_value        DOUBLE PRECISION NOT NULL,
    threshold           DOUBLE PRECISION NOT NULL,
    operator            TEXT NOT NULL,
    message             TEXT NOT NULL,
    channels_notified   TEXT NOT NULL DEFAULT '[]',
    delivery_errors     TEXT NOT NULL DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS retention_policies (
    project_id    TEXT PRIMARY KEY REFERENCES projects(id) ON DELETE CASCADE,
    hot_days      INTEGER NOT NULL DEFAULT 30,
    warm_days     INTEGER NOT NULL DEFAULT 365,
    bodies_days   INTEGER NOT NULL DEFAULT 90,
    enabled       INTEGER NOT NULL DEFAULT 1,
    updated_at    TEXT NOT NULL
);

-- §16 Q-10a experiment family. Definition is immutable; Experiment is mutable
-- runtime state with an FK to the definition (mirrors §4.1 PromptVersion /
-- PromptLabel).
CREATE TABLE IF NOT EXISTS experiment_definitions (
    project_id                TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    id                        TEXT NOT NULL,
    name                      TEXT NOT NULL,
    description               TEXT,
    dataset_id                TEXT NOT NULL,
    evaluator_ids             TEXT NOT NULL,             -- JSON list[str]
    variants                  TEXT NOT NULL,             -- JSON list[Variant]
    held_constant             TEXT NOT NULL DEFAULT '{}',-- JSON dict[str,str]
    planned_runs_per_variant  INTEGER NOT NULL,
    created_by                TEXT NOT NULL,
    created_at                TEXT NOT NULL,
    PRIMARY KEY (project_id, id)
);

CREATE TABLE IF NOT EXISTS experiments (
    project_id      TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    id              TEXT NOT NULL,
    definition_id   TEXT NOT NULL,
    status          TEXT NOT NULL CHECK (status IN ('pending','running','complete','aborted')),
    created_at      TEXT NOT NULL,
    started_at      TEXT,
    finished_at     TEXT,
    PRIMARY KEY (project_id, id),
    FOREIGN KEY (project_id, definition_id)
        REFERENCES experiment_definitions(project_id, id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS experiment_pairings (
    id                  TEXT PRIMARY KEY,
    experiment_id       TEXT NOT NULL,
    dataset_item_id     TEXT NOT NULL,
    seed                BIGINT NOT NULL,
    run_ids_by_variant  TEXT NOT NULL DEFAULT '{}'    -- JSON dict[str,str]
);

CREATE TABLE IF NOT EXISTS experiment_runs (
    project_id     TEXT NOT NULL,
    experiment_id  TEXT NOT NULL,
    variant_id     TEXT NOT NULL,
    pairing_id     TEXT,
    trace_id       TEXT NOT NULL,
    seed           BIGINT NOT NULL,
    started_at     TEXT NOT NULL,
    PRIMARY KEY (project_id, experiment_id, trace_id)
);

CREATE TABLE IF NOT EXISTS experiment_verdicts (
    id                    TEXT PRIMARY KEY,
    experiment_id         TEXT NOT NULL,
    evaluator             TEXT NOT NULL,
    ranking               TEXT NOT NULL,                -- JSON list[str]
    mean_by_variant       TEXT NOT NULL,                -- JSON dict[str,float]
    ci_low_by_variant     TEXT NOT NULL,                -- JSON dict[str,float]
    ci_high_by_variant    TEXT NOT NULL,                -- JSON dict[str,float]
    n_pairings            INTEGER NOT NULL,
    paired_test           TEXT NOT NULL,
    p_value               DOUBLE PRECISION,
    computed_at           TEXT NOT NULL
);

-- §16 Q-18: append-only insight log. Engine never updates or deletes; the
-- cockpit + MCP dedup by (project_id, signal_name, kind, observed_at::date)
-- on render so multiple worker ticks within a day don't multiply.
CREATE TABLE IF NOT EXISTS insights (
    id              TEXT PRIMARY KEY,
    project_id      TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    kind            TEXT NOT NULL,
    severity        TEXT NOT NULL CHECK (severity IN ('info','notice','warning','critical')),
    signal_name     TEXT NOT NULL,
    baseline_value  DOUBLE PRECISION NOT NULL,
    current_value   DOUBLE PRECISION NOT NULL,
    observed_at     TEXT NOT NULL,
    evidence_sql    TEXT NOT NULL,
    confidence      DOUBLE PRECISION NOT NULL,
    summary         TEXT NOT NULL DEFAULT '',
    trace_id        TEXT,
    metadata        TEXT NOT NULL DEFAULT '{}'    -- JSON dict[str,str]
);

CREATE INDEX IF NOT EXISTS insights_by_project_time
    ON insights(project_id, observed_at);
CREATE INDEX IF NOT EXISTS insights_by_signal
    ON insights(project_id, signal_name, kind, observed_at);

-- §16 Q-19: rule-based subscriptions. Routing engine queries by
-- (project_id, match_kind, match_signal_name) and prunes locally. v1 has
-- no ML — see Q-19-next for the learning version.
CREATE TABLE IF NOT EXISTS subscriptions (
    id                  TEXT PRIMARY KEY,
    project_id          TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    subscriber_kind     TEXT NOT NULL CHECK (subscriber_kind IN ('role','user','agent')),
    subscriber_id       TEXT NOT NULL,
    match_kind          TEXT NOT NULL DEFAULT '*',
    match_signal_name   TEXT NOT NULL DEFAULT '*',
    match_min_severity  TEXT NOT NULL DEFAULT 'info'
                            CHECK (match_min_severity IN ('info','notice','warning','critical')),
    channels            TEXT NOT NULL DEFAULT '[]',  -- JSON list[str]
    enabled             INTEGER NOT NULL DEFAULT 1,
    created_at          TEXT NOT NULL,
    created_by          TEXT,
    UNIQUE (project_id, subscriber_kind, subscriber_id, match_kind, match_signal_name)
);

CREATE INDEX IF NOT EXISTS subscriptions_by_filter
    ON subscriptions(project_id, match_kind, match_signal_name, enabled);
"""

# Text sorts by byte value, as in SQLite, whatever the database's locale is.
_POSTGRES_SCHEMA = re.sub(r"\bTEXT\b", 'TEXT COLLATE "C"', _SCHEMA)
# Key of the advisory lock that serialises write transactions ("hfao" in ASCII).
_POSTGRES_LOCK = 0x6866616F


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:24]}"


def _like_escape(value: str) -> str:
    """Escape ``value`` for a ``LIKE ... ESCAPE '\\'`` literal match."""
    return (
        value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    )


def _use_wal(con: sqlite3.Connection) -> None:
    """Switch the file to WAL, waiting for processes that open it as well.

    SQLite reports a lock at once here, without its usual busy timeout.
    """
    deadline = time.monotonic() + 5
    while True:
        try:
            con.execute("PRAGMA journal_mode = WAL")
            return
        except sqlite3.OperationalError as e:
            if "locked" not in str(e) or time.monotonic() >= deadline:
                raise
        time.sleep(0.01)


class _PostgresConnection:
    """The part of the ``sqlite3.Connection`` API this module uses, on psycopg 3.

    Autocommit like the SQLite connection, so a failed statement never leaves
    an aborted transaction behind. A dropped connection is replaced: reads are
    retried, and a write is preceded by a probe instead of being retried,
    because a write whose connection died may already have been applied. A
    server that goes silent counts as dropped after ``_postgres.TIMEOUT_S``.
    """

    def __init__(self, dsn: str) -> None:
        try:
            import psycopg
            from psycopg.conninfo import conninfo_to_dict
            from psycopg.rows import dict_row

            from hfao.storage import _postgres
        except ImportError as exc:
            raise ImportError(
                "A postgresql:// control plane needs the psycopg driver: "
                "pip install 'hfao[postgres]'"
            ) from exc
        self._psycopg = psycopg
        self._dict_row = dict_row
        self._dsn = dsn
        self._bounded = _postgres.bounded_connection_class()
        # psycopg would wait for over two minutes. The DSN may set its own.
        self._connect_timeout = (
            conninfo_to_dict(dsn).get("connect_timeout") or _postgres.TIMEOUT_S
        )
        self._closed = False
        self._con = self._connect()

    def _connect(self) -> psycopg.Connection[dict[str, Any]]:
        # Without client_encoding, text from a SQL_ASCII database is bytes.
        # No server-side prepared statements: transaction poolers such as
        # PgBouncer hand each transaction to a different server session.
        return self._bounded.connect(
            self._dsn,
            connect_timeout=self._connect_timeout,
            autocommit=True,
            prepare_threshold=None,
            row_factory=self._dict_row,
            client_encoding="utf8",
        )

    def execute(
        self, sql: str, params: Sequence[Any] = ()
    ) -> psycopg.Cursor[dict[str, Any]]:
        params = self._without_nul(sql, params)
        query = sql.replace("%", "%%").replace("?", "%s").encode()
        status = self._con.info.transaction_status
        transaction = self._psycopg.pq.TransactionStatus
        if status in (transaction.INTRANS, transaction.INERROR):
            return self._con.execute(query, params)
        if sql.startswith("SELECT"):
            return self._read(query, params)
        self._read(b"SELECT 1", ())
        return self._con.execute(query, params)

    def _without_nul(self, sql: str, params: Sequence[Any]) -> Sequence[Any]:
        """Handle NUL, the one character SQLite stores and Postgres does not.

        A lookup gets text that equals no stored value, as SQLite would find;
        a write is refused in words the caller can show.
        """
        if not any(isinstance(p, str) and "\0" in p for p in params):
            return params
        if not sql.startswith(("SELECT", "DELETE")):
            raise ValueError(
                "text with a NUL character cannot be stored in a Postgres control plane"
            )
        absent = uuid.uuid4().hex
        return [p.replace("\0", absent) if isinstance(p, str) else p for p in params]

    def _read(
        self, query: bytes, params: Sequence[Any]
    ) -> psycopg.Cursor[dict[str, Any]]:
        try:
            return self._con.execute(query, params)
        except self._psycopg.OperationalError:
            if self._closed or not self._con.closed:
                raise
            self._con = self._connect()
            return self._con.execute(query, params)

    def executescript(self, script: str) -> None:
        self._con.execute(script.encode())

    def close(self) -> None:
        self._closed = True
        self._con.close()


class ControlPlane:
    """Control plane on SQLite (``sqlite:///``) or Postgres (``postgresql://``).

    Thread-safe via a single RLock around the connection; SQLite connections
    are not safe to share across threads without this.
    """

    def __init__(self, dsn: str = "sqlite:///:memory:") -> None:
        self._lock = threading.RLock()
        self._con: sqlite3.Connection | _PostgresConnection
        if dsn.startswith(("postgresql://", "postgres://")):
            self._con = _PostgresConnection(dsn)
            return
        if not dsn.startswith("sqlite"):
            raise ValueError(
                "Unsupported control-plane DSN; expected sqlite:///... or postgresql://..."
            )
        prefix = "sqlite:///"
        if not dsn.startswith(prefix) or not dsn[len(prefix) :]:
            raise ValueError(
                f"Malformed sqlite DSN {dsn!r}; expected sqlite:///relative/path.db, "
                "sqlite:////absolute/path.db, or sqlite:///:memory:"
            )
        path = dsn[len(prefix) :]
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._con = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._con.row_factory = sqlite3.Row
        self._con.execute("PRAGMA foreign_keys = ON")
        # LIKE as in Postgres: project "Demo" is not project "demo".
        self._con.execute("PRAGMA case_sensitive_like = ON")
        _use_wal(self._con)

    def close(self) -> None:
        with self._lock:
            self._con.close()

    def init_schema(self) -> None:
        with self._lock:
            if isinstance(self._con, sqlite3.Connection):
                self._con.executescript(_SCHEMA)
            elif not self._postgres_schema_exists():
                # Several containers may start at once, and concurrent
                # CREATE ... IF NOT EXISTS statements can still collide.
                with self._write_transaction():
                    self._con.executescript(_POSTGRES_SCHEMA)

    def _postgres_schema_exists(self) -> bool:
        names = re.findall(r"CREATE (?:TABLE|INDEX) IF NOT EXISTS (\w+)", _SCHEMA)
        row = self._con.execute(
            "SELECT bool_and(to_regclass(n) IS NOT NULL) AS present "
            "FROM unnest(?::text[]) AS n",
            (names,),
        ).fetchone()
        return row is not None and bool(row["present"])

    @contextmanager
    def _write_transaction(self) -> Iterator[None]:
        """One transaction at a time across every process, rolled back on error."""
        with self._lock:
            if isinstance(self._con, sqlite3.Connection):
                self._con.execute("BEGIN IMMEDIATE")
            else:
                self._con.execute("BEGIN")
            try:
                if not isinstance(self._con, sqlite3.Connection):
                    self._con.execute("SELECT pg_advisory_xact_lock(?)", (_POSTGRES_LOCK,))
                yield
                self._con.execute("COMMIT")
            except BaseException:
                # The first error is the one to report, not a failed rollback.
                with suppress(Exception):
                    self._con.execute("ROLLBACK")
                raise

    # ---- workspaces ----

    def create_workspace(self, *, slug: str, name: str) -> dict[str, Any]:
        wid = _new_id("ws")
        with self._lock:
            self._con.execute(
                "INSERT INTO workspaces (id, slug, name, created_at) VALUES (?, ?, ?, ?)",
                (wid, slug, name, _now()),
            )
        return self.get_workspace(wid)

    def get_workspace(self, workspace_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._con.execute(
                "SELECT * FROM workspaces WHERE id = ?", (workspace_id,)
            ).fetchone()
        if row is None:
            raise KeyError(workspace_id)
        return dict(row)

    def get_workspace_by_slug(self, slug: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._con.execute(
                "SELECT * FROM workspaces WHERE slug = ?", (slug,)
            ).fetchone()
        return dict(row) if row else None

    def ensure_default_workspace(self) -> dict[str, Any]:
        """Safe to call from several processes at once."""
        with self._write_transaction():
            return self._default_workspace()

    def _default_workspace(self) -> dict[str, Any]:
        """The ``default`` workspace, created if missing. Call in a transaction."""
        return self.get_workspace_by_slug("default") or self.create_workspace(
            slug="default", name="Default"
        )

    def list_workspaces(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._con.execute(
                "SELECT * FROM workspaces ORDER BY created_at"
            ).fetchall()
        return [dict(r) for r in rows]

    # ---- projects ----

    def create_project(
        self, *, workspace_id: str, slug: str, name: str
    ) -> dict[str, Any]:
        pid = _new_id("prj")
        with self._lock:
            self._con.execute(
                "INSERT INTO projects (id, workspace_id, slug, name, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (pid, workspace_id, slug, name, _now()),
            )
        return self.get_project(pid)

    def create_project_with_id(
        self, *, project_id: str, workspace_id: str, slug: str, name: str
    ) -> dict[str, Any]:
        """Insert a project with a caller-supplied id.

        Used by :meth:`ensure_project` when an event already references a
        project_id that the control plane has never seen — the literal id must
        be preserved so the events table and the ``projects`` row stay joined.
        """
        with self._lock:
            self._con.execute(
                "INSERT INTO projects (id, workspace_id, slug, name, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (project_id, workspace_id, slug, name, _now()),
            )
        return self.get_project(project_id)

    def ensure_project(self, project_id: str) -> None:
        """Register ``project_id`` in the ``default`` workspace unless it has a row.

        Events store the project id as a free string, so a project can hold
        traces before the control plane knows it; monitors, insights and
        datasets need the row. Safe to call from several processes at once.
        Raises ``ValueError`` if, and only if, the id itself cannot be stored.
        """
        with self._lock:
            if project_id in self.project_ids():
                return
            try:
                self._add_project(project_id)
            except Exception as e:
                # Postgres: class 22 is about the value, 54000 about its length.
                state = str(getattr(e, "sqlstate", None) or "")
                if state.startswith("22") or state == "54000":
                    raise ValueError(f"this project id cannot be stored: {e}") from e
                raise

    def _add_project(self, project_id: str) -> None:
        with self._write_transaction():
            if project_id in self.project_ids():
                return
            ws = self._default_workspace()
            taken = {p["slug"] for p in self.list_projects(ws["id"])}
            self.create_project_with_id(
                project_id=project_id,
                workspace_id=ws["id"],
                slug=project_id if project_id not in taken else _new_id("proj"),
                name=project_id,
            )

    def get_project(self, project_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._con.execute(
                "SELECT * FROM projects WHERE id = ?", (project_id,)
            ).fetchone()
        if row is None:
            raise KeyError(project_id)
        return dict(row)

    def project_ids(self) -> set[str]:
        with self._lock:
            rows = self._con.execute("SELECT id FROM projects").fetchall()
        return {str(r["id"]) for r in rows}

    def list_projects(self, workspace_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._con.execute(
                "SELECT * FROM projects WHERE workspace_id = ? ORDER BY created_at",
                (workspace_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    # ---- api keys ----

    def issue_api_key(
        self, *, workspace_id: str, role: str, name: str
    ) -> tuple[str, dict[str, Any]]:
        """Returns (raw_token, metadata). The raw token is only shown once."""
        raw = f"hfao_pat_{secrets.token_urlsafe(32)}"
        key_hash = hashlib.sha256(raw.encode()).hexdigest()
        prefix = raw[: len("hfao_pat_") + 8]
        kid = _new_id("key")
        with self._lock:
            self._con.execute(
                "INSERT INTO api_keys (id, workspace_id, key_hash, prefix, role, name, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (kid, workspace_id, key_hash, prefix, role, name, _now()),
            )
            row = self._con.execute(
                "SELECT * FROM api_keys WHERE id = ?", (kid,)
            ).fetchone()
        assert row is not None
        return raw, dict(row)

    def verify_api_key(self, raw: str) -> dict[str, Any] | None:
        key_hash = hashlib.sha256(raw.encode()).hexdigest()
        with self._lock:
            row = self._con.execute(
                "SELECT * FROM api_keys WHERE key_hash = ? AND revoked_at IS NULL",
                (key_hash,),
            ).fetchone()
            if row is None:
                return None
            self._con.execute(
                "UPDATE api_keys SET last_used_at = ? WHERE id = ?",
                (_now(), row["id"]),
            )
        return dict(row)

    def revoke_api_key(self, key_id: str) -> None:
        with self._lock:
            self._con.execute(
                "UPDATE api_keys SET revoked_at = ? WHERE id = ?",
                (_now(), key_id),
            )

    def has_live_api_key(self) -> bool:
        """Whether any key is not revoked. Until then ingest is open (Q-22)."""
        return any(
            key["revoked_at"] is None
            for ws in self.list_workspaces()
            for key in self.list_api_keys(ws["id"])
        )

    def list_api_keys(self, workspace_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._con.execute(
                "SELECT id, workspace_id, prefix, role, name, created_at, "
                "last_used_at, revoked_at FROM api_keys WHERE workspace_id = ? "
                "ORDER BY created_at",
                (workspace_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    # ---- users (§16 Q-39) ----

    def create_user(
        self, *, username: str, password_hash: str, workspace_id: str, role: str
    ) -> dict[str, Any]:
        """Insert a user. Raises ``ValueError`` if the username is taken."""
        with self._write_transaction():
            if self.get_user(username) is not None:
                raise ValueError(f"user {username!r} already exists")
            return self._insert_user(username, password_hash, workspace_id, role)

    def create_first_owner(
        self, *, username: str, password_hash: str
    ) -> dict[str, Any] | None:
        """Insert an owner of the ``default`` workspace if there is no user at all.

        Returns ``None`` when there is one. Safe to call from several processes
        at once: one of them creates the owner (§16 Q-49).
        """
        with self._write_transaction():
            if self.has_users():
                return None
            workspace_id = self._default_workspace()["id"]
            return self._insert_user(username, password_hash, workspace_id, "owner")

    def _insert_user(
        self, username: str, password_hash: str, workspace_id: str, role: str
    ) -> dict[str, Any]:
        self._con.execute(
            "INSERT INTO users (username, workspace_id, role, password_hash, "
            "created_at) VALUES (?, ?, ?, ?, ?)",
            (username, workspace_id, role, password_hash, _now()),
        )
        user = self.get_user(username)
        assert user is not None
        return user

    def get_user(self, username: str) -> dict[str, Any] | None:
        """The user's row without the password hash."""
        with self._lock:
            row = self._con.execute(
                "SELECT username, workspace_id, role, created_at FROM users "
                "WHERE username = ?",
                (username,),
            ).fetchone()
        return dict(row) if row else None

    def get_password_hash(self, username: str) -> str | None:
        with self._lock:
            row = self._con.execute(
                "SELECT password_hash FROM users WHERE username = ?", (username,)
            ).fetchone()
        return str(row["password_hash"]) if row else None

    def has_users(self) -> bool:
        """Whether the cockpit login is on: it is once one user exists."""
        with self._lock:
            row = self._con.execute("SELECT 1 FROM users LIMIT 1").fetchone()
        return row is not None

    # ---- prompts ----

    def create_prompt_version(
        self,
        *,
        project_id: str,
        name: str,
        type: str,  # noqa: A002 — matches SPEC §4.1 PromptVersion.type
        content: str,
        config: str = "{}",
        created_by: str,
        commit_message: str | None = None,
    ) -> dict[str, Any]:
        with self._write_transaction():
            row = self._con.execute(
                "SELECT COALESCE(MAX(version), 0) AS v FROM prompt_versions "
                "WHERE project_id = ? AND name = ?",
                (project_id, name),
            ).fetchone()
            assert row is not None
            version = int(row["v"]) + 1
            self._con.execute(
                "INSERT INTO prompt_versions (project_id, name, version, type, content, "
                "config, created_at, created_by, commit_message) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    project_id,
                    name,
                    version,
                    type,
                    content,
                    config,
                    _now(),
                    created_by,
                    commit_message,
                ),
            )
            return self._get_prompt_version(project_id, name, version)

    def _get_prompt_version(
        self, project_id: str, name: str, version: int
    ) -> dict[str, Any]:
        row = self._con.execute(
            "SELECT * FROM prompt_versions WHERE project_id = ? AND name = ? AND version = ?",
            (project_id, name, version),
        ).fetchone()
        if row is None:
            raise KeyError((project_id, name, version))
        return dict(row)

    def set_prompt_label(
        self, *, project_id: str, name: str, label: str, version: int
    ) -> None:
        with self._lock:
            self._con.execute(
                "INSERT INTO prompt_labels (project_id, name, label, version, updated_at) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT (project_id, name, label) DO UPDATE SET "
                "version = excluded.version, updated_at = excluded.updated_at",
                (project_id, name, label, version, _now()),
            )

    def get_prompt(
        self, *, project_id: str, name: str, label: str = "production"
    ) -> dict[str, Any] | None:
        with self._lock:
            row = self._con.execute(
                "SELECT pv.* FROM prompt_versions pv "
                "JOIN prompt_labels pl ON pl.project_id = pv.project_id "
                "  AND pl.name = pv.name AND pl.version = pv.version "
                "WHERE pv.project_id = ? AND pv.name = ? AND pl.label = ?",
                (project_id, name, label),
            ).fetchone()
        return dict(row) if row else None

    def list_prompt_versions(
        self, *, project_id: str, name: str
    ) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._con.execute(
                "SELECT * FROM prompt_versions WHERE project_id = ? AND name = ? "
                "ORDER BY version DESC",
                (project_id, name),
            ).fetchall()
        return [dict(r) for r in rows]

    def list_prompts(self, *, project_id: str) -> list[dict[str, Any]]:
        """Latest version of every prompt in a project (one row per name).

        Backs the §9.2 ``list_prompts`` MCP tool.
        """
        with self._lock:
            rows = self._con.execute(
                "SELECT pv.* FROM prompt_versions pv "
                "JOIN (SELECT name, MAX(version) AS v FROM prompt_versions "
                "      WHERE project_id = ? GROUP BY name) latest "
                "  ON latest.name = pv.name AND latest.v = pv.version "
                "WHERE pv.project_id = ? ORDER BY pv.name",
                (project_id, project_id),
            ).fetchall()
        return [dict(r) for r in rows]

    # ---- datasets (§4.1 Dataset / DatasetItem) ----

    def create_dataset(
        self, *, project_id: str, name: str, description: str | None = None
    ) -> dict[str, Any]:
        did = _new_id("ds")
        with self._lock:
            self._con.execute(
                "INSERT INTO datasets (project_id, id, name, description, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (project_id, did, name, description, _now()),
            )
        return self.get_dataset(project_id=project_id, dataset_id=did)

    def get_dataset(self, *, project_id: str, dataset_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._con.execute(
                "SELECT * FROM datasets WHERE project_id = ? AND id = ?",
                (project_id, dataset_id),
            ).fetchone()
        if row is None:
            raise KeyError((project_id, dataset_id))
        return dict(row)

    def list_datasets(self, *, project_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._con.execute(
                "SELECT * FROM datasets WHERE project_id = ? ORDER BY created_at",
                (project_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def add_dataset_item(
        self,
        *,
        project_id: str,
        dataset_id: str,
        input: str,  # noqa: A002 — matches SPEC §4.1 DatasetItem.input
        expected_output: str | None = None,
        metadata: dict[str, str] | None = None,
        source_trace_id: str | None = None,
        source_observation_id: str | None = None,
    ) -> dict[str, Any]:
        # Ensure the dataset exists (and is in this project) before adding items.
        self.get_dataset(project_id=project_id, dataset_id=dataset_id)
        item_id = _new_id("dsi")
        with self._lock:
            self._con.execute(
                "INSERT INTO dataset_items (project_id, dataset_id, id, input, "
                "expected_output, metadata, source_trace_id, source_observation_id, "
                "created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    project_id,
                    dataset_id,
                    item_id,
                    input,
                    expected_output,
                    json.dumps(metadata or {}),
                    source_trace_id,
                    source_observation_id,
                    _now(),
                ),
            )
            row = self._con.execute(
                "SELECT * FROM dataset_items WHERE project_id = ? AND dataset_id = ? "
                "AND id = ?",
                (project_id, dataset_id, item_id),
            ).fetchone()
        assert row is not None
        return dict(row)

    def list_dataset_items(
        self, *, project_id: str, dataset_id: str
    ) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._con.execute(
                "SELECT * FROM dataset_items WHERE project_id = ? AND dataset_id = ? "
                "ORDER BY created_at",
                (project_id, dataset_id),
            ).fetchall()
        return [dict(r) for r in rows]

    # ---- annotation queues (§4.1 AnnotationQueue / AnnotationItem) ----

    def create_annotation_queue(
        self,
        *,
        project_id: str,
        name: str,
        filter_query: str = "1=1",
        score_schema: list[str] | None = None,
    ) -> dict[str, Any]:
        qid = _new_id("aq")
        with self._lock:
            self._con.execute(
                "INSERT INTO annotation_queues (project_id, id, name, filter_query, "
                "score_schema, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    project_id,
                    qid,
                    name,
                    filter_query,
                    json.dumps(score_schema or []),
                    _now(),
                ),
            )
        return self.get_annotation_queue(project_id=project_id, queue_id=qid)

    def get_annotation_queue(
        self, *, project_id: str, queue_id: str
    ) -> dict[str, Any]:
        with self._lock:
            row = self._con.execute(
                "SELECT * FROM annotation_queues WHERE project_id = ? AND id = ?",
                (project_id, queue_id),
            ).fetchone()
        if row is None:
            raise KeyError((project_id, queue_id))
        return dict(row)

    def list_annotation_queues(self, *, project_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._con.execute(
                "SELECT * FROM annotation_queues WHERE project_id = ? ORDER BY created_at",
                (project_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def enqueue_annotation_item(
        self,
        *,
        queue_id: str,
        trace_id: str,
        observation_id: str | None = None,
        assigned_to: str | None = None,
        status: str = "pending",
    ) -> dict[str, Any]:
        obs = observation_id or ""
        with self._lock:
            self._con.execute(
                "INSERT INTO annotation_items (queue_id, trace_id, observation_id, "
                "assigned_to, status) VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT (queue_id, trace_id, observation_id) DO UPDATE SET "
                "assigned_to = excluded.assigned_to, status = excluded.status",
                (queue_id, trace_id, obs, assigned_to, status),
            )
            row = self._con.execute(
                "SELECT * FROM annotation_items WHERE queue_id = ? AND trace_id = ? "
                "AND observation_id = ?",
                (queue_id, trace_id, obs),
            ).fetchone()
        assert row is not None
        return dict(row)

    def list_annotation_items(
        self, *, queue_id: str, status: str | None = None
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM annotation_items WHERE queue_id = ?"
        params: list[str] = [queue_id]
        if status is not None:
            sql += " AND status = ?"
            params.append(status)
        sql += " ORDER BY trace_id, observation_id"
        with self._lock:
            rows = self._con.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def set_annotation_item_status(
        self,
        *,
        queue_id: str,
        trace_id: str,
        observation_id: str | None,
        status: str,
        completed_at: str | None = None,
    ) -> None:
        with self._lock:
            self._con.execute(
                "UPDATE annotation_items SET status = ?, completed_at = ? "
                "WHERE queue_id = ? AND trace_id = ? AND observation_id = ?",
                (status, completed_at, queue_id, trace_id, observation_id or ""),
            )

    # ---- monitors (§8.4 Monitor / Alert) ----

    def create_monitor(
        self,
        *,
        project_id: str,
        name: str,
        nl_description: str,
        sql_query: str,
        threshold: float,
        operator: str,
        window: str,
        channels: list[str] | None = None,
        enabled: bool = True,
    ) -> dict[str, Any]:
        if operator not in ("gt", "lt", "gte", "lte", "eq"):
            raise ValueError(f"invalid operator: {operator!r}")
        validate_channels(channels or [])
        mid = _new_id("mon")
        with self._lock:
            self._con.execute(
                "INSERT INTO monitors (project_id, id, name, nl_description, "
                "sql_query, threshold, operator, \"window\", channels, enabled, "
                "created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    project_id,
                    mid,
                    name,
                    nl_description,
                    sql_query,
                    float(threshold),
                    operator,
                    window,
                    json.dumps(channels or []),
                    1 if enabled else 0,
                    _now(),
                ),
            )
        return self.get_monitor(project_id=project_id, monitor_id=mid)

    def get_monitor(
        self, *, project_id: str, monitor_id: str
    ) -> dict[str, Any]:
        with self._lock:
            row = self._con.execute(
                "SELECT * FROM monitors WHERE project_id = ? AND id = ?",
                (project_id, monitor_id),
            ).fetchone()
        if row is None:
            raise KeyError((project_id, monitor_id))
        return dict(row)

    def list_monitors(
        self, *, project_id: str, only_enabled: bool = False
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM monitors WHERE project_id = ?"
        params: list[Any] = [project_id]
        if only_enabled:
            sql += " AND enabled = 1"
        sql += " ORDER BY created_at"
        with self._lock:
            rows = self._con.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def set_monitor_enabled(
        self, *, project_id: str, monitor_id: str, enabled: bool
    ) -> None:
        with self._lock:
            self._con.execute(
                "UPDATE monitors SET enabled = ? WHERE project_id = ? AND id = ?",
                (1 if enabled else 0, project_id, monitor_id),
            )

    def mark_monitor_evaluated(
        self, *, project_id: str, monitor_id: str, at: str | None = None
    ) -> None:
        with self._lock:
            self._con.execute(
                "UPDATE monitors SET last_evaluated_at = ? "
                "WHERE project_id = ? AND id = ?",
                (at or _now(), project_id, monitor_id),
            )

    def record_alert(
        self,
        *,
        project_id: str,
        monitor_id: str,
        fired_at: str,
        actual_value: float,
        threshold: float,
        operator: str,
        message: str,
        channels_notified: list[str] | None = None,
        delivery_errors: list[str] | None = None,
    ) -> dict[str, Any]:
        aid = _new_id("alrt")
        with self._lock:
            self._con.execute(
                "INSERT INTO monitor_alerts (id, project_id, monitor_id, fired_at, "
                "actual_value, threshold, operator, message, channels_notified, "
                "delivery_errors) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    aid,
                    project_id,
                    monitor_id,
                    fired_at,
                    float(actual_value),
                    float(threshold),
                    operator,
                    message,
                    json.dumps(channels_notified or []),
                    json.dumps(delivery_errors or []),
                ),
            )
            row = self._con.execute(
                "SELECT * FROM monitor_alerts WHERE id = ?", (aid,)
            ).fetchone()
        assert row is not None
        return dict(row)

    def update_alert_delivery(
        self, alert_id: str, *, channels_notified: list[str], delivery_errors: list[str]
    ) -> dict[str, Any]:
        """Replace the delivery outcome of a recorded alert."""
        with self._lock:
            self._con.execute(
                "UPDATE monitor_alerts SET channels_notified = ?, delivery_errors = ? "
                "WHERE id = ?",
                (json.dumps(channels_notified), json.dumps(delivery_errors), alert_id),
            )
            row = self._con.execute(
                "SELECT * FROM monitor_alerts WHERE id = ?", (alert_id,)
            ).fetchone()
        if row is None:
            raise KeyError(alert_id)
        return dict(row)

    def swap_alert_delivery(
        self,
        alert_id: str,
        *,
        was: list[str],
        channels_notified: list[str],
        delivery_errors: list[str],
    ) -> bool:
        """:meth:`update_alert_delivery`, unless the errors are no longer ``was``.

        Of several processes that try the same step only one gets ``True``.
        """
        with self._lock:
            cur = self._con.execute(
                "UPDATE monitor_alerts SET channels_notified = ?, delivery_errors = ? "
                "WHERE id = ? AND delivery_errors = ?",
                (
                    json.dumps(channels_notified),
                    json.dumps(delivery_errors),
                    alert_id,
                    json.dumps(was),
                ),
            )
        return cur.rowcount == 1

    def get_alert(self, alert_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._con.execute(
                "SELECT * FROM monitor_alerts WHERE id = ?", (alert_id,)
            ).fetchone()
        return None if row is None else dict(row)

    def list_undelivered_alerts(
        self, *, since: datetime, project_id: str | None = None
    ) -> list[dict[str, Any]]:
        """Alerts fired after ``since`` (UTC) with delivery errors, oldest first.

        Each comes with its monitor's ``monitor_name``, ``window`` and
        ``nl_description``.
        """
        sql = (
            'SELECT a.*, m.name AS monitor_name, m."window", m.nl_description '
            "FROM monitor_alerts a "
            "JOIN monitors m ON m.project_id = a.project_id AND m.id = a.monitor_id "
            "WHERE a.fired_at > ? AND a.delivery_errors <> '[]'"
        )
        params = [since.isoformat()]
        if project_id is not None:
            sql += " AND a.project_id = ?"
            params.append(project_id)
        with self._lock:
            rows = self._con.execute(sql + " ORDER BY a.fired_at", params).fetchall()
        return [dict(r) for r in rows]

    def list_alerts(
        self, *, project_id: str, monitor_id: str | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM monitor_alerts WHERE project_id = ?"
        params: list[Any] = [project_id]
        if monitor_id is not None:
            sql += " AND monitor_id = ?"
            params.append(monitor_id)
        sql += " ORDER BY fired_at DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._con.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    # ---- retention policies (§6.4) ----

    def upsert_retention_policy(
        self,
        *,
        project_id: str,
        hot_days: int = 30,
        warm_days: int = 365,
        bodies_days: int = 90,
        enabled: bool = True,
    ) -> dict[str, Any]:
        """Create or update the retention policy for a project.

        Raises ``KeyError`` if ``project_id`` is not a known project.
        """
        if min(hot_days, warm_days, bodies_days) < 0:
            raise ValueError("retention day-counts must be ≥ 0 (0 disables that tier)")
        with self._lock:
            known = self._con.execute(
                "SELECT 1 FROM projects WHERE id = ?", (project_id,)
            ).fetchone()
            if known is None:
                raise KeyError(f"unknown project {project_id!r}")
            self._con.execute(
                "INSERT INTO retention_policies (project_id, hot_days, warm_days, "
                "bodies_days, enabled, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?) "
                "ON CONFLICT (project_id) DO UPDATE SET "
                "hot_days = excluded.hot_days, "
                "warm_days = excluded.warm_days, "
                "bodies_days = excluded.bodies_days, "
                "enabled = excluded.enabled, "
                "updated_at = excluded.updated_at",
                (
                    project_id,
                    int(hot_days),
                    int(warm_days),
                    int(bodies_days),
                    1 if enabled else 0,
                    _now(),
                ),
            )
        return self.get_retention_policy(project_id=project_id)

    def get_retention_policy(self, *, project_id: str) -> dict[str, Any]:
        """Get the retention policy for a project.

        Read-only: on a miss this returns the §6.4 defaults **without
        persisting them** (``updated_at`` is ``None``). The retention worker
        skips projects with no stored policy, so a read must never create
        one — that would schedule deletion as a side effect of looking.
        """
        with self._lock:
            row = self._con.execute(
                "SELECT * FROM retention_policies WHERE project_id = ?",
                (project_id,),
            ).fetchone()
        if row is None:
            return {
                "project_id": project_id,
                "hot_days": 30,
                "warm_days": 365,
                "bodies_days": 90,
                "enabled": 1,
                "updated_at": None,
            }
        return dict(row)

    def list_retention_policies(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._con.execute(
                "SELECT * FROM retention_policies ORDER BY project_id"
            ).fetchall()
        return [dict(r) for r in rows]

    # ---- experiments (§4.1 + §16 Q-10a) ----

    def create_experiment_definition(
        self,
        *,
        project_id: str,
        name: str,
        dataset_id: str,
        evaluator_ids: list[str],
        variants: list[dict[str, Any]],
        held_constant: dict[str, str] | None = None,
        planned_runs_per_variant: int,
        created_by: str,
        description: str | None = None,
    ) -> dict[str, Any]:
        """Insert an immutable experiment definition. Returns the row."""
        if planned_runs_per_variant <= 0:
            raise ValueError("planned_runs_per_variant must be > 0")
        if not variants:
            raise ValueError("at least one variant required")
        def_id = _new_id("expdef")
        with self._lock:
            self._con.execute(
                "INSERT INTO experiment_definitions "
                "(project_id, id, name, description, dataset_id, evaluator_ids, "
                "variants, held_constant, planned_runs_per_variant, created_by, "
                "created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    project_id,
                    def_id,
                    name,
                    description,
                    dataset_id,
                    json.dumps(evaluator_ids),
                    json.dumps(variants),
                    json.dumps(held_constant or {}),
                    int(planned_runs_per_variant),
                    created_by,
                    _now(),
                ),
            )
        return self.get_experiment_definition(project_id=project_id, def_id=def_id)

    def get_experiment_definition(
        self, *, project_id: str, def_id: str
    ) -> dict[str, Any]:
        with self._lock:
            row = self._con.execute(
                "SELECT * FROM experiment_definitions "
                "WHERE project_id = ? AND id = ?",
                (project_id, def_id),
            ).fetchone()
        if row is None:
            raise KeyError((project_id, def_id))
        return dict(row)

    def list_experiment_definitions(
        self, *, project_id: str
    ) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._con.execute(
                "SELECT * FROM experiment_definitions "
                "WHERE project_id = ? ORDER BY created_at",
                (project_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def create_experiment(
        self,
        *,
        project_id: str,
        definition_id: str,
        status: str = "pending",
    ) -> dict[str, Any]:
        """Materialise a runtime experiment row pointing at ``definition_id``."""
        if status not in ("pending", "running", "complete", "aborted"):
            raise ValueError(f"invalid status: {status!r}")
        # FK enforcement: definition must exist in this project.
        self.get_experiment_definition(project_id=project_id, def_id=definition_id)
        exp_id = _new_id("exp")
        with self._lock:
            self._con.execute(
                "INSERT INTO experiments (project_id, id, definition_id, status, "
                "created_at) VALUES (?, ?, ?, ?, ?)",
                (project_id, exp_id, definition_id, status, _now()),
            )
        return self.get_experiment(project_id=project_id, experiment_id=exp_id)

    def get_experiment(
        self, *, project_id: str, experiment_id: str
    ) -> dict[str, Any]:
        with self._lock:
            row = self._con.execute(
                "SELECT * FROM experiments WHERE project_id = ? AND id = ?",
                (project_id, experiment_id),
            ).fetchone()
        if row is None:
            raise KeyError((project_id, experiment_id))
        return dict(row)

    def list_experiments(self, *, project_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._con.execute(
                "SELECT * FROM experiments WHERE project_id = ? ORDER BY created_at",
                (project_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def set_experiment_status(
        self,
        *,
        project_id: str,
        experiment_id: str,
        status: str,
        started_at: str | None = None,
        finished_at: str | None = None,
    ) -> None:
        if status not in ("pending", "running", "complete", "aborted"):
            raise ValueError(f"invalid status: {status!r}")
        with self._lock:
            self._con.execute(
                "UPDATE experiments SET status = ?, "
                "started_at = COALESCE(?, started_at), "
                "finished_at = COALESCE(?, finished_at) "
                "WHERE project_id = ? AND id = ?",
                (status, started_at, finished_at, project_id, experiment_id),
            )

    def repoint_experiment_definition(
        self, *, project_id: str, experiment_id: str, new_definition_id: str
    ) -> dict[str, Any]:
        """Update an experiment's active definition_id without mutating the
        old definition. The Q-10a.3 immutable-definition contract: changing
        intent on a launched experiment produces a new definition row, then
        repoints the experiment to it."""
        self.get_experiment_definition(project_id=project_id, def_id=new_definition_id)
        with self._lock:
            self._con.execute(
                "UPDATE experiments SET definition_id = ? "
                "WHERE project_id = ? AND id = ?",
                (new_definition_id, project_id, experiment_id),
            )
        return self.get_experiment(project_id=project_id, experiment_id=experiment_id)

    def record_pairing(
        self,
        *,
        experiment_id: str,
        dataset_item_id: str,
        seed: int,
        run_ids_by_variant: dict[str, str],
    ) -> dict[str, Any]:
        pair_id = _new_id("pair")
        with self._lock:
            self._con.execute(
                "INSERT INTO experiment_pairings (id, experiment_id, "
                "dataset_item_id, seed, run_ids_by_variant) VALUES (?, ?, ?, ?, ?)",
                (
                    pair_id,
                    experiment_id,
                    dataset_item_id,
                    int(seed),
                    json.dumps(run_ids_by_variant),
                ),
            )
            row = self._con.execute(
                "SELECT * FROM experiment_pairings WHERE id = ?", (pair_id,)
            ).fetchone()
        assert row is not None
        return dict(row)

    def list_pairings(self, *, experiment_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._con.execute(
                "SELECT * FROM experiment_pairings WHERE experiment_id = ? "
                "ORDER BY dataset_item_id, seed",
                (experiment_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def record_experiment_run(
        self,
        *,
        project_id: str,
        experiment_id: str,
        variant_id: str,
        trace_id: str,
        seed: int,
        started_at: str,
        pairing_id: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            self._con.execute(
                "INSERT INTO experiment_runs (project_id, experiment_id, "
                "variant_id, pairing_id, trace_id, seed, started_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT (project_id, experiment_id, trace_id) DO UPDATE SET "
                "variant_id = excluded.variant_id, pairing_id = excluded.pairing_id, "
                "seed = excluded.seed, started_at = excluded.started_at",
                (
                    project_id,
                    experiment_id,
                    variant_id,
                    pairing_id,
                    trace_id,
                    int(seed),
                    started_at,
                ),
            )
            row = self._con.execute(
                "SELECT * FROM experiment_runs WHERE project_id = ? "
                "AND experiment_id = ? AND trace_id = ?",
                (project_id, experiment_id, trace_id),
            ).fetchone()
        assert row is not None
        return dict(row)

    def list_experiment_runs(
        self, *, project_id: str, experiment_id: str
    ) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._con.execute(
                "SELECT * FROM experiment_runs WHERE project_id = ? AND experiment_id = ? "
                "ORDER BY started_at",
                (project_id, experiment_id),
            ).fetchall()
        return [dict(r) for r in rows]

    def record_verdict(
        self,
        *,
        experiment_id: str,
        evaluator: str,
        ranking: list[str],
        mean_by_variant: dict[str, float],
        ci_low_by_variant: dict[str, float],
        ci_high_by_variant: dict[str, float],
        n_pairings: int,
        paired_test: str,
        p_value: float | None = None,
    ) -> dict[str, Any]:
        vid = _new_id("vrd")
        with self._lock:
            self._con.execute(
                "INSERT INTO experiment_verdicts (id, experiment_id, evaluator, "
                "ranking, mean_by_variant, ci_low_by_variant, ci_high_by_variant, "
                "n_pairings, paired_test, p_value, computed_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    vid,
                    experiment_id,
                    evaluator,
                    json.dumps(ranking),
                    json.dumps(mean_by_variant),
                    json.dumps(ci_low_by_variant),
                    json.dumps(ci_high_by_variant),
                    int(n_pairings),
                    paired_test,
                    p_value,
                    _now(),
                ),
            )
            row = self._con.execute(
                "SELECT * FROM experiment_verdicts WHERE id = ?", (vid,)
            ).fetchone()
        assert row is not None
        return dict(row)

    def list_verdicts(
        self, *, experiment_id: str, evaluator: str | None = None
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM experiment_verdicts WHERE experiment_id = ?"
        params: list[Any] = [experiment_id]
        if evaluator is not None:
            sql += " AND evaluator = ?"
            params.append(evaluator)
        sql += " ORDER BY computed_at DESC"
        with self._lock:
            rows = self._con.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    # ---- insights (§16 Q-18) ----

    def record_insight(
        self,
        *,
        project_id: str,
        kind: str,
        severity: str,
        signal_name: str,
        baseline_value: float,
        current_value: float,
        observed_at: str,
        evidence_sql: str,
        confidence: float,
        summary: str = "",
        trace_id: str | None = None,
        metadata: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Append a new insight. Engine-only path; never updates or deletes."""
        if severity not in ("info", "notice", "warning", "critical"):
            raise ValueError(f"invalid severity: {severity!r}")
        iid = _new_id("ins")
        with self._lock:
            self._con.execute(
                "INSERT INTO insights (id, project_id, kind, severity, signal_name, "
                "baseline_value, current_value, observed_at, evidence_sql, "
                "confidence, summary, trace_id, metadata) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    iid,
                    project_id,
                    kind,
                    severity,
                    signal_name,
                    float(baseline_value),
                    float(current_value),
                    observed_at,
                    evidence_sql,
                    float(confidence),
                    summary,
                    trace_id,
                    json.dumps(metadata or {}),
                ),
            )
            row = self._con.execute(
                "SELECT * FROM insights WHERE id = ?", (iid,)
            ).fetchone()
        assert row is not None
        return dict(row)

    def get_insight(
        self, *, project_id: str, insight_id: str
    ) -> dict[str, Any]:
        with self._lock:
            row = self._con.execute(
                "SELECT * FROM insights WHERE project_id = ? AND id = ?",
                (project_id, insight_id),
            ).fetchone()
        if row is None:
            raise KeyError((project_id, insight_id))
        return dict(row)

    def list_insights(
        self,
        *,
        project_id: str,
        since: str | None = None,
        min_severity: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM insights WHERE project_id = ?"
        params: list[Any] = [project_id]
        if since is not None:
            sql += " AND observed_at >= ?"
            params.append(since)
        if min_severity is not None:
            ranks = {"info": 0, "notice": 1, "warning": 2, "critical": 3}
            if min_severity not in ranks:
                raise ValueError(f"invalid min_severity: {min_severity!r}")
            allowed = [s for s, rank in ranks.items() if rank >= ranks[min_severity]]
            sql += " AND severity IN (" + ",".join("?" * len(allowed)) + ")"
            params.extend(allowed)
        sql += " ORDER BY observed_at DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._con.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def already_seen_insight(
        self,
        *,
        project_id: str,
        signal_name: str,
        kind: str,
        observed_day: str,
    ) -> bool:
        """Same-(project, signal, kind) on the same UTC day already exists.

        Used by the anomaly engine to avoid re-recording identical insights
        when the worker ticks within a day. ``observed_day`` is a ``YYYY-MM-DD``
        string compared against ``substr(observed_at, 1, 10)``.
        """
        with self._lock:
            row = self._con.execute(
                "SELECT 1 FROM insights WHERE project_id = ? AND signal_name = ? "
                "AND kind = ? AND substr(observed_at, 1, 10) = ? LIMIT 1",
                (project_id, signal_name, kind, observed_day),
            ).fetchone()
        return row is not None

    # ---- subscriptions (§16 Q-19) ----

    def upsert_subscription(
        self,
        *,
        project_id: str,
        subscriber_kind: str,
        subscriber_id: str,
        match_kind: str = "*",
        match_signal_name: str = "*",
        match_min_severity: str = "info",
        channels: list[str] | None = None,
        enabled: bool = True,
        created_by: str | None = None,
    ) -> dict[str, Any]:
        """Create or update a subscription. Unique on
        ``(project, kind, id, match_kind, match_signal_name)``."""
        if subscriber_kind not in ("role", "user", "agent"):
            raise ValueError(f"invalid subscriber_kind: {subscriber_kind!r}")
        if match_min_severity not in ("info", "notice", "warning", "critical"):
            raise ValueError(f"invalid match_min_severity: {match_min_severity!r}")
        validate_channels(channels or [])
        sid = _new_id("sub")
        with self._lock:
            self._con.execute(
                "INSERT INTO subscriptions (id, project_id, subscriber_kind, "
                "subscriber_id, match_kind, match_signal_name, match_min_severity, "
                "channels, enabled, created_at, created_by) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT (project_id, subscriber_kind, subscriber_id, "
                "match_kind, match_signal_name) DO UPDATE SET "
                "match_min_severity = excluded.match_min_severity, "
                "channels = excluded.channels, "
                "enabled = excluded.enabled, "
                "created_by = COALESCE(excluded.created_by, subscriptions.created_by)",
                (
                    sid,
                    project_id,
                    subscriber_kind,
                    subscriber_id,
                    match_kind,
                    match_signal_name,
                    match_min_severity,
                    json.dumps(channels or []),
                    1 if enabled else 0,
                    _now(),
                    created_by,
                ),
            )
            row = self._con.execute(
                "SELECT * FROM subscriptions WHERE project_id = ? "
                "AND subscriber_kind = ? AND subscriber_id = ? "
                "AND match_kind = ? AND match_signal_name = ?",
                (
                    project_id,
                    subscriber_kind,
                    subscriber_id,
                    match_kind,
                    match_signal_name,
                ),
            ).fetchone()
        assert row is not None
        return dict(row)

    def get_subscription(
        self, *, project_id: str, subscription_id: str
    ) -> dict[str, Any]:
        with self._lock:
            row = self._con.execute(
                "SELECT * FROM subscriptions WHERE project_id = ? AND id = ?",
                (project_id, subscription_id),
            ).fetchone()
        if row is None:
            raise KeyError((project_id, subscription_id))
        return dict(row)

    def list_subscriptions(
        self,
        *,
        project_id: str,
        only_enabled: bool = False,
        match_kind: str | None = None,
        match_signal_name: str | None = None,
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM subscriptions WHERE project_id = ?"
        params: list[Any] = [project_id]
        if only_enabled:
            sql += " AND enabled = 1"
        if match_kind is not None:
            sql += " AND (match_kind = '*' OR match_kind = ?)"
            params.append(match_kind)
        if match_signal_name is not None:
            sql += (
                " AND (match_signal_name = ? OR match_signal_name LIKE ?"
                " OR match_signal_name LIKE ? OR match_signal_name LIKE ?)"
            )
            # The exact name, or a pattern that holds a glob character.
            params.extend([match_signal_name, "%*%", "%?%", "%[%"])
        sql += " ORDER BY created_at"
        with self._lock:
            rows = [dict(r) for r in self._con.execute(sql, params).fetchall()]
        if match_signal_name is not None:
            # Same matcher as the router (§16 Q-19 (a)), so this filter can
            # never drop a subscription the router would deliver to.
            rows = [
                r
                for r in rows
                if r["match_signal_name"] == match_signal_name
                or fnmatch.fnmatchcase(match_signal_name, str(r["match_signal_name"]))
            ]
        return rows

    def delete_subscription(
        self, *, project_id: str, subscription_id: str
    ) -> None:
        with self._lock:
            self._con.execute(
                "DELETE FROM subscriptions WHERE project_id = ? AND id = ?",
                (project_id, subscription_id),
            )

    def latest_audit_actor(
        self,
        *,
        workspace_id: str,
        action: str,
        target_contains: str = "",
        target_prefix: str = "",
    ) -> str | None:
        """Return the actor of the most recent matching audit-log entry.

        Backs the auto-resolved ``subscriber_id="auto:prompt_owner:<name>"``
        path the routing engine uses: the latest ``create_prompt_version``
        actor on a prompt is the default owner subscriber.

        ``target_prefix`` anchors the match at the start of ``target`` (so
        project ``demo`` never matches ``my-demo/...``); ``target_contains``
        matches anywhere after it. Both are literal: LIKE wildcards
        (``%``, ``_``) and the escape character in them are escaped.
        """
        pattern = _like_escape(target_prefix) + "%"
        if target_contains:
            pattern += _like_escape(target_contains) + "%"
        with self._lock:
            row = self._con.execute(
                "SELECT actor FROM audit_log "
                "WHERE workspace_id = ? AND action = ? "
                "AND target LIKE ? ESCAPE '\\' "
                "ORDER BY at DESC LIMIT 1",
                (workspace_id, action, pattern),
            ).fetchone()
        return row["actor"] if row else None

    # ---- audit log ----

    def record_audit(
        self,
        *,
        workspace_id: str,
        actor: str,
        action: str,
        target: str,
        details: str = "{}",
    ) -> None:
        with self._lock:
            self._con.execute(
                "INSERT INTO audit_log (id, workspace_id, actor, action, target, details, at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (_new_id("aud"), workspace_id, actor, action, target, details, _now()),
            )

    def list_audit(self, workspace_id: str, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._con.execute(
                "SELECT * FROM audit_log WHERE workspace_id = ? "
                "ORDER BY at DESC LIMIT ?",
                (workspace_id, limit),
            ).fetchall()
        return [dict(r) for r in rows]


__all__ = ["ControlPlane"]
