"""Regression tests for retention / control-plane defects (SPEC §6.1, §6.4)."""

from __future__ import annotations

import os
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from hfao.cli import app
from hfao.compute.retention import run_once
from hfao.schema.events import CostBreakdown, Observation, TokenUsage
from hfao.storage.control_plane import ControlPlane
from hfao.storage.duckdb_backend import DuckDBBackend
from typer.testing import CliRunner

_ANCHOR = datetime(2026, 5, 31, 12, 0, 0, tzinfo=timezone.utc)


def _obs(project_id: str, observation_id: str, *, age_days: int) -> Observation:
    start = _ANCHOR - timedelta(days=age_days)
    return Observation(
        project_id=project_id,
        trace_id=f"t-{observation_id}",
        observation_id=observation_id,
        name="step",
        type="GENERATION",
        start_time=start,
        end_time=start + timedelta(milliseconds=100),
        duration_ms=100,
        ingested_at=start,
        usage=TokenUsage(total_tokens=10),
        cost=CostBreakdown(),
        event_version=1,
    )


@pytest.fixture
def backend(tmp_path: Path) -> Iterator[DuckDBBackend]:
    b = DuckDBBackend(str(tmp_path / "hfao.duckdb"))
    b.init_schema()
    yield b
    b.close()


@pytest.fixture
def control(control_dsn: str) -> Iterator[ControlPlane]:
    c = ControlPlane(control_dsn)
    c.init_schema()
    yield c
    c.close()


def _project(control: ControlPlane, pid: str) -> None:
    ws = control.create_workspace(slug=f"ws-{pid}", name=pid)
    control.create_project_with_id(project_id=pid, workspace_id=ws["id"], slug=pid, name=pid)


def test_get_retention_policy_is_read_only(
    backend: DuckDBBackend, control: ControlPlane
) -> None:
    _project(control, "p1")
    backend.write_events([_obs("p1", "old", age_days=45)])
    policy = control.get_retention_policy(project_id="p1")
    assert policy["hot_days"] == 30
    assert policy["updated_at"] is None
    assert control.list_retention_policies() == []
    result = run_once(backend, control, now=_ANCHOR)
    assert result.per_project == {}
    assert {t["trace_id"] for t in backend.list_traces("p1", limit=10)} == {"t-old"}


def _two_projects_with_old_data(
    backend: DuckDBBackend, control: ControlPlane, bodies: Path
) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for pid in ("staging", "prod"):
        _project(control, pid)
        control.upsert_retention_policy(project_id=pid, hot_days=10, bodies_days=5)
        backend.write_events([_obs(pid, f"{pid}-old", age_days=40)])
        d = bodies / pid
        d.mkdir(parents=True)
        f = d / "old.json"
        f.write_text("{}")
        past = _ANCHOR.timestamp() - 30 * 86400
        os.utime(f, (past, past))
        files[pid] = f
    return files


def test_run_once_project_filter_scopes_hot_and_bodies(
    backend: DuckDBBackend, control: ControlPlane, tmp_path: Path
) -> None:
    bodies = tmp_path / "bodies"
    files = _two_projects_with_old_data(backend, control, bodies)
    result = run_once(
        backend, control, now=_ANCHOR, bodies_root=bodies, project_id="staging"
    )
    assert set(result.per_project) == {"staging"}
    assert backend.list_traces("prod", limit=10)
    assert not backend.list_traces("staging", limit=10)
    assert files["prod"].exists()
    assert not files["staging"].exists()

    result = run_once(backend, control, now=_ANCHOR, bodies_root=bodies)
    assert set(result.per_project) == {"staging", "prod"}
    assert not backend.list_traces("prod", limit=10)


@pytest.fixture
def cli_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HFAO_DUCKDB_PATH", str(tmp_path / "hfao.duckdb"))
    monkeypatch.setenv("HFAO_BODIES_PATH", str(tmp_path / "bodies"))
    monkeypatch.setenv("HFAO_CONTROL_PLANE_DSN", f"sqlite:///{tmp_path / 'cp.db'}")
    return tmp_path


def test_cli_retention_run_honours_project(cli_env: Path) -> None:
    backend = DuckDBBackend(str(cli_env / "hfao.duckdb"))
    backend.init_schema()
    cp = ControlPlane(f"sqlite:///{cli_env / 'cp.db'}")
    cp.init_schema()
    now_old = 400  # days; far past any hot_days below
    for pid in ("staging", "prod"):
        _project(cp, pid)
        cp.upsert_retention_policy(project_id=pid, hot_days=10)
        start = datetime.now(timezone.utc) - timedelta(days=now_old)
        backend.write_events(
            [
                Observation(
                    project_id=pid, trace_id=f"t-{pid}", observation_id="o",
                    name="n", type="SPAN", start_time=start, ingested_at=start,
                    event_version=1,
                )
            ]
        )
    cp.close()
    backend.close()

    res = CliRunner().invoke(app, ["retention", "run", "--project", "staging"])
    assert res.exit_code == 0, res.output

    backend = DuckDBBackend(str(cli_env / "hfao.duckdb"))
    assert backend.list_traces("prod", limit=10)
    assert not backend.list_traces("staging", limit=10)
    backend.close()

    res = CliRunner().invoke(app, ["retention", "run", "--project", "nope"])
    assert res.exit_code == 1


def test_cli_retention_set_unknown_project_is_clean_error(cli_env: Path) -> None:
    res = CliRunner().invoke(app, ["retention", "set", "default"])
    assert res.exit_code == 1
    assert res.exception is None or isinstance(res.exception, SystemExit)
    assert "IntegrityError" not in res.output


def test_upsert_retention_policy_unknown_project_raises_keyerror(
    control: ControlPlane,
) -> None:
    with pytest.raises(KeyError):
        control.upsert_retention_policy(project_id="ghost")


@pytest.mark.parametrize("dsn", ["sqlite://rel.db", "sqlite:rel2.db", "sqlitefoo", "sqlite:///"])
def test_control_plane_rejects_malformed_sqlite_dsn(
    dsn: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="Malformed sqlite DSN"):
        ControlPlane(dsn)
    assert list(tmp_path.iterdir()) == []


def test_control_plane_valid_dsns_still_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="Unsupported control-plane DSN"):
        ControlPlane("mysql://u@h/db")
    ControlPlane("sqlite:///:memory:").close()
    rel = ControlPlane("sqlite:///x.db")
    rel.init_schema()
    rel.close()
    assert (tmp_path / "x.db").exists()
    absolute = ControlPlane(f"sqlite:///{tmp_path / 'a' / 'b.db'}")
    absolute.init_schema()
    absolute.close()
    assert (tmp_path / "a" / "b.db").exists()


def test_bodies_of_a_slashed_project_id_are_pruned(
    backend: DuckDBBackend, control: ControlPlane, tmp_path: Path
) -> None:
    """§6.4/§6.6: ``org/app`` bodies live under ``org%2Fapp`` and expire too.
    Older ones are under ``org_app`` and expire as well, but never at the
    expense of another project sharing that directory."""
    from hfao.ingest.body_offload import LocalBodyStore

    root = tmp_path / "bodies"
    store = LocalBodyStore(root)

    def _old_body(project: str) -> Path:
        uri = store.put(
            project_id=project, trace_id="t", observation_id=project[:1], field="input", body="x"
        )
        path = Path(uri.removeprefix("file://"))
        ten_days_ago = _ANCHOR.timestamp() - 10 * 86_400
        os.utime(path, (ten_days_ago, ten_days_ago))
        return path

    _project(control, "org/app")
    control.upsert_retention_policy(project_id="org/app", bodies_days=5)
    body = _old_body("org/app")
    assert body.parent.parent.name == "org%2Fapp"
    assert run_once(backend, control, now=_ANCHOR, bodies_root=root).bodies_pruned == 1
    assert not body.exists()

    body = _old_body("org_app")  # where a body of org/app was put before
    assert run_once(backend, control, now=_ANCHOR, bodies_root=root).bodies_pruned == 1
    body = _old_body("org_app")
    control.create_project_with_id(
        project_id="org_app",
        workspace_id=control.get_project("org/app")["workspace_id"],
        slug="org_app",
        name="org_app",
    )
    # The other project has no policy, then a longer one: its files are kept.
    assert run_once(backend, control, now=_ANCHOR, bodies_root=root).bodies_pruned == 0
    control.upsert_retention_policy(project_id="org_app", bodies_days=30)
    for only in (None, "org/app"):
        result = run_once(backend, control, now=_ANCHOR, bodies_root=root, project_id=only)
        assert result.bodies_pruned == 0
    assert body.exists()
    control.upsert_retention_policy(project_id="org_app", bodies_days=7)
    assert run_once(backend, control, now=_ANCHOR, bodies_root=root).bodies_pruned == 1


@pytest.mark.parametrize("registered", [True, False])
def test_shared_body_directory_of_a_project_without_policy_is_kept(
    backend: DuckDBBackend, control: ControlPlane, tmp_path: Path, registered: bool
) -> None:
    """``a/b_c`` and ``a_b/c`` both had their bodies under ``a_b_c``."""
    root = tmp_path / "bodies"
    old = root / "a_b_c" / "t" / "o-input.txt"
    old.parent.mkdir(parents=True)
    old.write_text("x")
    long_ago = _ANCHOR.timestamp() - 30 * 86_400
    os.utime(old, (long_ago, long_ago))
    _project(control, "a/b_c")
    control.upsert_retention_policy(project_id="a/b_c", bodies_days=5)
    if registered:
        _project(control, "a_b/c")
    else:
        backend.write_events([_obs("a_b/c", "o", age_days=30)])
    assert run_once(backend, control, now=_ANCHOR, bodies_root=root).bodies_pruned == 0
    assert old.exists()
