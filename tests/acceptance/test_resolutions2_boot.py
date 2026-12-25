"""§16 resolutions Q-49 (first owner), Q-50 (Space login) and Q-51 (judge SDKs)."""

from __future__ import annotations

import importlib
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from typing import Any

import pytest
import yaml
from hfao.auth import users
from hfao.cli import app
from hfao.storage.control_plane import ControlPlane
from typer.testing import CliRunner

REPO = Path(__file__).resolve().parents[2]
PASSWORD = "correct horse"


@pytest.fixture
def cli_dsn(control_dsn: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("HFAO_CONTROL_PLANE_DSN", control_dsn)
    monkeypatch.setenv("HFAO_DUCKDB_PATH", str(tmp_path / "hfao.duckdb"))
    monkeypatch.setenv("HFAO_BACKEND", "duckdb")
    monkeypatch.setenv("HFAO_PROJECT", "pa")
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    monkeypatch.setenv("COLUMNS", "300")
    for name in ("HFAO_ADMIN_USER", "HFAO_ADMIN_PASSWORD_FILE"):
        monkeypatch.delenv(name, raising=False)
    return control_dsn


@pytest.fixture
def load_cockpit(cli_dsn: str) -> Iterator[Callable[[], Any]]:
    """Import the cockpit afresh: it reads the environment at import time."""

    def load() -> Any:
        sys.modules.pop("apps.cockpit.cockpit", None)
        return importlib.import_module("apps.cockpit.cockpit")

    yield load
    sys.modules.pop("apps.cockpit.cockpit", None)


@pytest.fixture
def control(cli_dsn: str) -> Iterator[ControlPlane]:
    cp = ControlPlane(cli_dsn)
    cp.init_schema()
    yield cp
    cp.close()


def _up(cockpit: Any, monkeypatch: pytest.MonkeyPatch, *args: str) -> tuple[Any, list[Any]]:
    """`hfao up` with only the cockpit started, and that one recorded."""
    launched: list[Any] = []
    monkeypatch.setattr(cockpit.demo, "launch", lambda **kw: launched.append(kw))
    monkeypatch.setattr("hfao.services.run_up", lambda _, **kw: kw["start_cockpit"](None))
    return CliRunner().invoke(app, ["up", *args]), launched


# --------------------------------------------------------------------------- #
# Q-49: the first owner, and --share
# --------------------------------------------------------------------------- #


def _admin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, content: bytes, user: str = "root"
) -> Path:
    path = tmp_path / "admin-password"
    path.write_bytes(content)
    monkeypatch.setenv("HFAO_ADMIN_USER", user)
    monkeypatch.setenv("HFAO_ADMIN_PASSWORD_FILE", str(path))
    return path


@pytest.mark.parametrize("end", ["", "\n", "\r\n"])
def test_first_owner_is_created_before_the_loopback_rule(
    end: str,
    load_cockpit: Callable[[], Any],
    control: ControlPlane,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    path = _admin(monkeypatch, tmp_path, f"{PASSWORD}{end}".encode())
    cockpit = load_cockpit()
    res, launched = _up(cockpit, monkeypatch, "--host", "0.0.0.0")
    assert res.exit_code == 0, res.output
    assert callable(launched[0]["auth"])
    assert PASSWORD not in res.output + caplog.text
    assert users.authenticate(control, "root", PASSWORD)
    user, ws = control.get_user("root"), control.get_workspace_by_slug("default")
    assert user is not None and ws is not None
    assert (user["role"], user["workspace_id"]) == ("owner", ws["id"])
    [entry] = control.list_audit(ws["id"])
    assert (entry["action"], entry["target"]) == ("create_user", "root")

    # From then on neither variable has an effect, whatever they say.
    path.write_text("changed")
    assert _up(cockpit, monkeypatch, "--host", "0.0.0.0")[0].exit_code == 0
    assert users.authenticate(control, "root", PASSWORD)
    path.unlink()
    monkeypatch.setenv("HFAO_ADMIN_USER", "second")
    res, launched = _up(cockpit, monkeypatch, "--host", "0.0.0.0")
    assert res.exit_code == 0, res.output
    assert callable(launched[0]["auth"])
    assert control.get_user("second") is None


def test_first_owner_needs_an_empty_users_table(
    load_cockpit: Callable[[], Any],
    control: ControlPlane,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    ws = control.create_workspace(slug="acme", name="Acme")["id"]
    users.create(control, username="vera", password="pw", workspace_id=ws, role="viewer")
    _admin(monkeypatch, tmp_path, b"other", user="vera")
    assert _up(load_cockpit(), monkeypatch)[0].exit_code == 0
    user = control.get_user("vera")
    assert user is not None and user["role"] == "viewer"
    assert users.authenticate(control, "vera", "pw")
    assert control.get_workspace_by_slug("default") is None


@pytest.mark.parametrize(
    ("content", "env", "message"),
    [
        (PASSWORD, {"HFAO_ADMIN_USER": ""}, "set both HFAO_ADMIN_USER and"),
        (PASSWORD, {"HFAO_ADMIN_PASSWORD_FILE": ""}, "set both HFAO_ADMIN_USER and"),
        (PASSWORD, {"HFAO_ADMIN_PASSWORD_FILE": "/no/such"}, "/no/such: No such file"),
        (PASSWORD, {"HFAO_ADMIN_PASSWORD_FILE": "/"}, "/: Is a directory"),
        ("\n", {}, "is empty"),
        ("caf\xe9", {}, "is not UTF-8 text"),
        (PASSWORD, {"HFAO_ADMIN_USER": "root "}, "surrounding spaces"),
    ],
)
def test_first_owner_problems_stop_the_start(
    content: str,
    env: dict[str, str],
    message: str,
    load_cockpit: Callable[[], Any],
    control: ControlPlane,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _admin(monkeypatch, tmp_path, content.encode("latin-1"))
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    res, launched = _up(load_cockpit(), monkeypatch)
    assert (res.exit_code, launched) == (1, [])
    assert "cannot create the first owner" in res.output
    assert message in res.output
    assert PASSWORD not in res.output
    assert not control.has_users()


def test_replicas_that_start_together_create_one_owner(control_dsn: str) -> None:
    barrier = Barrier(4)

    def start(i: int) -> bool:
        cp = ControlPlane(control_dsn)
        try:
            cp.init_schema()
            assert not cp.has_users()
            barrier.wait(10)
            return users.create_first_owner(cp, username=f"u{i}", password=f"pw{i}")
        finally:
            cp.close()

    with ThreadPoolExecutor(4) as pool:
        created = list(pool.map(start, range(4)))
    assert sorted(created) == [False, False, False, True]
    cp = ControlPlane(control_dsn)
    try:
        assert [cp.get_user(f"u{i}") is not None for i in range(4)] == created
        assert len(cp.list_workspaces()) == 1
    finally:
        cp.close()


def test_share_needs_a_user(
    load_cockpit: Callable[[], Any],
    control: ControlPlane,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cockpit = load_cockpit()
    res, launched = _up(cockpit, monkeypatch, "--share")
    assert (res.exit_code, launched) == (1, [])
    assert "--share" in res.output and "HFAO_ADMIN_USER" in res.output
    _admin(monkeypatch, tmp_path, b"pw")
    res, launched = _up(cockpit, monkeypatch, "--share")
    assert res.exit_code == 0, res.output
    assert launched[0]["share"] is True and callable(launched[0]["auth"])


@pytest.mark.skipif(shutil.which("docker") is None, reason="needs the Docker CLI")
@pytest.mark.parametrize("overlay", [False, True])
def test_compose_passes_the_first_owner_only_when_set(overlay: bool, tmp_path: Path) -> None:
    base = {"PATH": os.environ["PATH"], "HOME": str(tmp_path)}
    if "DOCKER_CONFIG" in os.environ:
        base["DOCKER_CONFIG"] = os.environ["DOCKER_CONFIG"]
    if subprocess.run(["docker", "compose", "version"], env=base, capture_output=True).returncode:
        pytest.skip("needs the Docker Compose plugin")
    files = ["-f", "docker-compose.yml"]
    if overlay:
        files += ["-f", "docker-compose.clickhouse.yml"]

    def config(**env: str) -> tuple[dict[str, Any], str]:
        res = subprocess.run(
            ["docker", "compose", *files, "config", "--format", "json"],
            cwd=REPO, env=base | env, capture_output=True, text=True, check=False,
        )
        assert res.returncode == 0, res.stderr
        doc = json.loads(res.stdout)
        for name, service in doc["services"].items():
            assert ("HFAO_ADMIN_USER" in service.get("environment", {})) == (name == "cockpit")
        [secret] = doc["secrets"].values()
        assert doc["services"]["cockpit"]["secrets"][0]["source"] == "hfao_admin_password"
        return doc["services"]["cockpit"]["environment"], secret["file"]

    env, file = config()
    assert (env["HFAO_ADMIN_USER"], env["HFAO_ADMIN_PASSWORD_FILE"]) == ("", "")
    assert file == "/dev/null"
    # A bare file name is one next to the Compose file, not a volume.
    env, file = config(HFAO_ADMIN_USER="root", HFAO_ADMIN_PASSWORD_FILE="pw.txt")
    assert env["HFAO_ADMIN_USER"] == "root"
    assert env["HFAO_ADMIN_PASSWORD_FILE"] == "/run/secrets/hfao_admin_password"
    assert file == str(REPO / "pw.txt")


def test_chart_mounts_the_password_in_the_cockpit_only() -> None:
    chart = REPO / "helm" / "hfao"
    assert yaml.safe_load((chart / "values.yaml").read_text())["admin"] == {
        "user": "", "passwordSecretRef": "",
    }
    templates = {p.name: p.read_text() for p in (chart / "templates").iterdir()}
    using = {name for name, text in templates.items() if ".Values.admin." in text}
    assert using == {"cockpit-deployment.yaml", "NOTES.txt"}
    cockpit = templates["cockpit-deployment.yaml"]
    assert "secretName: {{ .Values.admin.passwordSecretRef }}" in cockpit
    assert "mountPath: /etc/hfao-admin\n" in cockpit
    assert "value: /etc/hfao-admin/admin-password\n" in cockpit
