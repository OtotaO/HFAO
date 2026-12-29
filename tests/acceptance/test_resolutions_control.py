"""§16 resolutions for the control plane: Q-26 (Postgres) and Q-39 (users)."""

from __future__ import annotations

import importlib
import re
import sqlite3
import sys
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx
import pytest
import yaml
from hfao.auth import users
from hfao.cli import app
from hfao.storage.control_plane import ControlPlane
from typer.testing import CliRunner

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def control(control_dsn: str) -> Iterator[ControlPlane]:
    c = ControlPlane(control_dsn)
    c.init_schema()
    yield c
    c.close()


def _project(cp: ControlPlane, pid: str = "p1", workspace: str = "acme") -> str:
    ws = cp.get_workspace_by_slug(workspace) or cp.create_workspace(
        slug=workspace, name=workspace
    )
    cp.create_project_with_id(project_id=pid, workspace_id=ws["id"], slug=pid, name=pid)
    return ws["id"]


# --------------------------------------------------------------------------- #
# Q-26: Postgres control plane
# --------------------------------------------------------------------------- #


def _shipped_dsns() -> list[str]:
    dsns: set[str] = set()
    for name in ("docker-compose.yml", "docker-compose.clickhouse.yml"):
        for svc in yaml.safe_load((REPO / name).read_text())["services"].values():
            dsn = (svc.get("environment") or {}).get("HFAO_CONTROL_PLANE_DSN")
            if dsn:
                dsns.add(dsn)
    helm = re.search(
        r"^control:\n\s+dsn:.*?(postgresql://\S+)",
        (REPO / "helm/hfao/values.yaml").read_text(),
        re.MULTILINE,
    )
    assert helm is not None
    dsns.add(helm.group(1))
    return sorted(dsns)


def test_every_shape_ships_a_control_plane_dsn() -> None:
    assert {urlsplit(d).scheme for d in _shipped_dsns()} == {"sqlite", "postgresql"}


@pytest.mark.parametrize("dsn", _shipped_dsns())
def test_control_plane_opens_every_shipped_dsn(
    dsn: str, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    """Only the server address (or the /data mount) is swapped for a local one."""
    if dsn.startswith("sqlite"):
        dsn = dsn.replace("/data/", f"{tmp_path}/")
    else:
        live = urlsplit(request.getfixturevalue("postgres_dsn"))
        dsn = urlunsplit(live._replace(scheme=urlsplit(dsn).scheme))
    cp = ControlPlane(dsn)
    cp.init_schema()
    assert cp.create_workspace(slug="w", name="W") == cp.get_workspace_by_slug("w")
    cp.close()


def test_docker_images_install_the_postgres_driver() -> None:
    lock = (REPO / "uv.lock").read_text()
    assert 'name = "psycopg-binary"' in lock  # python:*-slim has no libpq
    for name in ("cockpit", "ingest", "worker"):
        syncs = re.findall(
            r"uv sync (.*)", (REPO / f"docker/{name}.Dockerfile").read_text()
        )
        assert syncs
        assert all("--all-extras" in s or "--extra postgres" in s for s in syncs), name


def test_missing_driver_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "psycopg", None)
    with pytest.raises(ImportError, match=r"hfao\[postgres\]"):
        ControlPlane("postgresql://hfao:hfao@localhost/hfao")


def test_values_round_trip_unchanged(control: ControlPlane) -> None:
    """SQL-looking text, JSON, 64-bit seeds and doubles survive both drivers."""
    _project(control)
    text = "100% of 'x'? {\"a\": \"%s\"} — ✓"
    ds = control.create_dataset(project_id="p1", name=text)
    item = control.add_dataset_item(
        project_id="p1", dataset_id=ds["id"], input=text, metadata={"k?": "50%"}
    )
    assert ds["name"] == item["input"] == text
    assert item["metadata"] == '{"k?": "50%"}'
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT[\d:.]+\+00:00", item["created_at"])

    monitor = control.create_monitor(
        project_id="p1", name="m", nl_description="", sql_query="SELECT 1",
        threshold=0.1234567890123, operator="gt", window="1h",
    )
    assert monitor["threshold"] == 0.1234567890123
    assert (monitor["window"], monitor["enabled"]) == ("1h", 1)

    pairing = control.record_pairing(
        experiment_id="e", dataset_item_id="i", seed=2**40, run_ids_by_variant={}
    )
    assert pairing["seed"] == 2**40


def test_experiment_run_is_upserted(control: ControlPlane) -> None:
    for variant in ("a", "b"):
        control.record_experiment_run(
            project_id="p1", experiment_id="e", variant_id=variant, trace_id="t",
            seed=1, started_at="2026-01-01T00:00:00+00:00",
        )
    [run] = control.list_experiment_runs(project_id="p1", experiment_id="e")
    assert run["variant_id"] == "b"


def test_text_sorts_the_same_on_both_backends(control: ControlPlane) -> None:
    """Timestamps are compared as text, so a locale collation would reorder them."""
    _project(control)
    at = ["2026-01-01T00:00:00+00:00", "2026-01-01T00:00:00.5+00:00"]
    for observed_at in at:
        control.record_insight(
            project_id="p1", kind="trend_shift", severity="info", signal_name="s",
            baseline_value=0, current_value=1, observed_at=observed_at,
            evidence_sql="", confidence=1,
        )
    rows = control.list_insights(project_id="p1", since=at[0])
    assert [r["observed_at"] for r in rows] == at[::-1]
    assert len(control.list_insights(project_id="p1", since=at[1])) == 1
    for name in ("b", "B", "a-c", "ab"):
        control.create_prompt_version(
            project_id="p1", name=name, type="text", content="", created_by="t"
        )
    names = [p["name"] for p in control.list_prompts(project_id="p1")]
    assert names == ["B", "a-c", "ab", "b"]


def test_postgres_text_ignores_the_database_locale(postgres_dsn: str) -> None:
    """The test database may itself use the C locale, which would hide this."""
    import psycopg

    cp = ControlPlane(postgres_dsn)
    cp.init_schema()
    cp.close()
    with psycopg.connect(postgres_dsn, client_encoding="utf8") as con:
        rows = con.execute(
            "SELECT DISTINCT collation_name FROM information_schema.columns "
            "WHERE table_schema = current_schema() AND data_type = 'text'"
        ).fetchall()
    assert rows == [("C",)]


def test_a_failed_statement_leaves_the_connection_usable(control: ControlPlane) -> None:
    import psycopg

    errors = (sqlite3.IntegrityError, psycopg.IntegrityError)
    with pytest.raises(errors):
        control.create_project(workspace_id="ghost", slug="p", name="P")
    with pytest.raises(errors):  # inside an explicit transaction
        control.create_prompt_version(
            project_id="ghost", name="x", type="text", content="", created_by="t"
        )
    _project(control)
    assert control.project_ids() == {"p1"}
    created = control.create_prompt_version(
        project_id="p1", name="x", type="text", content="", created_by="t"
    )
    assert created["version"] == 1


def test_concurrent_writers_number_prompt_versions_once(control_dsn: str) -> None:
    """Each worker has its own connection, as separate containers do."""
    first = ControlPlane(control_dsn)
    first.init_schema()
    _project(first)

    def create(_: int) -> int:
        cp = ControlPlane(control_dsn)
        try:
            return cp.create_prompt_version(
                project_id="p1", name="x", type="text", content="", created_by="t"
            )["version"]
        finally:
            cp.close()

    with ThreadPoolExecutor(8) as pool:
        versions = list(pool.map(create, range(24)))
    first.close()
    assert sorted(versions) == list(range(1, 25))


def test_one_control_plane_is_shared_between_threads(control: ControlPlane) -> None:
    _project(control)
    with ThreadPoolExecutor(8) as pool:
        list(
            pool.map(
                lambda i: control.create_dataset(project_id="p1", name=str(i)), range(40)
            )
        )
    assert len(control.list_datasets(project_id="p1")) == 40


def test_containers_starting_together_all_get_the_schema(postgres_dsn: str) -> None:
    def start(_: int) -> None:
        cp = ControlPlane(postgres_dsn)
        cp.init_schema()
        cp.list_workspaces()
        cp.close()

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(start, range(16)))


def _drop_connections(dsn: str) -> None:
    import psycopg

    schema = dsn.rpartition("search_path%3D")[2]
    with psycopg.connect(dsn, autocommit=True) as con:
        con.execute(
            "SELECT pg_terminate_backend(pid, 5000) FROM pg_stat_activity "
            "WHERE pid <> pg_backend_pid() AND datname = current_database() "
            "AND query LIKE %s",
            (f"SELECT 1 AS {schema}%",),
        )


def test_dropped_connection_is_replaced(postgres_dsn: str) -> None:
    import psycopg

    cp = ControlPlane(postgres_dsn)
    cp.init_schema()
    marker = postgres_dsn.rpartition("search_path%3D")[2]

    def drop() -> None:
        # Leaves the marker in pg_stat_activity.query so that only this
        # connection is terminated, not another test's.
        cp.get_workspace_by_slug("x")
        cp._con.execute(f"SELECT 1 AS {marker}")  # noqa: SLF001
        _drop_connections(postgres_dsn)

    drop()
    assert cp.list_workspaces() == []  # read
    drop()
    _project(cp)  # write
    drop()
    assert (  # transaction
        cp.create_prompt_version(
            project_id="p1", name="x", type="text", content="", created_by="t"
        )["version"]
        == 1
    )
    cp.close()
    with pytest.raises(psycopg.OperationalError):
        cp.list_workspaces()


def test_connection_lost_inside_a_transaction_writes_nothing(postgres_dsn: str) -> None:
    import psycopg

    cp = ControlPlane(postgres_dsn)
    cp.init_schema()
    marker = postgres_dsn.rpartition("search_path%3D")[2]
    with pytest.raises(psycopg.OperationalError), cp._write_transaction():  # noqa: SLF001
        cp.create_workspace(slug="lost", name="L")
        cp._con.execute(f"SELECT 1 AS {marker}")  # noqa: SLF001
        _drop_connections(postgres_dsn)
        cp.create_workspace(slug="after", name="A")
    assert cp.list_workspaces() == []
    cp.close()


# --------------------------------------------------------------------------- #
# Q-39: users and passwords
# --------------------------------------------------------------------------- #


def test_password_hash_is_salted_and_carries_its_parameters() -> None:
    first, second = users.hash_password("s3cret"), users.hash_password("s3cret")
    assert first != second
    assert first.startswith("scrypt$16384$8$5$")
    assert users.verify_password("s3cret", first)
    assert not users.verify_password("S3cret", first)
    # A hash made with other parameters keeps working.
    older = "scrypt$16$1$1$c2FsdA==$" + "G+km+rNCvBR3MjOTbn6x5CTfSQzPUiag+cGCb8m37Tw="
    assert users.verify_password("s3cret", older)
    assert not users.verify_password("wrong", older)


def test_authenticate_costs_the_same_for_unknown_users(
    control: ControlPlane, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = control.create_workspace(slug="acme", name="Acme")
    assert not control.has_users()
    user = users.create(
        control, username="alice", password="pw", workspace_id=ws["id"], role="owner"
    )
    assert control.has_users()
    assert "password_hash" not in user
    assert [a["action"] for a in control.list_audit(ws["id"])] == ["create_user"]

    calls: list[dict[str, Any]] = []
    scrypt = users.hashlib.scrypt

    def counted(password: bytes, **kwargs: Any) -> bytes:
        calls.append({k: v for k, v in kwargs.items() if k != "salt"})
        return scrypt(password, **kwargs)

    monkeypatch.setattr(users.hashlib, "scrypt", counted)
    assert users.authenticate(control, "alice", "pw")
    assert not users.authenticate(control, "alice", "wrong")
    assert not users.authenticate(control, "nobody", "pw")
    assert len(calls) == 3
    assert calls[0] == calls[1] == calls[2]


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"username": " "}, "username"),
        ({"username": "bob "}, "username"),
        ({"password": ""}, "password"),
        ({"role": "root"}, "unknown role"),
        ({"username": "alice"}, "already exists"),
    ],
)
def test_invalid_users_are_refused(
    control: ControlPlane, override: dict[str, Any], message: str
) -> None:
    ws = control.create_workspace(slug="acme", name="Acme")
    good: dict[str, Any] = {"password": "pw", "workspace_id": ws["id"], "role": "owner"}
    users.create(control, username="alice", **good)
    with pytest.raises(ValueError, match=message):
        users.create(control, **{"username": "bob", **good, **override})
    assert control.get_user("bob") is None


@pytest.fixture
def cli_dsn(control_dsn: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("HFAO_CONTROL_PLANE_DSN", control_dsn)
    monkeypatch.setenv("HFAO_DUCKDB_PATH", str(tmp_path / "hfao.duckdb"))
    monkeypatch.setenv("HFAO_BACKEND", "duckdb")
    monkeypatch.setenv("COLUMNS", "200")
    return control_dsn


def test_user_add_creates_the_first_user(cli_dsn: str) -> None:
    add = ["user", "add", "alice", "--role", "owner"]
    res = CliRunner().invoke(app, add, input="correct horse\n")
    assert res.exit_code == 0, res.output
    assert "correct horse" not in res.output
    cp = ControlPlane(cli_dsn)
    try:
        assert users.authenticate(cp, "alice", "correct horse")
        user = cp.get_user("alice")
        ws = cp.get_workspace_by_slug("default")
        assert user is not None and ws is not None
        assert (user["role"], user["workspace_id"]) == ("owner", ws["id"])
    finally:
        cp.close()

    for argv, stdin, message in (
        (add, "pw\n", "already exists"),
        (["user", "add", "bob", "--role", "owner"], "", "password must not be empty"),
        (["user", "add", "bob", "--role", "root"], "pw\n", "unknown role"),
        (["user", "add", "bob", "--role", "owner", "--workspace", "x"], "pw\n", "no workspace"),
    ):
        res = CliRunner().invoke(app, argv, input=stdin)
        assert res.exit_code == 1, res.output
        assert message in res.output


# --------------------------------------------------------------------------- #
# Q-39: hfao up
# --------------------------------------------------------------------------- #


@pytest.fixture
def load_cockpit(cli_dsn: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[], Any]]:
    """Import the cockpit afresh: it reads the environment at import time."""
    monkeypatch.setenv("HFAO_PROJECT", "pa")
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")

    def load() -> Any:
        sys.modules.pop("apps.cockpit.cockpit", None)
        return importlib.import_module("apps.cockpit.cockpit")

    yield load
    sys.modules.pop("apps.cockpit.cockpit", None)


def _up(cockpit: Any, monkeypatch: pytest.MonkeyPatch, *args: str) -> tuple[Any, list[Any]]:
    """`hfao up` with only the cockpit started, and that one recorded."""
    launched: list[Any] = []
    monkeypatch.setattr(cockpit.demo, "launch", lambda **kw: launched.append(kw))
    monkeypatch.setattr("hfao.services.run_up", lambda _, **kw: kw["start_cockpit"](None))
    return CliRunner().invoke(app, ["up", *args]), launched


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.168.1.5", "hfao.example.com", ""])
def test_up_refuses_other_hosts_without_a_user(
    host: str, load_cockpit: Callable[[], Any], cli_dsn: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    cockpit = load_cockpit()
    res, launched = _up(cockpit, monkeypatch, "--host", host)
    assert res.exit_code == 1
    assert launched == []
    assert "hfao user add NAME --role owner" in res.output

    CliRunner().invoke(app, ["user", "add", "a", "--role", "owner"], input="pw\n")
    res, launched = _up(cockpit, monkeypatch, "--host", host)
    assert res.exit_code == 0, res.output
    assert launched[0]["server_name"] == host
    assert callable(launched[0]["auth"])


@pytest.mark.parametrize("args", [(), ("--host", "localhost"), ("--host", "::1")])
def test_up_stays_open_on_loopback(
    args: tuple[str, ...], load_cockpit: Callable[[], Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    res, launched = _up(load_cockpit(), monkeypatch, *args)
    assert res.exit_code == 0, res.output
    assert launched[0]["auth"] is None
    assert launched[0]["server_name"] in ("127.0.0.1", "localhost", "::1")


# --------------------------------------------------------------------------- #
# Q-39: a signed-in cockpit keeps to the user's workspace and role
# --------------------------------------------------------------------------- #


def _seed_tenants(dsn: str) -> None:
    cp = ControlPlane(dsn)
    cp.init_schema()
    for slug, pid, people in (
        ("acme", "pa", {"alice": "owner", "vera": "viewer"}),
        ("globex", "pb", {"bob": "owner"}),
    ):
        ws = _project(cp, pid, slug)
        cp.issue_api_key(workspace_id=ws, role="admin", name=f"key-{slug}")
        cp.create_dataset(project_id=pid, name=f"data-{slug}")
        for name, role in people.items():
            users.create(
                cp, username=name, password=f"pw-{name}", workspace_id=ws, role=role
            )
    cp.close()


@pytest.fixture
def server(
    load_cockpit: Callable[[], Any], cli_dsn: str
) -> Iterator[tuple[Any, Callable[[str], Any]]]:
    from gradio_client import Client

    _seed_tenants(cli_dsn)
    cockpit = load_cockpit()
    cockpit.demo.launch(prevent_thread_lock=True, quiet=True, auth=cockpit.launch_auth())
    try:
        yield cockpit, lambda name: Client(
            cockpit.demo.local_url, auth=(name, f"pw-{name}"), verbose=False
        )
    finally:
        cockpit.demo.close()


def _as(username: str | None) -> None:
    """Handle the next calls as a Gradio request from ``username``."""
    import gradio as gr
    from gradio.context import LocalContext

    LocalContext.request.set(gr.Request(username=username))


@pytest.fixture(autouse=True)
def _no_request() -> Iterator[None]:
    from gradio.context import LocalContext

    yield
    LocalContext.request.set(None)


def _refusal(call: Callable[..., Any], *args: Any, **kwargs: Any) -> str:
    """The message a listener refuses with: an error, or a form's warning."""
    import gradio as gr
    from gradio_client.exceptions import AppError

    try:
        out = call(*args, **kwargs)
    except (AppError, gr.Error) as exc:
        return str(exc)
    if out == gr.skip():
        return "skipped"
    message = out[0] if isinstance(out, tuple) else out
    assert isinstance(message, str) and message.startswith("⚠"), out
    return message


def _arguments(cockpit: Any, fn: Any, project: str) -> list[Any]:
    """Plausible values for a listener's inputs, with ``project`` selected."""
    values = {"Project": project, "Threshold": 1, "Version": 1, "Row limit (≤ 5000)": 10}
    args: list[Any] = []
    for c in fn.inputs:
        label = getattr(c, "label", None)
        value = values.get(label, getattr(c, "value", None))
        args.append("x" if value is None or value == "" else value)
    return args


def test_http_api_needs_a_login(server: Any) -> None:
    cockpit, client = server
    url = cockpit.demo.local_url.rstrip("/")
    for path in ("call/cockpit.read.home", "call/cockpit.write.create_dataset", "queue/join"):
        r = httpx.post(f"{url}/gradio_api/{path}", json={"data": ["pa", "x", "y"]})
        assert r.status_code == 401, path
    assert httpx.post(
        f"{url}/login", data={"username": "alice", "password": "pw-bob"}
    ).status_code == 400
    client("alice")


def test_api_keeps_users_in_their_workspace(server: Any) -> None:
    from gradio_client.exceptions import AppError

    cockpit, client = server
    alice, bob = client("alice"), client("bob")
    assert [r[1] for r in alice.predict("pa", api_name="/cockpit.read.datasets")["data"]] == [
        "data-acme"
    ]
    named = {f.api_name: f for f in cockpit.demo.fns.values() if f.api_name}
    checked = 0
    for name, fn in named.items():
        if not str(name).startswith("cockpit."):
            continue
        if not any(getattr(c, "label", None) == "Project" for c in fn.inputs):
            continue
        message = _refusal(bob.predict, *_arguments(cockpit, fn, "pa"), api_name=f"/{name}")
        assert "not in your workspace" in message, name
        checked += 1
    assert checked >= 20
    # An empty project means the configured one, which is Alice's.
    with pytest.raises(AppError, match="not in your workspace"):
        bob.predict("", api_name="/cockpit.read.datasets")

    settings = bob.predict(api_name="/cockpit.read.settings")
    assert [row[3] for row in settings[1]["data"]] == ["key-globex"]


def test_viewers_cannot_write_through_the_api(server: Any, cli_dsn: str) -> None:
    cockpit, client = server
    vera = client("vera")
    writes = [f for f in cockpit.demo.fns.values() if str(f.api_name).startswith("cockpit.write.")]
    assert len(writes) == 8
    for fn in writes:
        args = _arguments(cockpit, fn, "pa")
        message = _refusal(vera.predict, *args, api_name=f"/{fn.api_name}")
        assert "viewer lacks permission" in message, fn.api_name
    assert vera.predict("pa", api_name="/cockpit.read.datasets")["data"]

    message, _ = client("alice").predict(
        "pa", "mine", "", api_name="/cockpit.write.create_dataset"
    )
    assert "Created dataset" in message
    cp = ControlPlane(cli_dsn)
    entries = [
        (a["actor"], a["action"])
        for a in cp.list_audit(cp.get_project("pa")["workspace_id"])
        if a["action"] != "create_user"
    ]
    cp.close()
    assert entries == [("alice", "create_dataset")]


def test_every_listener_checks_the_project(
    load_cockpit: Callable[[], Any], cli_dsn: str
) -> None:
    """Listeners outside the named API are reachable by index, so all are checked."""
    import gradio as gr

    _seed_tenants(cli_dsn)
    cockpit = load_cockpit()
    _as("bob")
    checked = 0
    for fn in cockpit.demo.fns.values():
        if not any(getattr(c, "label", None) == "Project" for c in fn.inputs):
            continue
        args = _arguments(cockpit, fn, "pa")
        if fn.name in ("_open_selected", "_select_dataset"):
            args.append(gr.SelectData(None, {"index": [0, 0], "value": "x", "row_value": ["x"]}))
        if fn.name == "_workspace_projects":
            assert fn.fn(cockpit.cockpit_workspaces()[0][1], "pa")["choices"] == ["pb"]
            continue
        message = _refusal(fn.fn, *args)
        assert message == "skipped" or "not in your workspace" in message, fn.name
        checked += 1
    assert checked > 50


def test_workspaces_and_unregistered_projects(
    load_cockpit: Callable[[], Any], cli_dsn: str
) -> None:
    _seed_tenants(cli_dsn)
    cockpit = load_cockpit()
    cp = ControlPlane(cli_dsn)
    default = cp.create_workspace(slug="default", name="Default")["id"]
    for name, role in (("dora", "admin"), ("mel", "member")):
        users.create(cp, username=name, password="pw", workspace_id=default, role=role)

    _as("bob")
    [(label, bobs)] = cockpit.cockpit_workspaces()
    assert "globex" in label
    assert cockpit.cockpit_workspace_projects(bobs) == ["pb"]
    assert cockpit.cockpit_workspace_projects(default) == []
    # An id nobody registered belongs to the default workspace.
    with pytest.raises(cockpit.CockpitAuthError, match="not in your workspace"):
        cockpit.cockpit_create_dataset("new", "d")
    _as("mel")
    assert cockpit.cockpit_datasets_list("new") == []
    with pytest.raises(cockpit.CockpitAuthError, match="project:create"):
        cockpit.cockpit_create_dataset("new", "d")
    assert "new" not in cp.project_ids()
    _as("dora")
    cockpit.cockpit_create_dataset("new", "d")
    assert cp.get_project("new")["workspace_id"] == default
    cp.close()

    _as("ghost")
    with pytest.raises(cockpit.CockpitAuthError, match="not a user"):
        cockpit.cockpit_datasets_list("pa")


def test_users_added_while_running_open_lock_the_cockpit(
    load_cockpit: Callable[[], Any], cli_dsn: str
) -> None:
    cockpit = load_cockpit()
    assert cockpit.launch_auth() is None
    _as(None)
    assert cockpit.cockpit_datasets_list("pa") == []
    _seed_tenants(cli_dsn)
    with pytest.raises(cockpit.CockpitAuthError, match="restart `hfao up`"):
        cockpit.cockpit_datasets_list("pa")
    with pytest.raises(cockpit.CockpitAuthError):
        cockpit.cockpit_settings_payload()


def test_space_shape_signs_in_with_hugging_face(
    load_cockpit: Callable[[], Any], cli_dsn: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The OAuth round trip needs a real Space; this covers what follows it."""
    import gradio as gr
    from gradio.context import LocalContext
    from starlette.requests import Request

    def buttons(demo: Any) -> int:
        return sum(isinstance(b, gr.LoginButton) for b in demo.blocks.values())

    assert buttons(load_cockpit().demo) == 0
    monkeypatch.setenv("SYSTEM", "spaces")
    monkeypatch.setenv("SPACE_ID", "acme/hfao")
    # Needs gradio[oauth] and the Space's OAUTH_* variables.
    monkeypatch.setattr("gradio.routes.attach_oauth", lambda app: None)
    cockpit = load_cockpit()
    assert buttons(cockpit.demo) == 1

    def sign_in(username: str | None, expires_in: int = 60) -> None:
        profile = {
            "name": username, "preferred_username": username,
            "profile": "https://huggingface.co/x", "picture": "",
        }
        info = {"userinfo": profile, "expires_at": time.time() + expires_in}
        session = {"oauth_info": info} if username else {}
        request = Request({"type": "http", "headers": [], "session": session})
        LocalContext.request.set(gr.Request(request))

    # No password login, no open mode: nobody gets in before a user exists.
    res, launched = _up(cockpit, monkeypatch, "--host", "0.0.0.0")
    assert res.exit_code == 0, res.output
    assert launched[0]["auth"] is None
    sign_in(None)
    with pytest.raises(cockpit.CockpitAuthError, match="Hugging Face"):
        cockpit.cockpit_datasets_list("pa")

    _seed_tenants(cli_dsn)
    sign_in("alice")
    assert [r[1] for r in cockpit.cockpit_datasets_list("pa")] == ["data-acme"]
    with pytest.raises(cockpit.CockpitAuthError, match="not in your workspace"):
        cockpit.cockpit_datasets_list("pb")
    sign_in("alice", expires_in=-1)
    with pytest.raises(cockpit.CockpitAuthError, match="Hugging Face"):
        cockpit.cockpit_datasets_list("pa")
    sign_in("stranger")
    with pytest.raises(cockpit.CockpitAuthError, match="not a user"):
        cockpit.cockpit_datasets_list("pa")
