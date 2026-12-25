"""§16 resolutions for the control plane: Q-26 (Postgres) and Q-39 (users)."""

from __future__ import annotations

import re
import sqlite3
import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import pytest
import yaml
from hfao.storage.control_plane import ControlPlane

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
