"""Regressions for the deployment artefacts, packaging metadata and docs.

Each test here failed against the tree it was written for and passes after
the matching fix. See the commit that introduced each test for the SPEC
section it cites.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from functools import cache
from importlib.metadata import distributions
from pathlib import Path

import pytest
import yaml
from hfao.cli import app as cli_app
from typer.testing import CliRunner

REPO = Path(__file__).resolve().parents[2]
PKG = REPO / "packages" / "hfao"


# --------------------------------------------------------------------------- #
# Packaging: every module-level third-party import is a declared dependency
# --------------------------------------------------------------------------- #


def _normalize(dist: str) -> str:
    return re.sub(r"[-_.]+", "-", dist).lower()


def _declared_runtime_dists() -> set[str]:
    # tomllib is 3.11+; requires-python is >=3.10, so read the array by hand.
    text = (REPO / "pyproject.toml").read_text()
    block = re.search(r"^dependencies = \[(.*?)^\]", text, re.MULTILINE | re.DOTALL)
    assert block is not None, "pyproject.toml: [project].dependencies not found"
    reqs = re.findall(r'^\s*"([A-Za-z0-9_.\-]+)', block.group(1), re.MULTILINE)
    assert reqs, "pyproject.toml: empty dependency list"
    return {_normalize(r) for r in reqs}


@cache
def _file_owner_index() -> dict[str, str]:
    """Absolute installed file path -> owning distribution name."""
    index: dict[str, str] = {}
    for dist in distributions():
        name = dist.metadata["Name"]
        for f in dist.files or ():
            index[str(Path(dist.locate_file(f)).resolve())] = _normalize(name)
    return index


def _owning_dist(module: str) -> str | None:
    """Distribution that ships ``module`` (handles namespace packages such as
    ``google.protobuf`` and ``opentelemetry.proto``)."""
    parts = module.split(".")
    for depth in range(len(parts), 0, -1):
        try:
            spec = importlib.util.find_spec(".".join(parts[:depth]))
        except ModuleNotFoundError:  # ``from pkg import attr``: attr is no module
            continue
        if spec is None or spec.origin in (None, "namespace"):
            continue
        return _file_owner_index().get(str(Path(spec.origin).resolve()))
    return None


def _module_level_imports(path: Path) -> set[str]:
    """Imports executed when the module is imported: top-level statements
    only (function bodies and ``try: ... except ImportError`` guards are
    lazy/optional by construction). ``from pkg import name`` yields
    ``pkg.name`` so namespace packages (``from opentelemetry import trace``)
    resolve to the distribution that ships the submodule."""
    tree = ast.parse(path.read_text())
    mods: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            mods.update(f"{node.module}.{a.name}" for a in node.names)
    return {
        m
        for m in mods
        if m.split(".")[0] not in sys.stdlib_module_names and m.split(".")[0] != "hfao"
    }


def test_every_module_level_import_is_a_declared_dependency() -> None:
    """A clean ``pip install hfao`` crashed on ``import zstandard``: the code
    imported zstandard, typer, rich, starlette, jwt and google.protobuf
    directly but pyproject only got them transitively (§15.3 rule 7)."""
    declared = _declared_runtime_dists()
    undeclared: list[str] = []
    for path in sorted(PKG.rglob("*.py")):
        for mod in sorted(_module_level_imports(path)):
            owner = _owning_dist(mod)
            assert owner is not None, f"{path}: cannot resolve installed module {mod!r}"
            # fastmcp ships its code in fastmcp-slim, which it pins: declaring the
            # distribution named like the package is enough.
            if owner not in declared and mod.split(".")[0] not in declared:
                undeclared.append(f"{path.relative_to(REPO)}: {mod} (from {owner})")
    assert not undeclared, (
        "imported at module level but not in [project.dependencies]:\n  "
        + "\n  ".join(undeclared)
    )


# --------------------------------------------------------------------------- #
# Dockerfiles: the project builds from what each image has copied, and every
# entrypoint actually runs something
# --------------------------------------------------------------------------- #

PY_DOCKERFILES = ("cockpit", "ingest", "worker")


def _instructions(dockerfile: Path) -> list[tuple[str, str]]:
    """(INSTRUCTION, args) pairs with line continuations joined."""
    text = re.sub(r"\\\n", " ", dockerfile.read_text())
    out: list[tuple[str, str]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        op, _, args = line.partition(" ")
        out.append((op.upper(), args.strip()))
    return out


def _entrypoint(dockerfile: Path) -> list[str]:
    eps = [args for op, args in _instructions(dockerfile) if op == "ENTRYPOINT"]
    assert len(eps) == 1, f"{dockerfile.name}: expected exactly one ENTRYPOINT"
    argv = json.loads(eps[0])
    assert isinstance(argv, list)
    for op, args in _instructions(dockerfile):  # default arguments, if any
        if op == "CMD":
            argv += json.loads(args)
    return [str(a) for a in argv]


@pytest.mark.parametrize("name", PY_DOCKERFILES)
def test_dockerfile_project_install_has_its_build_inputs(name: str, tmp_path: Path) -> None:
    """Every image ran `uv sync` (which builds hfao) after copying only
    pyproject.toml + uv.lock, so hatchling failed with "Readme file does not
    exist: README.md" and no image could be built (SPEC §6.1, §14.2).

    Replays the build context each project-installing `uv sync` sees and
    builds the wheel there."""
    dockerfile = REPO / "docker" / f"{name}.Dockerfile"
    copied: list[str] = []
    project_installs = 0
    for op, args in _instructions(dockerfile):
        if op == "COPY":
            *srcs, _dest = args.split()
            copied.extend(s for s in srcs if not s.startswith("--"))
        elif op == "RUN" and "uv sync" in args and "--no-install-project" not in args:
            project_installs += 1
            ctx = tmp_path / f"ctx{project_installs}"
            ctx.mkdir()
            for src in copied:
                s, d = REPO / src, ctx / src
                if s.is_dir():
                    shutil.copytree(
                        s, d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
                    )
                else:
                    d.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(s, d)
            res = subprocess.run(
                ["uv", "build", "--wheel", "--out-dir", str(tmp_path / "dist"), str(ctx)],
                capture_output=True,
                text=True,
                timeout=300,
            )
            assert res.returncode == 0, (
                f"{dockerfile.name}: `{args}` cannot build hfao from the files "
                f"copied so far ({copied}):\n{res.stderr[-2000:]}"
            )
    assert project_installs >= 1, f"{dockerfile.name}: never installs the project"


@pytest.mark.parametrize("name", PY_DOCKERFILES)
def test_dockerfile_entrypoint_does_not_resync(name: str) -> None:
    """A bare `uv run` re-syncs (and rebuilds) the project at container start."""
    argv = _entrypoint(REPO / "docker" / f"{name}.Dockerfile")
    if argv[:2] == ["uv", "run"]:
        assert "--no-sync" in argv, f"{name}: `uv run` without --no-sync: {argv}"


def _strip_uv_run(argv: list[str]) -> list[str]:
    if argv[:2] != ["uv", "run"]:
        return argv
    rest = argv[2:]
    while rest and rest[0].startswith("--"):
        rest = rest[1:]
    return rest


@pytest.mark.parametrize("name", ["cockpit", "ingest"])
def test_dockerfile_entrypoint_runs_a_real_command(name: str) -> None:
    """The cockpit image ran `python -m hfao.cli up`; cli.py has no
    `__main__` block, so the container printed nothing, exited 0 and
    restart-looped without ever serving :7860 (SPEC §10.1)."""
    cmd = _strip_uv_run(_entrypoint(REPO / "docker" / f"{name}.Dockerfile"))
    if cmd[:2] == ["python", "-m"]:
        spec = importlib.util.find_spec(cmd[2])
        assert spec is not None and spec.origin is not None, cmd
        assert 'if __name__ == "__main__":' in Path(spec.origin).read_text(), (
            f"{name}: `python -m {cmd[2]}` is a silent no-op (no __main__ block)"
        )
    else:
        assert cmd[0] == "hfao", f"{name}: unexpected entrypoint {cmd}"
        res = CliRunner().invoke(cli_app, [*cmd[1:], "--help"])
        assert res.exit_code == 0, f"{name}: `{' '.join(cmd)}` is not a CLI command"


@pytest.mark.xfail(
    strict=True,
    reason="`hfao worker` does not exist: SPEC §16 Q-28 (where workers run) is pending",
)
def test_worker_dockerfile_entrypoint_is_a_real_command() -> None:
    cmd = _strip_uv_run(_entrypoint(REPO / "docker" / "worker.Dockerfile"))
    assert cmd[0] == "hfao"
    res = CliRunner().invoke(cli_app, [*cmd[1:], "--help"])
    assert res.exit_code == 0


# --------------------------------------------------------------------------- #
# Compose overlay + Helm chart
# --------------------------------------------------------------------------- #

CHART = REPO / "helm" / "hfao"
_HTTP_CH_PORTS = {8123, 8443}


def _yaml(path: Path) -> dict:
    data = yaml.safe_load(path.read_text())
    assert isinstance(data, dict)
    return data


def test_compose_clickhouse_dsn_uses_the_http_port() -> None:
    """The overlay pointed HFAO_CLICKHOUSE_DSN at :9000 (native protocol);
    clickhouse-connect speaks HTTP, so every connect failed (SPEC §6.1)."""
    from hfao.storage.clickhouse_backend import parse_dsn

    services = _yaml(REPO / "docker-compose.clickhouse.yml")["services"]
    dsns = [
        svc["environment"]["HFAO_CLICKHOUSE_DSN"]
        for svc in services.values()
        if "HFAO_CLICKHOUSE_DSN" in (svc.get("environment") or {})
    ]
    assert dsns
    for dsn in dsns:
        assert parse_dsn(dsn)["port"] in _HTTP_CH_PORTS, dsn


def test_helm_clickhouse_dsn_example_uses_the_http_port() -> None:
    text = (CHART / "values.yaml").read_text()
    examples = re.findall(r"clickhouses?://\S+", text)
    assert examples, "values.yaml: no ClickHouse DSN example"
    for dsn in examples:
        port = re.search(r"@[^:/]+:(\d+)", dsn)
        if port is None:  # prose mention such as "clickhouses://...:8443"
            continue
        assert int(port.group(1)) in _HTTP_CH_PORTS, dsn


def test_compose_overlay_waits_for_healthy_backends() -> None:
    """ingest runs init_schema() at boot; `service_started` raced ClickHouse."""
    services = _yaml(REPO / "docker-compose.clickhouse.yml")["services"]
    for dep in ("clickhouse", "postgres", "redis"):
        assert "healthcheck" in services[dep], f"{dep}: no healthcheck"
    for svc in ("cockpit", "ingest"):
        for dep, cond in services[svc]["depends_on"].items():
            assert cond == {"condition": "service_healthy"}, (svc, dep, cond)


def test_helm_ingress_routes_both_otlp_endpoints_to_ingest() -> None:
    """Only /v1/traces was routed; /v1/logs (SPEC §5.1) fell through to the
    cockpit."""
    hosts = _yaml(CHART / "values.yaml")["ingress"]["hosts"]
    routed = {(p["path"], p["service"]) for h in hosts for p in h["paths"]}
    assert ("/v1/traces", "ingest") in routed
    assert ("/v1/logs", "ingest") in routed or ("/v1", "ingest") in routed


def test_helm_ingest_probes_check_health_endpoint() -> None:
    """tcpSocket probes reported a pod Ready while it answered 500 to every
    request; probe the app's GET /health instead."""
    text = (CHART / "templates" / "ingest-deployment.yaml").read_text()
    assert "tcpSocket" not in text
    assert text.count("path: /health") == 2


def test_helm_ingest_pull_policy_is_configurable() -> None:
    text = (CHART / "templates" / "ingest-deployment.yaml").read_text()
    assert ".Values.imageIngest.pullPolicy" in text


def test_helm_bodies_path_example_is_a_local_path() -> None:
    """values.yaml suggested `s3://hfao-bodies/`; LocalBodyStore is the only
    body store (§16 Q-6) and wrote to a pod-local directory named `s3:`."""
    bodies = re.search(
        r"^bodies:\n\s+path: \"\"\s+# e\.g\. (\S+)",
        (CHART / "values.yaml").read_text(),
        re.MULTILINE,
    )
    assert bodies is not None, "values.yaml: bodies.path example not found"
    assert "://" not in bodies.group(1), bodies.group(1)


# --------------------------------------------------------------------------- #
# CI gates (SPEC §14.1, §14.2)
# --------------------------------------------------------------------------- #

_HARD_GATE = (
    "uv run pytest tests/acceptance --strict-markers -v "
    "--cov=packages/hfao --cov-fail-under=80"
)
_WORKFLOW = REPO / ".github" / "workflows" / "test.yml"


def _ci_runs() -> list[str]:
    return [
        " ".join(str(step["run"]).split())
        for job in _yaml(_WORKFLOW)["jobs"].values()
        for step in job.get("steps") or []
        if isinstance(step, dict) and "run" in step
    ]


def test_ci_runs_the_spec_coverage_hard_gate() -> None:
    """test.yml ran `pytest tests/acceptance -v` with no coverage gate."""
    pytest_runs = [r for r in _ci_runs() if "pytest" in r]
    assert pytest_runs, "test.yml runs no pytest step"
    assert _HARD_GATE in pytest_runs, pytest_runs


def test_ci_builds_every_python_image() -> None:
    """No workflow built the Docker images, so Dockerfiles that could not
    build stayed green (SPEC §14.2)."""
    builds = " ".join(r for r in _ci_runs() if "docker build" in r)
    assert builds, "test.yml has no docker build step"
    matrix = {
        str(img)
        for job in _yaml(_WORKFLOW)["jobs"].values()
        for img in ((job.get("strategy") or {}).get("matrix") or {}).get("image", [])
    }
    templated = "docker/${{ matrix.image }}.Dockerfile" in builds
    for name in PY_DOCKERFILES:
        assert f"docker/{name}.Dockerfile" in builds or (templated and name in matrix), (
            f"no CI build for docker/{name}.Dockerfile"
        )


# --------------------------------------------------------------------------- #
# README / CHANGELOG say what the tree does
# --------------------------------------------------------------------------- #

README = REPO / "README.md"
CHANGELOG = REPO / "CHANGELOG.md"


def _code_blocks(text: str) -> list[str]:
    return re.findall(r"```[a-z]*\n(.*?)```", text, re.DOTALL)


def _wheel_packages() -> list[str]:
    text = (REPO / "pyproject.toml").read_text()
    block = re.search(
        r"^\[tool\.hatch\.build\.targets\.wheel\]\s*\npackages = \[(.*?)\]",
        text,
        re.MULTILINE | re.DOTALL,
    )
    assert block is not None
    return re.findall(r'"([^"]+)"', block.group(1))


def test_readme_quickstart_does_not_promise_a_pip_install() -> None:
    """README's quickstart was `pip install hfao && hfao up`; the wheel does
    not ship apps/ (the cockpit `hfao up` imports) and nothing is published."""
    if any(p == "apps" or p.startswith("apps/") for p in _wheel_packages()):
        pytest.skip("the wheel ships the cockpit; a pip quickstart could work")
    for block in _code_blocks(README.read_text()):
        for line in block.splitlines():
            cmd = line.split("#", 1)[0]
            assert not re.search(r"\bpip install hfao\b", cmd), line


def test_readme_clickhouse_compose_command_uses_the_overlay() -> None:
    """README listed `docker compose up` as the ClickHouse + Postgres shape;
    that command boots the DuckDB base file."""
    rows = [
        line
        for line in README.read_text().splitlines()
        if "docker compose" in line and "ClickHouse" in line
    ]
    assert rows, "README: no ClickHouse Compose shape listed"
    for row in rows:
        assert "docker-compose.clickhouse.yml" in row, row


def test_readme_warm_tier_does_not_claim_a_ducklake_catalog() -> None:
    """No DuckLake catalog is written (storage/ducklake_warm.py is empty;
    SPEC §16 Q-13 defers it to v1.1)."""
    assert "via the standard DuckLake catalog" not in README.read_text()


def test_changelog_does_not_mark_an_untagged_version_released() -> None:
    """CHANGELOG dated [1.0.0] as a "First public, installable cut" while
    README says nothing has been tagged or published."""
    readme = README.read_text()
    if "No version has been tagged, released or published yet" not in readme:
        pytest.skip("README no longer says nothing is released")
    for heading in re.findall(r"^## \[(\d+\.\d+\.\d+)\](.*)$", CHANGELOG.read_text(), re.M):
        version, rest = heading
        assert "unreleased" in rest.lower() or "not tagged" in rest.lower(), (
            f"CHANGELOG [{version}] reads as released: {rest!r}"
        )


def test_changelog_references_no_missing_runbook() -> None:
    text = CHANGELOG.read_text()
    if re.search(r"see the release runbook", text):
        assert list(REPO.rglob("*runbook*")), "CHANGELOG cites a runbook that does not exist"


# --------------------------------------------------------------------------- #
# README quickstart and the DuckDB Compose shape describe what really happens
# --------------------------------------------------------------------------- #


def _readme_section(heading: str) -> str:
    text = README.read_text()
    start = text.index(f"\n## {heading}\n")
    end = text.find("\n## ", start + 1)
    return text[start : end if end != -1 else len(text)]


def test_readme_quickstart_does_not_run_ingest_and_cockpit_on_one_duckdb_at_once() -> None:
    """The Quickstart ran `hfao up` and `python -m hfao.ingest.server` side by
    side with no HFAO_DUCKDB_PATH: ingest opened /data/hfao.duckdb (absent on a
    dev machine), the cockpit fell back to ./hfao.duckdb, and with one shared
    path the cockpit's per-call connect hits the lock ingest holds. SPEC §6.1,
    Appendix A; ownership is SPEC §16 Q-25 (pending)."""
    section = _readme_section("Quickstart")
    quick = section.split("\n### ", 1)[0]
    lines = [
        line.split("#", 1)[0].strip()
        for block in _code_blocks(quick)
        for line in block.splitlines()
    ]
    lines = [ln for ln in lines if ln]
    ingest_at = [i for i, ln in enumerate(lines) if "hfao.ingest.server" in ln]
    up_at = [i for i, ln in enumerate(lines) if re.search(r"\bhfao up\b", ln)]
    if ingest_at:
        export_at = [
            i for i, ln in enumerate(lines) if re.match(r"(export\s+)?HFAO_DUCKDB_PATH=", ln)
        ]
        assert export_at and export_at[0] < ingest_at[0], (
            "README Quickstart starts ingest on the /data default DuckDB path"
        )
    if ingest_at and up_at:
        assert up_at[0] > ingest_at[0], "README Quickstart opens the cockpit while ingest runs"
        stops = [i for i, ln in enumerate(lines) if re.match(r"kill\b", ln)]
        assert any(ingest_at[0] < s < up_at[0] for s in stops), (
            "README Quickstart does not stop ingest before opening the cockpit"
        )
    assert "appear in the cockpit within a couple of seconds" not in quick


def _compose_cockpit_duckdb_path(monkeypatch: pytest.MonkeyPatch, cwd: Path) -> str:
    """Path the cockpit really opens under the base compose file's env."""
    import apps.cockpit.cockpit as cockpit

    compose = yaml.safe_load((REPO / "docker-compose.yml").read_text())
    env = compose["services"]["cockpit"]["environment"]
    import msgspec

    monkeypatch.setattr(
        cockpit,
        "CONFIG",
        msgspec.structs.replace(
            cockpit.CONFIG,
            backend=env["HFAO_BACKEND"],
            duckdb_path=env["HFAO_DUCKDB_PATH"],
        ),
    )
    monkeypatch.chdir(cwd)
    opened: list[str] = []

    class _Spy:
        def __init__(self, path: str) -> None:
            opened.append(path)

        def init_schema(self) -> None:
            return None

        def close(self) -> None:
            return None

    monkeypatch.setattr(cockpit, "DuckDBBackend", _Spy)
    with cockpit._open_backend():  # pyright: ignore[reportPrivateUsage]
        pass
    return opened[0]


def test_duckdb_compose_docs_describe_the_cockpit_path_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """docker-compose.yml, README and docs said both containers open one DuckDB
    file and the second fails on its lock. The cockpit swaps the Appendix A
    default /data/hfao.duckdb for ./hfao.duckdb (WORKDIR /app), so it reads an
    empty file off the volume instead. SPEC §6.1, Appendix A, §16 Q-25."""
    compose = yaml.safe_load((REPO / "docker-compose.yml").read_text())
    ingest_path = compose["services"]["ingest"]["environment"]["HFAO_DUCKDB_PATH"]
    cockpit_path = _compose_cockpit_duckdb_path(monkeypatch, tmp_path)
    if cockpit_path == ingest_path:
        pytest.skip("the cockpit opens the ingest file; a lock conflict is the real failure")
    docs = {
        "docker-compose.yml": (REPO / "docker-compose.yml").read_text(),
        "README.md": README.read_text(),
        "docs/known-limitations.md": (REPO / "docs/known-limitations.md").read_text(),
        "docs/storage.md": (REPO / "docs/storage.md").read_text(),
    }
    for name, text in docs.items():
        flat = " ".join(re.sub(r"^#\s?", "", text, flags=re.M).split())
        assert "second opener fails" not in flat, name
        assert "file-lock conflict between its two containers" not in flat, name
        assert "mounts one DuckDB file into both" not in flat, name
    for name in ("docker-compose.yml", "docs/known-limitations.md"):
        assert "/app/hfao.duckdb" in docs[name], f"{name}: cockpit path fallback undocumented"
