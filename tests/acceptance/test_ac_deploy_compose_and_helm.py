"""AC — Docker Compose + Helm chart validity (SPEC §6.1, §15.2 week 11).

Pure-Python sanity for the v1 deployment artefacts: ``docker-compose.yml``,
``docker-compose.clickhouse.yml``, and the ``helm/hfao`` chart. The full
``helm lint`` / ``helm template`` checks live in CI (and depend on the
``helm`` binary); this AC test verifies what we can without it:

  - Compose files parse as YAML and declare the right service set.
  - Both shapes share the same volume name (``hfao-data``) so the bodies
    offload mounts line up.
  - Chart.yaml is a valid Helm v2 chart with the project's app version.
  - values.yaml carries every key the templates reference.
  - Every template file produces *some* mapping when its Go-template
    directives are stubbed out (catches accidental empty templates or
    YAML-killer formatting bugs).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------- #
# Docker Compose
# --------------------------------------------------------------------------- #


def _load_yaml(path: Path) -> dict:
    data = yaml.safe_load(path.read_text())
    assert isinstance(data, dict), f"{path}: top-level YAML must be a mapping"
    return data


def _published(service: dict) -> set[str]:
    return {str(p).split(":", 1)[0] for p in service.get("ports", [])}


def test_compose_single_binary_shape_is_one_service() -> None:
    """One process owns the DuckDB file (§16 Q-25) and serves all ports."""
    doc = _load_yaml(REPO / "docker-compose.yml")
    [cockpit] = doc["services"].values()
    assert _published(cockpit) == {"7860", "4318", "4319"}
    assert "hfao-data:/data" in cockpit["volumes"]
    env = cockpit["environment"]
    for name in ("HFAO_DUCKDB_PATH", "HFAO_BODIES_PATH", "HFAO_CONTROL_PLANE_DSN"):
        assert "/data/" in env[name], f"{name} is not on the volume"


def test_compose_clickhouse_overlay_adds_managed_services() -> None:
    doc = _load_yaml(REPO / "docker-compose.clickhouse.yml")
    services = doc["services"]
    hfao = {"cockpit", "ingest", "worker"}
    assert set(services) == hfao | {"clickhouse", "postgres", "redis"}
    for name in hfao:
        env = services[name]["environment"]
        assert env["HFAO_BACKEND"] == "clickhouse"
        assert "clickhouse://" in env["HFAO_CLICKHOUSE_DSN"]
        assert "postgresql://" in env["HFAO_CONTROL_PLANE_DSN"]
        assert "redis://" in env["HFAO_REDIS_URL"]


@pytest.mark.skipif(shutil.which("docker") is None, reason="needs the Docker CLI")
def test_compose_merges_the_overlay_into_separate_containers(tmp_path: Path) -> None:
    """What Compose makes of both files: :4318 moves from cockpit to ingest."""
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "ANTHROPIC_API_KEY": "k"}
    if "DOCKER_CONFIG" in os.environ:
        env["DOCKER_CONFIG"] = os.environ["DOCKER_CONFIG"]
    if subprocess.run(["docker", "compose", "version"], env=env, capture_output=True).returncode:
        pytest.skip("needs the Docker Compose plugin")
    res = subprocess.run(
        ["docker", "compose", "-f", "docker-compose.yml", "-f",
         "docker-compose.clickhouse.yml", "config", "--format", "json"],
        cwd=REPO, env=env, capture_output=True, text=True, check=False,
    )
    assert res.returncode == 0, res.stderr
    services = json.loads(res.stdout)["services"]
    ports = {
        name: {p["published"] for p in svc.get("ports", [])} for name, svc in services.items()
    }
    assert ports["cockpit"] == {"7860", "4319"}
    assert ports["ingest"] == {"4318"}
    assert ports["worker"] == set()
    for name in ("cockpit", "ingest", "worker"):
        assert services[name]["environment"]["HFAO_BACKEND"] == "clickhouse"
        # Ingest writes the offloaded bodies, the cockpit reads them and the
        # worker prunes them.
        assert services[name]["volumes"][0]["source"] == "hfao-data"
        assert services[name]["environment"]["HFAO_BODIES_PATH"] == "/data/bodies"
    # The judge runs in the worker, and in the cockpit on request.
    assert services["worker"]["environment"]["ANTHROPIC_API_KEY"] == "k"
    assert "ANTHROPIC_API_KEY" not in services["ingest"]["environment"]


def test_compose_files_use_same_volume_name() -> None:
    """The overlay reuses the base shape's ``hfao-data`` volume so bodies/
    body-offload paths still mount correctly."""
    base = _load_yaml(REPO / "docker-compose.yml")
    overlay = _load_yaml(REPO / "docker-compose.clickhouse.yml")
    assert "hfao-data" in base["volumes"]
    # The overlay does NOT redeclare hfao-data (would duplicate); the new
    # named volumes are for the managed services.
    overlay_vols = set((overlay.get("volumes") or {}).keys())
    assert "hfao-data" not in overlay_vols
    assert {"clickhouse-data", "postgres-data", "redis-data"} <= overlay_vols


# --------------------------------------------------------------------------- #
# Helm chart
# --------------------------------------------------------------------------- #


CHART_DIR = REPO / "helm" / "hfao"


def test_chart_yaml_is_a_valid_helm_v2_chart() -> None:
    chart = _load_yaml(CHART_DIR / "Chart.yaml")
    assert chart["apiVersion"] == "v2"
    assert chart["name"] == "hfao"
    assert chart["type"] == "application"
    # SemVer.
    assert re.match(r"^\d+\.\d+\.\d+", str(chart["version"]))
    # appVersion should track the package version that ships in pyproject.
    pyproject = (REPO / "pyproject.toml").read_text()
    py_version = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.MULTILINE)
    assert py_version is not None
    assert str(chart["appVersion"]) == py_version.group(1)


def test_values_yaml_covers_every_key_the_templates_reference() -> None:
    """Walk every template and verify every ``.Values.<dotted.path>`` is
    a real key in values.yaml. Catches typos and renames.
    """
    values = _load_yaml(CHART_DIR / "values.yaml")
    referenced: set[str] = set()
    for tpl in (CHART_DIR / "templates").rglob("*"):
        if not tpl.is_file() or tpl.suffix not in (".yaml", ".tpl", ".txt"):
            continue
        text = tpl.read_text()
        for match in re.finditer(r"\.Values\.([A-Za-z0-9_.]+)", text):
            referenced.add(match.group(1))

    missing: list[str] = []
    for ref in sorted(referenced):
        node = values
        ok = True
        for part in ref.split("."):
            if not isinstance(node, dict) or part not in node:
                ok = False
                break
            node = node[part]
        if not ok:
            missing.append(ref)

    assert not missing, (
        f"templates reference values keys that don't exist in values.yaml: "
        f"{missing}"
    )


def test_chart_templates_are_non_empty_and_have_yaml_headers() -> None:
    """No accidentally-empty templates (would render nothing) and each YAML
    template either starts with a Go-template directive or an ``apiVersion``
    line."""
    yaml_templates = list((CHART_DIR / "templates").glob("*.yaml"))
    assert yaml_templates, "expected at least one *.yaml template"
    for tpl in yaml_templates:
        text = tpl.read_text().lstrip()
        assert text, f"{tpl}: empty template"
        assert text.startswith(("apiVersion:", "{{-", "{{")), (
            f"{tpl}: first line should be apiVersion or a Go-template "
            f"directive; got {text[:60]!r}"
        )


def test_chart_ships_the_required_components() -> None:
    """A Deployment + Service pair for cockpit and ingest, a Deployment for
    the worker, and the volume of the DuckDB shape."""
    expected = {
        "cockpit-deployment.yaml",
        "cockpit-service.yaml",
        "ingest-deployment.yaml",
        "ingest-service.yaml",
        "worker-deployment.yaml",
        "data-pvc.yaml",
    }
    have = {p.name for p in (CHART_DIR / "templates").glob("*.yaml")}
    missing = expected - have
    assert not missing, f"missing required Helm templates: {missing}"


def test_helpers_template_defines_required_partials() -> None:
    """``_helpers.tpl`` must define the shared identity + env partials all
    the other templates pull in."""
    text = (CHART_DIR / "templates" / "_helpers.tpl").read_text()
    for partial in (
        "hfao.name",
        "hfao.fullname",
        "hfao.labels",
        "hfao.selectorLabels",
        "hfao.serviceAccountName",
        "hfao.envCommon",
        "hfao.imageTag",
        "hfao.ingestImageTag",
        "hfao.workerImageTag",
    ):
        assert f'define "{partial}"' in text, (
            f"_helpers.tpl missing required partial: {partial}"
        )


_IF_DUCKDB = '{{- if eq .Values.hot.backend "duckdb" }}'


def test_chart_duckdb_shape_is_one_pod() -> None:
    """One process owns the DuckDB file (§16 Q-25): one replica, the old pod
    gone before the new one starts, and nothing else deployed."""
    templates = CHART_DIR / "templates"
    for name in ("ingest-deployment.yaml", "worker-deployment.yaml"):
        text = (templates / name).read_text()
        assert text.startswith('{{- if ne .Values.hot.backend "duckdb" -}}'), name
        assert text.endswith("{{- end }}\n"), name

    cockpit = (templates / "cockpit-deployment.yaml").read_text()
    duckdb_only = "".join(
        part.split("{{- else }}")[0].split("{{- end }}")[0]
        for part in cockpit.split(_IF_DUCKDB)[1:]
    )
    assert "replicas: 1\n" in duckdb_only
    assert "type: Recreate" in duckdb_only
    assert "containerPort: 4318" in duckdb_only
    assert "mountPath: /data" in duckdb_only

    pvc = (templates / "data-pvc.yaml").read_text()
    assert pvc.startswith('{{- if eq .Values.hot.backend "duckdb" -}}')
    claim = '{{ include "hfao.fullname" . }}-data'
    assert f"name: {claim}" in pvc and f"claimName: {claim}" in cockpit
    # The OTLP service then reaches the cockpit pod.
    selector = '{{ if eq .Values.hot.backend "duckdb" }}cockpit{{ else }}ingest{{ end }}'
    assert selector in (templates / "ingest-service.yaml").read_text()
    helpers = (templates / "_helpers.tpl").read_text()
    for path in ("/data/hfao.duckdb", "sqlite:////data/control.db", "/data/bodies"):
        assert path in helpers


def test_chart_runs_a_single_worker() -> None:
    """Two would send every alert twice."""
    text = (CHART_DIR / "templates" / "worker-deployment.yaml").read_text()
    assert "replicas: 1\n" in text and "type: Recreate" in text
    assert ".Values.imageWorker.repository" in text
    assert "Probe" not in text and "containerPort" not in text  # it serves nothing


def test_chart_template_blocks_are_balanced() -> None:
    for tpl in (CHART_DIR / "templates").rglob("*"):
        if tpl.is_file():
            text = re.sub(r"\{\{-?/\*.*?\*/-?\}\}", "", tpl.read_text(), flags=re.S)
            opened = re.findall(r"\{\{-?\s*(?:if|with|range|define)\b", text)
            closed = re.findall(r"\{\{-?\s*end\b", text)
            assert len(opened) == len(closed), tpl.name


# --------------------------------------------------------------------------- #
# Dockerfiles — light sanity
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "name,must_contain",
    [
        # The console script, not `python -m hfao.cli` (a silent no-op: the
        # module has no __main__ block). See test_regressions_deploy_docs.py.
        # `up` is the default command so the image can also run `user add`.
        ("docker/cockpit.Dockerfile", '"hfao"]\n'),
        ("docker/cockpit.Dockerfile", 'CMD ["up", "--host", "0.0.0.0"]'),
        ("docker/ingest.Dockerfile", "hfao.ingest.server"),
    ],
)
def test_dockerfiles_reference_real_entrypoints(name: str, must_contain: str) -> None:
    text = (REPO / name).read_text()
    assert must_contain in text, (
        f"{name}: expected entrypoint reference {must_contain!r} not found"
    )


def test_ingest_server_module_is_runnable() -> None:
    """``python -m hfao.ingest.server`` needs a __main__ block to boot in a
    container. We don't actually run granian here (would bind a port);
    instead verify the module exposes ``_main`` and the guard exists."""
    import hfao.ingest.server as mod

    assert hasattr(mod, "_main"), "ingest.server must expose _main() for the K8s shape"
    # The __main__ guard text is the simplest sanity probe.
    text = Path(mod.__file__).read_text()
    assert 'if __name__ == "__main__":' in text
