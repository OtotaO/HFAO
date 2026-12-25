"""Doc-drift regressions: the docs must describe the tree as it is.

Each test failed against the docs as they stood before the docs refresh that
introduced this file and passes after it. Most pin a statement in docs/ or
README.md to the code behaviour it describes (SPEC §15.3 rule 2: the docs may
not silently disagree with the code), by running the page's own snippet or
the command it quotes.
"""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import io
import json
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from hfao.cli import app as cli_app
from hfao.config import HFAOConfig
from hfao.ingest.buffer import MemoryBuffer
from hfao.ingest.server import create_app
from hfao.schema.events import Observation
from hfao.storage.duckdb_backend import DuckDBBackend
from starlette.testclient import TestClient
from typer.testing import CliRunner

REPO = Path(__file__).resolve().parents[2]
DOCS = REPO / "docs"

# --------------------------------------------------------------------------- #
# Snippet pages: run every ```python block of a page in one namespace and
# compare stdout with the ```text block that follows each of them.
# --------------------------------------------------------------------------- #

_FENCE = re.compile(r"^```(\w+)\n(.*?)^```", re.MULTILINE | re.DOTALL)


def _run_page(*pages: str) -> tuple[str, str]:
    blocks: list[tuple[str, str]] = []
    for page in pages:
        blocks.extend(_FENCE.findall((DOCS / page).read_text(encoding="utf-8")))
    code: list[str] = []
    expected: list[str] = []
    for i, (lang, body) in enumerate(blocks):
        if lang != "python":
            continue
        code.append(body)
        if i + 1 < len(blocks) and blocks[i + 1][0] == "text":
            expected.append(blocks[i + 1][1])
    out = io.StringIO()
    namespace: dict[str, Any] = {"__name__": "__docs__"}
    with contextlib.redirect_stdout(out):
        exec(compile("\n".join(code), "+".join(pages), "exec"), namespace)  # noqa: S102
    return out.getvalue(), "".join(expected)


@pytest.mark.parametrize(
    "pages",
    [
        ("auth.md",),
        ("evals.md",),
        ("experiments.md",),
        ("ingest.md",),
        ("cost.md", "monitors.md"),
        ("causal/index.md",),
        ("concepts/data-model.md",),
    ],
    ids=lambda p: "+".join(p),
)
def test_doc_snippets_print_what_the_page_shows(
    pages: tuple[str, ...], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    for var in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "HF_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    got, expected = _run_page(*pages)
    assert got == expected


def test_calibration_doc_reports_true_rmse() -> None:
    got, _ = _run_page("evals.md")
    assert "3 0.1667 0.1732" in got
    text = (DOCS / "evals.md").read_text(encoding="utf-8")
    assert "does not measure latency" not in text
    assert "population standard deviation" not in text


# --------------------------------------------------------------------------- #
# Ingest: the documented OTLP/HTTP reply, hex ids and prompt fields (§5.1)
# --------------------------------------------------------------------------- #

_TRACE_HEX = "5b8efff798038103d269b633813fc60c"
_SPAN_HEX = "eee19b7ec3c1b174"


@pytest.fixture
def ingest(tmp_path: Path) -> Iterator[tuple[TestClient, MemoryBuffer]]:
    backend = DuckDBBackend(":memory:")
    backend.init_schema()
    buffer = MemoryBuffer()
    cfg = HFAOConfig(project="docs", bodies_path=str(tmp_path / "bodies"))
    with TestClient(create_app(backend=backend, buffer=buffer, config=cfg)) as client:
        yield client, buffer


def _attr(key: str, value: str | int) -> dict[str, Any]:
    if isinstance(value, int):
        return {"key": key, "value": {"intValue": str(value)}}
    return {"key": key, "value": {"stringValue": value}}


def test_ingest_doc_json_reply_hex_ids_and_prompt_fields(
    ingest: tuple[TestClient, MemoryBuffer],
) -> None:
    client, buffer = ingest
    body = {
        "resourceSpans": [
            {
                "resource": {"attributes": [_attr("hfao.project_id", "docs")]},
                "scopeSpans": [
                    {
                        "spans": [
                            {
                                "traceId": _TRACE_HEX,
                                "spanId": _SPAN_HEX,
                                "name": "chat",
                                "startTimeUnixNano": "1700000000000000000",
                                "endTimeUnixNano": "1700000000100000000",
                                "attributes": [
                                    _attr("gen_ai.operation.name", "chat"),
                                    _attr("hfao.prompt.name", "weather-answer"),
                                    _attr("hfao.prompt.version", 3),
                                    _attr("hfao.prompt.label", "production"),
                                ],
                            }
                        ]
                    }
                ],
            }
        ]
    }
    r = client.post(
        "/v1/traces",
        content=json.dumps(body).encode(),
        headers={"content-type": "application/json"},
    )
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/json")
    assert r.json() == {}
    obs: list[Observation] = []
    while True:
        o, _ = buffer.drain(timeout=0.05)
        if not o:
            break
        obs.extend(o)
    [o] = obs
    assert (o.trace_id, o.observation_id) == (_TRACE_HEX, _SPAN_HEX)
    assert (o.prompt_name, o.prompt_version, o.prompt_label) == (
        "weather-answer",
        3,
        "production",
    )
    text = (DOCS / "ingest.md").read_text(encoding="utf-8")
    assert '"accepted"' not in text
    assert "as base64" not in text
    assert "attributes written by `hfao.prompt()` are not read" not in text


# --------------------------------------------------------------------------- #
# CLI statements in known-limitations / configuration / storage / README
# --------------------------------------------------------------------------- #


def test_python_m_hfao_cli_runs() -> None:
    out = subprocess.run(
        [sys.executable, "-m", "hfao.cli", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.startswith("hfao ")


def test_migrate_default_control_plane_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HFAO_CONTROL_PLANE_DSN", raising=False)
    monkeypatch.delenv("HFAO_DUCKDB_PATH", raising=False)
    monkeypatch.setenv("HFAO_BACKEND", "duckdb")
    result = CliRunner().invoke(cli_app, ["migrate"])
    assert result.exit_code == 0, result.output
    assert "dsn=sqlite:///data/control.db" in result.output
    assert (tmp_path / "data" / "control.db").is_file()
    assert not (tmp_path / "hfao-control.db").exists()


def test_parquet_export_from_only_and_local_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HFAO_BACKEND", "duckdb")
    monkeypatch.setenv("HFAO_DUCKDB_PATH", str(tmp_path / "db.duckdb"))
    out = tmp_path / "out"
    result = CliRunner().invoke(cli_app, ["parquet", "export", "--from", "2026-12-01", str(out)])
    assert result.exit_code == 0, result.output
    assert "Exported 0 shard(s) from 2026-12-01T00:00:00+00:00" in result.output.replace(
        "\n", " "
    )
    assert not (out / "hfao").exists()


def test_parquet_export_refuses_clickhouse(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HFAO_BACKEND", "clickhouse")
    monkeypatch.setenv("HFAO_CLICKHOUSE_DSN", "clickhouse://localhost:1")
    result = CliRunner().invoke(cli_app, ["parquet", "export", str(tmp_path / "out")])
    assert result.exit_code == 2
    assert "not supported with" in result.output


_STALE: dict[str, tuple[str, ...]] = {
    "known-limitations.md": (
        "hfao-control.db",
        'if __name__ == "__main__"',
        "can't compare offset-naive",
        "Failure trigger checks status only",
        "Judge selection does not fall back",
        "do not round-trip",
        "Wilcoxon p-values use a normal approximation",
        "always\nopen DuckDB",
        '"Add to dataset"',
        "37 tools",
    ),
    "reference/configuration.md": ("hfao-control.db", "always use DuckDB", "is not gated"),
    "storage.md": ("always open DuckDB",),
    "retention.md": ("accepted but ignored", "always opens the DuckDB"),
    "monitors.md": ("counts as 0", "regardless\nof each monitor", "no de-duplication or cool-down"),
    "causal/index.md": (
        "does not check scores",
        "first entry always wins",
        "Stage 2 runs after Stages 1 and 3",
    ),
    "experiments.md": ("export the per-run scores if you need an exact",),
    "mcp.md": ("unknown project:",),
    "cockpit.md": ("37 tools", "`_list`", 'no "Add to dataset"'),
    "auth.md": ("a `viewer` key can call the write tools", "There is no users table"),
    "cost.md": ("leaves `cost` empty",),
    "ingest.md": ("There is **no authentication**", "parsed but has"),
}


@pytest.mark.parametrize("page", sorted(_STALE))
def test_docs_do_not_repeat_fixed_limitations(page: str) -> None:
    text = (DOCS / page).read_text(encoding="utf-8")
    for phrase in _STALE[page]:
        assert phrase not in text, f"{page} still says {phrase!r}"


def test_readme_matches_cockpit_and_parquet_export() -> None:
    text = (REPO / "README.md").read_text(encoding="utf-8")
    assert 'no "Add to dataset" button' not in text
    assert "Pass both `--from` and `--to`" not in text
    assert "under `hfao/v1/events/project_id=" not in text


def test_no_resolved_question_is_called_pending() -> None:
    """SPEC §16.1 resolved Q-22 to Q-61; the pages said "pending" or "open"."""
    spec = (REPO / "SPEC.md").read_text(encoding="utf-8")
    resolved = set(re.findall(r"^- \*\*(Q-\d+) resolved", spec, re.MULTILINE))
    for path in (REPO / "README.md", REPO / "CHANGELOG.md", *DOCS.rglob("*.md")):
        flat = " ".join(path.read_text(encoding="utf-8").split())
        called = re.findall(r"(Q-\d+)[^.|)]{0,20}\b(?:pending|open)\b", flat)
        assert not resolved.intersection(called), path


def test_open_questions_table_matches_the_spec() -> None:
    """known-limitations lists every §16 question that has no §16.1 resolution."""
    spec = (REPO / "SPEC.md").read_text(encoding="utf-8")
    page = (DOCS / "known-limitations.md").read_text(encoding="utf-8")
    # Q-21 and older were settled before §16.1 recorded every resolution.
    asked = {q for q in re.findall(r"^\| (Q-\d+) \|", spec, re.MULTILINE) if int(q[2:]) > 21}
    resolved = set(re.findall(r"^- \*\*(Q-\d+) resolved", spec, re.MULTILINE))
    listed = set(re.findall(r"^\| (Q-\d+) \|", page, re.MULTILINE))
    assert listed == asked - resolved


_NO_LONGER_TRUE = (
    "no shipped entrypoint",
    "no shipped command starts",
    "nothing starts the mcp server",
    "/app/hfao.duckdb",
    "does not start it",
    "starts only the cockpit",
    "starts the cockpit only",
    "stop ingest before",
    "stop the ingest server before running cli",
    "no daemon entrypoint",
    "never started",
    "never triggered",
    "hfapimodel",
    # Q-49 to Q-61
    "14,400",
    "no daily limit",
    "--share is not refused",
    "including gen_ai.system.message",
    "do not read bodies back",
    "a number of messages",
)


def test_docs_describe_hfao_up_and_hfao_worker() -> None:
    """§16 Q-25 and Q-28: one process on DuckDB, `hfao worker` on ClickHouse."""
    for path in (REPO / "README.md", *DOCS.rglob("*.md")):
        flat = " ".join(path.read_text(encoding="utf-8").replace("*", "").split()).lower()
        for phrase in _NO_LONGER_TRUE:
            assert phrase not in flat, f"{path.relative_to(REPO)} still says {phrase!r}"


def test_scores_migration_in_the_docs_is_the_tested_one() -> None:
    """§16 Q-27: test_resolutions_storage runs these statements on ClickHouse."""
    page = (DOCS / "storage.md").read_text(encoding="utf-8")
    [sql] = re.findall(r"```sql\n(.*?)```", page, re.DOTALL)
    documented = [" ".join(s.split()) for s in sql.split(";") if s.strip()]
    source = (REPO / "tests/acceptance/test_resolutions_storage.py").read_text(encoding="utf-8")
    [block] = re.findall(r"^_SCORES_MIGRATION = (\(\n.*?^\))", source, re.MULTILINE | re.DOTALL)
    assert documented == list(ast.literal_eval(block))


# --------------------------------------------------------------------------- #
# Cockpit page vs cockpit.py (§10.4)
# --------------------------------------------------------------------------- #


def test_cockpit_doc_lists_every_write_handler() -> None:
    source = (REPO / "apps" / "cockpit" / "cockpit.py").read_text(encoding="utf-8")
    names = sorted(set(re.findall(r'api_name="cockpit\.write\.(\w+)"', source)))
    assert names, "no cockpit.write handlers found"
    doc = (DOCS / "cockpit.md").read_text(encoding="utf-8")
    assert f"{len(names)} `cockpit_write_*` tools" in doc
    for name in names:
        assert name.replace("_", " ") in doc, f"cockpit.md does not mention {name}"


# --------------------------------------------------------------------------- #
# Generated reference pages are fresh
# --------------------------------------------------------------------------- #


def _load_generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "hfao_docs_gen_reference", DOCS / "_gen" / "gen_reference.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_generated_reference_pages_are_fresh() -> None:
    gen = _load_generator()
    hint = "re-run `uv run python docs/_gen/gen_reference.py`"
    cli_md = (DOCS / "reference" / "cli.md").read_text(encoding="utf-8")
    mcp_md = (DOCS / "reference" / "mcp-tools.md").read_text(encoding="utf-8")
    assert gen.render_cli() == cli_md, hint
    assert gen.render_mcp() == mcp_md, hint
