"""Regression tests — SDK / instrumentations / CLI defects (sdk-instr-cli).

Each test reproduces a confirmed defect and fails on the pre-fix code.
CLI tests run the Typer app in-process with tmp-path storage; SDK tests
use an in-memory OTel exporter.
"""

from __future__ import annotations

import os
import random
import subprocess
import sys
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import hfao
import pytest
from hfao.cli import _duckdb_path_for, _export_duckdb_parquet, _synthetic_span, app
from hfao.config import HFAOConfig
from hfao.ingest.normalize import normalize, normalize_scores
from hfao.ingest.otlp_http import parse_traces
from hfao.schema.otlp import Span as OtlpSpan
from hfao.schema.otlp import SpanEvent
from hfao.sdk.context import HFAOContext
from hfao.storage.control_plane import ControlPlane
from hfao.storage.duckdb_backend import DuckDBBackend
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from typer.testing import CliRunner

_PKG_ROOT = Path(__file__).resolve().parents[2] / "packages"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _write_spans(
    db: Path,
    project_id: str,
    n: int,
    *,
    now: datetime | None = None,
    operation: str | None = None,
    model: str | None = None,
    conversation_id: str | None = None,
) -> None:
    backend = DuckDBBackend(str(db))
    backend.init_schema()
    try:
        rng = random.Random(7)
        for _ in range(n):
            span = _synthetic_span(
                project_id=project_id,
                rng=rng,
                now=now,
                operation=operation,
                model=model,
            )
            if conversation_id is not None:
                span.attributes["gen_ai.conversation.id"] = conversation_id
            backend.write_events(normalize(span, default_project_id=project_id))
    finally:
        backend.close()


def _count_events(db: Path, project_id: str) -> int:
    backend = DuckDBBackend(str(db))
    try:
        rows = backend.execute_readonly_sql(
            project_id, "SELECT count() AS n FROM events_current"
        )
        return int(rows[0]["n"])
    finally:
        backend.close()


def _control_plane_with(dsn: str, *projects: str) -> None:
    cp = ControlPlane(dsn)
    cp.init_schema()
    ws = cp.create_workspace(slug="default", name="Default")
    for pid in projects:
        cp.create_project_with_id(
            project_id=pid, workspace_id=ws["id"], slug=pid, name=pid
        )
    cp.close()


@pytest.fixture
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """cwd = tmp_path and no HFAO_* storage env leaking from the host."""
    for key in list(os.environ):
        if key.startswith("HFAO_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COLUMNS", "240")
    return tmp_path


# ---------------------------------------------------------------------------
# CLI: `python -m hfao.cli` entrypoint (finding 0)
# ---------------------------------------------------------------------------


def test_python_dash_m_hfao_cli_runs_the_app() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(_PKG_ROOT), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    version = subprocess.run(
        [sys.executable, "-m", "hfao.cli", "--version"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert version.returncode == 0, version.stderr
    assert version.stdout.startswith("hfao "), version.stdout

    up_help = subprocess.run(
        [sys.executable, "-m", "hfao.cli", "up", "--help"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert up_help.returncode == 0, up_help.stderr
    assert "Usage" in up_help.stdout


# ---------------------------------------------------------------------------
# CLI: retention run --project scoping (finding 1)
# ---------------------------------------------------------------------------


def test_retention_run_project_option_only_purges_that_project(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = isolated_env / "hfao.duckdb"
    dsn = f"sqlite:///{isolated_env / 'cp.db'}"
    monkeypatch.setenv("HFAO_DUCKDB_PATH", str(db))
    monkeypatch.setenv("HFAO_CONTROL_PLANE_DSN", dsn)
    monkeypatch.setenv("HFAO_BODIES_PATH", str(isolated_env / "bodies"))

    old = datetime.now(timezone.utc) - timedelta(days=10)
    _write_spans(db, "projA", 3, now=old)
    _write_spans(db, "projB", 3, now=old)
    _control_plane_with(dsn, "projA", "projB")

    # Old body files for both projects.
    for pid in ("projA", "projB"):
        f = isolated_env / "bodies" / pid / "old.json"
        f.parent.mkdir(parents=True)
        f.write_text("{}")
        ts = old.timestamp()
        os.utime(f, (ts, ts))

    runner = CliRunner()
    for pid in ("projA", "projB"):
        r = runner.invoke(
            app, ["retention", "set", pid, "--hot-days", "1", "--bodies-days", "1"]
        )
        assert r.exit_code == 0, r.stdout

    run = runner.invoke(app, ["retention", "run", "--project", "projA"])
    assert run.exit_code == 0, run.stdout
    assert "projB" not in run.stdout

    assert _count_events(db, "projA") == 0
    assert _count_events(db, "projB") == 3, "projB must not be purged"
    assert not (isolated_env / "bodies" / "projA" / "old.json").exists()
    assert (isolated_env / "bodies" / "projB" / "old.json").exists()


def test_retention_set_unknown_project_is_actionable(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HFAO_CONTROL_PLANE_DSN", f"sqlite:///{isolated_env / 'cp.db'}")
    r = CliRunner().invoke(app, ["retention", "set", "ghost"])
    assert r.exit_code == 1, repr(r.exception)
    assert isinstance(r.exception, SystemExit), repr(r.exception)
    assert "does not exist" in r.output


# ---------------------------------------------------------------------------
# CLI: storage resolution (finding 8)
# ---------------------------------------------------------------------------


def test_explicit_duckdb_path_is_honoured(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HFAO_DUCKDB_PATH", "/data/hfao.duckdb")
    assert _duckdb_path_for(HFAOConfig.from_env()) == "/data/hfao.duckdb"
    monkeypatch.delenv("HFAO_DUCKDB_PATH")
    assert _duckdb_path_for(HFAOConfig.from_env()) == str(
        isolated_env / "hfao.duckdb"
    )


def test_clickhouse_backend_without_dsn_fails_and_creates_no_duckdb(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HFAO_BACKEND", "clickhouse")
    for cmd in (["migrate"], ["query", "2"], ["seed", "-n", "1"]):
        r = CliRunner().invoke(app, cmd)
        assert r.exit_code != 0, (cmd, r.stdout)
    assert not (isolated_env / "hfao.duckdb").exists()


class _StubClickHouse:
    instances: list[_StubClickHouse] = []

    def __init__(self, dsn: str) -> None:
        self.dsn = dsn
        self.inited = False
        _StubClickHouse.instances.append(self)

    def init_schema(self) -> None:
        self.inited = True

    def close(self) -> None:
        return


def test_migrate_clickhouse_uses_clickhouse_and_redacts_password(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hfao.storage.clickhouse_backend as ch_mod

    _StubClickHouse.instances.clear()
    monkeypatch.setattr(ch_mod, "ClickHouseBackend", _StubClickHouse)
    monkeypatch.setenv("HFAO_BACKEND", "clickhouse")
    monkeypatch.setenv(
        "HFAO_CLICKHOUSE_DSN", "clickhouse://hfao:secretpw@ch.internal:9000/hfao"
    )
    r = CliRunner().invoke(app, ["migrate"])
    assert r.exit_code == 0, r.stdout
    assert "secretpw" not in r.stdout
    assert "***" in r.stdout
    assert _StubClickHouse.instances and _StubClickHouse.instances[0].inited
    assert not (isolated_env / "hfao.duckdb").exists()


def test_migrate_and_retention_share_one_control_plane(isolated_env: Path) -> None:
    runner = CliRunner()
    assert runner.invoke(app, ["migrate"]).exit_code == 0
    assert runner.invoke(app, ["retention", "show"]).exit_code == 0
    sqlite_files = sorted(
        p.relative_to(isolated_env).as_posix()
        for p in isolated_env.rglob("*.db")
    )
    assert sqlite_files == ["data/control.db"], sqlite_files


def test_retention_run_prunes_the_bodies_root_the_cli_writes(
    isolated_env: Path,
) -> None:
    """With no HFAO_BODIES_PATH, ingest writes ./hfao-bodies; retention
    must prune that same tree (it used to look at /data/bodies)."""
    dsn = "sqlite:///data/control.db"
    _control_plane_with(dsn, "default")
    f = isolated_env / "hfao-bodies" / "default" / "old.json"
    f.parent.mkdir(parents=True)
    f.write_text("{}")
    ts = (datetime.now(timezone.utc) - timedelta(days=10)).timestamp()
    os.utime(f, (ts, ts))
    runner = CliRunner()
    assert runner.invoke(
        app, ["retention", "set", "default", "--bodies-days", "1"]
    ).exit_code == 0
    r = runner.invoke(app, ["retention", "run"])
    assert r.exit_code == 0, r.stdout
    assert not f.exists()


# ---------------------------------------------------------------------------
# CLI: eval run --dataset (finding 10)
# ---------------------------------------------------------------------------


def _eval_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    cp_path = tmp_path / "cp.db"
    monkeypatch.setenv("HFAO_DUCKDB_PATH", str(tmp_path / "hfao.duckdb"))
    monkeypatch.setenv("HFAO_CONTROL_PLANE_DSN", f"sqlite:///{cp_path}")
    monkeypatch.setenv("HFAO_PROJECT", "ac8")
    cp = ControlPlane(f"sqlite:///{cp_path}")
    cp.init_schema()
    ws = cp.create_workspace(slug="default", name="Default")
    cp.create_project_with_id(
        project_id="ac8", workspace_id=ws["id"], slug="ac8", name="ac8"
    )
    ds = cp.create_dataset(project_id="ac8", name="goldens")
    cp.add_dataset_item(
        project_id="ac8", dataset_id=ds["id"], input="2+2", expected_output="2+2"
    )
    cp.close()
    return str(ds["id"])


def test_eval_run_accepts_dataset_option(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds_id = _eval_fixture(isolated_env, monkeypatch)
    runner = CliRunner()
    r = runner.invoke(
        app, ["eval", "run", "--dataset", ds_id, "--evaluators", "exact_match"]
    )
    assert r.exit_code == 0, r.stdout
    assert "exact_match" in r.stdout

    by_name = runner.invoke(
        app,
        ["eval", "run", "--dataset", "goldens", "-e", "exact_match",
         "--gate", "exact_match>=0.9"],
    )
    assert by_name.exit_code == 0, by_name.stdout

    failing = runner.invoke(
        app,
        ["eval", "run", "--dataset", ds_id, "-e", "exact_match",
         "--gate", "exact_match>=1.1"],
    )
    assert failing.exit_code == 1, failing.stdout

    missing = runner.invoke(app, ["eval", "run", "--evaluators", "exact_match"])
    assert missing.exit_code != 0


# ---------------------------------------------------------------------------
# CLI: parquet export (finding 11)
# ---------------------------------------------------------------------------


def test_parquet_export_accepts_naive_dates(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HFAO_DUCKDB_PATH", str(isolated_env / "hfao.duckdb"))
    runner = CliRunner()
    # Naive --from with the default (aware) --to used to raise TypeError.
    yesterday = (datetime.now(timezone.utc) - timedelta(days=1)).date().isoformat()
    r = runner.invoke(
        app, ["parquet", "export", str(isolated_env / "out"), "--from", yesterday]
    )
    assert r.exit_code == 0, (r.stdout, r.exception)
    both = runner.invoke(
        app,
        ["parquet", "export", str(isolated_env / "out"),
         "--from", "2026-12-01", "--to", "2026-12-02T00:00:00+00:00"],
    )
    assert both.exit_code == 0, (both.stdout, both.exception)


def test_parquet_export_only_writes_closed_hours_inside_range(tmp_path: Path) -> None:
    db = tmp_path / "hfao.duckdb"
    now = datetime(2026, 12, 10, 23, 30, tzinfo=timezone.utc)
    closed_hour = datetime(2026, 12, 10, 21, 10, tzinfo=timezone.utc)
    _write_spans(db, "p", 2, now=closed_hour)
    _write_spans(db, "p", 3, now=datetime(2026, 12, 10, 23, 3, tzinfo=timezone.utc))

    backend = DuckDBBackend(str(db))
    try:
        out = tmp_path / "out"
        shards = _export_duckdb_parquet(
            backend,
            "p",
            datetime(2026, 12, 10, 20, 0, tzinfo=timezone.utc),
            datetime(2026, 12, 11, 0, 0, tzinfo=timezone.utc),
            out,
            now=now,
        )
        assert [s.parent.name for s in shards] == ["hour=21"]
        rows = backend._con.execute(  # noqa: SLF001 — test-only read
            f"SELECT count(*) FROM read_parquet('{shards[0].as_posix()}')"
        ).fetchone()
        assert rows is not None and rows[0] == 2

        # A sub-hour window never produces a shard (it would hold rows
        # outside the requested range).
        tiny = _export_duckdb_parquet(
            backend,
            "p",
            datetime(2026, 12, 10, 21, 58, tzinfo=timezone.utc),
            datetime(2026, 12, 10, 21, 59, tzinfo=timezone.utc),
            tmp_path / "out2",
            now=now,
        )
        assert tiny == []
    finally:
        backend.close()


# ---------------------------------------------------------------------------
# CLI: Rich markup in ingested data (finding 12)
# ---------------------------------------------------------------------------


def test_query_and_dashboard_escape_rich_markup_in_data(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = isolated_env / "hfao.duckdb"
    monkeypatch.setenv("HFAO_DUCKDB_PATH", str(db))
    monkeypatch.setenv("HFAO_PROJECT", "markup")
    _write_spans(
        db,
        "markup",
        1,
        operation="mistral [/INST] turn",
        model="m [/INST]",
        conversation_id="[/x] [red]s",
    )
    runner = CliRunner()
    q = runner.invoke(app, ["query", "5"])
    assert q.exit_code == 0, repr(q.exception)
    assert "[/INST]" in q.stdout
    assert "[/x]" in q.stdout

    d = runner.invoke(app, ["dashboard"])
    assert d.exit_code == 0, repr(d.exception)
    assert "mistral [/INST] turn" in d.stdout
    assert "m [/INST]" in d.stdout


# ---------------------------------------------------------------------------
# SDK fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sdk() -> Iterator[tuple[HFAOContext, InMemorySpanExporter]]:
    """Fresh HFAO context on a private provider + in-memory exporter."""
    hfao.reset_for_testing()
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    ctx = hfao.init(
        project="regress",
        tracer_provider=provider,
        auto_instrument=False,
        patch_mcp=False,
    )
    yield ctx, exporter
    hfao.reset_for_testing()


SDK = tuple[HFAOContext, InMemorySpanExporter]


def _wire_roundtrip(spans: list[ReadableSpan]) -> list[OtlpSpan]:
    body = encode_spans(spans).SerializeToString()
    return parse_traces(body, "application/x-protobuf")


# ---------------------------------------------------------------------------
# hfao.score() survives ingest (finding 2)
# ---------------------------------------------------------------------------


def test_sdk_score_roundtrips_through_ingest(sdk: SDK) -> None:
    ctx, exporter = sdk
    tracer = ctx.tracer_provider.get_tracer("t")
    with tracer.start_as_current_span("llm.generate"):
        hfao.score(
            "quality",
            value=0.82,
            string_value="good",
            source="HEURISTIC",
            judge_model="m",
        )
        hfao.score("lab", string_value="pass", source="ANNOTATION")
        hfao.score("late", value=1.0, observation_id="obs-123", trace_id="t" * 32)

    [span] = _wire_roundtrip(list(exporter.get_finished_spans()))
    scores = {s.name: s for s in normalize_scores(span)}

    q = scores["quality"]
    assert q.value == pytest.approx(0.82)
    assert q.string_value == "good"
    assert q.source == "HEURISTIC"
    assert q.judge_model == "m"
    assert q.observation_id == span.span_id

    lab = scores["lab"]
    assert lab.value is None
    assert lab.string_value == "pass"
    assert lab.source == "ANNOTATION"

    late = scores["late"]
    assert late.source == "EXTERNAL"
    assert late.observation_id == "obs-123"
    assert late.trace_id == "t" * 32


def test_legacy_otel_evaluation_score_key_still_supported() -> None:
    now = datetime.now(timezone.utc)
    span = OtlpSpan(
        trace_id="a" * 32,
        span_id="b" * 16,
        name="judge",
        start_time=now,
        end_time=now,
        events=[
            SpanEvent(
                name="gen_ai.evaluation.result",
                timestamp=now,
                attributes={
                    "gen_ai.evaluation.name": "relevance",
                    "gen_ai.evaluation.score": 0.5,
                    "gen_ai.response.model": "judge-1",
                },
            )
        ],
    )
    [s] = normalize_scores(span)
    assert s.value == pytest.approx(0.5)
    assert s.string_value is None
    assert s.source == "LLM_JUDGE"
    assert s.judge_model == "judge-1"


# ---------------------------------------------------------------------------
# hfao.prompt() lands in prompt_name / version / label (finding 3)
# ---------------------------------------------------------------------------


def test_sdk_prompt_is_lifted_into_observation(sdk: SDK) -> None:
    ctx, exporter = sdk
    tracer = ctx.tracer_provider.get_tracer("t")
    with tracer.start_as_current_span(
        "llm", attributes={"openinference.span.kind": "LLM"}
    ):
        hfao.prompt("summarise", version=3, label="production")

    [span] = _wire_roundtrip(list(exporter.get_finished_spans()))
    [obs] = normalize(span)
    assert obs.prompt_name == "summarise"
    assert obs.prompt_version == 3
    assert obs.prompt_label == "production"


@pytest.mark.parametrize(
    "attrs",
    [
        {"gen_ai.operation.name": "chat"},
        {"openinference.span.kind": "LLM"},
        {"some.other": "x"},
    ],
    ids=["otel_genai", "openinference", "generic"],
)
def test_prompt_fields_on_every_normalizer_path(attrs: dict[str, Any]) -> None:
    now = datetime.now(timezone.utc)
    tagged = OtlpSpan(
        trace_id="a" * 32,
        span_id="b" * 16,
        name="s",
        start_time=now,
        end_time=now,
        attributes={
            **attrs,
            "hfao.prompt.name": "p",
            "hfao.prompt.version": "7",
            "hfao.prompt.label": "staging",
        },
    )
    [obs] = normalize(tagged)
    assert (obs.prompt_name, obs.prompt_version, obs.prompt_label) == (
        "p",
        7,
        "staging",
    )
    plain = OtlpSpan(
        trace_id="a" * 32,
        span_id="c" * 16,
        name="s",
        start_time=now,
        end_time=now,
        attributes=dict(attrs),
    )
    [obs2] = normalize(plain)
    assert (obs2.prompt_name, obs2.prompt_version, obs2.prompt_label) == (
        None,
        None,
        None,
    )
