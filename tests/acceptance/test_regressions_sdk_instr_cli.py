"""Regression tests — SDK / instrumentations / CLI defects (sdk-instr-cli).

Each test reproduces a confirmed defect and fails on the pre-fix code.
CLI tests run the Typer app in-process with tmp-path storage; SDK tests
use an in-memory OTel exporter.
"""

from __future__ import annotations

import asyncio
import os
import random
import subprocess
import sys
from collections.abc import AsyncIterator, Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import duckdb
import hfao
import hfao.cli as cli_mod
import pytest
from hfao.cli import (
    _bodies_root_for,
    _duckdb_path_for,
    _export_duckdb_parquet,
    _synthetic_span,
    app,
)
from hfao.config import HFAOConfig
from hfao.ingest.normalize import normalize, normalize_scores
from hfao.ingest.otlp_http import parse_traces
from hfao.instrumentations import (
    langgraph_extra,
    openai_agents_extra,
    transformers_agents_extra,
)
from hfao.schema.otlp import Span as OtlpSpan
from hfao.schema.otlp import SpanEvent
from hfao.sdk.context import HFAOContext
from hfao.storage.control_plane import ControlPlane
from hfao.storage.duckdb_backend import DuckDBBackend
from opentelemetry import propagate
from opentelemetry import trace as otel_trace
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from rich.console import Console as RichConsole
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


def test_programmatic_cfg_paths_are_honoured_without_env(
    isolated_env: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    # Review finding: with HFAO_DUCKDB_PATH / HFAO_BODIES_PATH unset, an
    # explicitly built HFAOConfig was ignored in favour of ./hfao.duckdb
    # (scripts/generate_cli_screenshot.py seeds a temp DB this way).
    other = tmp_path_factory.mktemp("explicit")
    cfg = HFAOConfig(
        duckdb_path=str(other / "explicit.duckdb"),
        bodies_path=str(other / "bodies"),
    )
    assert _duckdb_path_for(cfg) == str(other / "explicit.duckdb")
    assert _bodies_root_for(cfg) == other / "bodies"
    # The untouched Appendix A default still falls back to the cwd.
    assert _bodies_root_for(HFAOConfig()) == isolated_env / "hfao-bodies"


def test_render_dashboard_reads_the_configured_duckdb(
    isolated_env: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    from hfao.cli import render_dashboard
    from rich.console import Console

    other = tmp_path_factory.mktemp("dash")
    cfg = HFAOConfig(
        duckdb_path=str(other / "hfao.duckdb"), bodies_path=str(other / "bodies")
    )
    render_dashboard(console=Console(record=True, width=200), cfg=cfg)
    assert (other / "hfao.duckdb").exists()
    assert not (isolated_env / "hfao.duckdb").exists()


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
        # The backend connection has external access disabled (storage
        # sandbox), so read the shard back through a fresh connection.
        rows = duckdb.connect().execute(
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
    def wide_console(*args: Any, **kwargs: Any) -> RichConsole:
        # TERM=dumb makes Rich ignore a width-only Console and render at
        # 80 columns, which ellipsizes the op cell through "[/INST]".
        kwargs.setdefault("width", 160)
        kwargs.setdefault("height", 40)
        return RichConsole(*args, **kwargs)

    monkeypatch.setattr(cli_mod, "Console", wide_console)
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


# ---------------------------------------------------------------------------
# @observe on generators (finding 6)
# ---------------------------------------------------------------------------


def _by_name(exporter: InMemorySpanExporter, name: str) -> ReadableSpan:
    [span] = [s for s in exporter.get_finished_spans() if s.name == name]
    return span


def test_observed_generator_does_not_leak_span_into_caller(sdk: SDK) -> None:
    ctx, exporter = sdk

    @hfao.observe(name="gen")
    def gen() -> Iterator[int]:
        yield 1
        yield 2

    tracer = ctx.tracer_provider.get_tracer("t")
    g = gen()
    assert next(g) == 1
    assert otel_trace.get_current_span() is otel_trace.INVALID_SPAN
    with tracer.start_as_current_span("caller.work"):
        pass
    assert list(g) == [2]

    caller = _by_name(exporter, "caller.work")
    assert caller.parent is None, "caller span must not be parented under gen"
    gen_span = _by_name(exporter, "gen")
    assert gen_span.status.status_code is StatusCode.UNSET
    assert (gen_span.attributes or {})["output.value"] == "[1, 2]"


def test_observed_generator_body_spans_are_children(sdk: SDK) -> None:
    ctx, exporter = sdk
    tracer = ctx.tracer_provider.get_tracer("t")

    @hfao.observe(name="gen")
    def gen() -> Iterator[int]:
        with tracer.start_as_current_span("inner"):
            yield 1

    assert list(gen()) == [1]
    inner = _by_name(exporter, "inner")
    gen_span = _by_name(exporter, "gen")
    assert inner.parent is not None
    assert inner.parent.span_id == gen_span.context.span_id


def test_observed_generator_early_close_is_not_an_error(sdk: SDK) -> None:
    _, exporter = sdk

    @hfao.observe(name="gen")
    def gen() -> Iterator[int]:
        yield from range(10)

    g = gen()
    next(g)
    g.close()
    span = _by_name(exporter, "gen")
    assert span.status.status_code is StatusCode.UNSET
    assert [e.name for e in span.events] == []
    assert span.end_time is not None

    for x in gen():
        if x == 2:
            break
    del x
    import gc

    gc.collect()
    spans = [s for s in exporter.get_finished_spans() if s.name == "gen"]
    assert len(spans) == 2
    assert all(s.status.status_code is StatusCode.UNSET for s in spans)


def test_observed_generator_error_still_recorded_once(sdk: SDK) -> None:
    _, exporter = sdk

    @hfao.observe(name="gen")
    def gen() -> Iterator[int]:
        yield 1
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        list(gen())
    span = _by_name(exporter, "gen")
    assert span.status.status_code is StatusCode.ERROR
    assert [e.name for e in span.events] == ["exception"]


def test_interleaved_generators_restore_context(sdk: SDK) -> None:
    @hfao.observe(name="g1")
    def g1() -> Iterator[int]:
        yield 1
        yield 2

    @hfao.observe(name="g2")
    def g2() -> Iterator[int]:
        yield 3
        yield 4

    a, b = g1(), g2()
    next(a)
    next(b)
    assert list(a) == [2]
    assert list(b) == [4]
    assert otel_trace.get_current_span() is otel_trace.INVALID_SPAN


def test_observed_async_generator(sdk: SDK) -> None:
    ctx, exporter = sdk
    tracer = ctx.tracer_provider.get_tracer("t")

    @hfao.observe(name="agen")
    async def agen() -> AsyncIterator[int]:
        yield 1
        yield 2

    @hfao.observe(name="abad")
    async def abad() -> AsyncIterator[int]:
        yield 1
        raise ValueError("boom")

    async def main() -> None:
        it = agen()
        assert await it.__anext__() == 1
        assert otel_trace.get_current_span() is otel_trace.INVALID_SPAN
        with tracer.start_as_current_span("caller.work"):
            pass
        await it.aclose()

        with pytest.raises(ValueError, match="boom"):
            async for _ in abad():
                pass

    asyncio.run(main())
    assert _by_name(exporter, "caller.work").parent is None
    agen_span = _by_name(exporter, "agen")
    assert agen_span.status.status_code is StatusCode.UNSET
    assert agen_span.events == ()
    bad = _by_name(exporter, "abad")
    assert bad.status.status_code is StatusCode.ERROR
    assert [e.name for e in bad.events] == ["exception"]


# ---------------------------------------------------------------------------
# hfao.init() with a pre-existing global provider (finding 7)
# ---------------------------------------------------------------------------


def test_observe_reaches_hfao_provider_when_global_already_set() -> None:
    hfao.reset_for_testing()
    app_provider = TracerProvider()
    app_mem = InMemorySpanExporter()
    app_provider.add_span_processor(SimpleSpanProcessor(app_mem))
    # Refused (with a warning) if a global is already installed — either
    # way the global is now a provider that is NOT HFAO's.
    otel_trace.set_tracer_provider(app_provider)

    mem = InMemorySpanExporter()
    hfao_provider = TracerProvider()
    try:
        hfao.init(
            tracer_provider=hfao_provider,
            span_processor=SimpleSpanProcessor(mem),
            auto_instrument=False,
            patch_mcp=False,
        )
        assert otel_trace.get_tracer_provider() is not hfao_provider

        @hfao.observe(name="work")
        def work() -> int:
            return 1

        with hfao.session(session_id="s1"):
            work()
            with transformers_agents_extra.using_code_action("1+1"):
                pass

        names = {s.name for s in mem.get_finished_spans()}
        assert {"hfao.session", "work", "smolagents.code_action"} <= names
        for s in mem.get_finished_spans():
            assert (s.attributes or {}).get("session.id") == "s1", s.name
    finally:
        hfao.reset_for_testing()


def test_code_action_agent_name_reaches_the_observation() -> None:
    """``agent.name`` is the OpenInference key §5.3 consumers read."""
    from hfao.ingest.normalize import normalize
    from hfao.schema.otlp import Span as OtlpSpan

    mem = InMemorySpanExporter()
    try:
        hfao.reset_for_testing()
        tp = TracerProvider()
        tp.add_span_processor(SimpleSpanProcessor(mem))
        hfao.init(tracer_provider=tp, auto_instrument=False, patch_mcp=False)
        with transformers_agents_extra.using_code_action("1", agent_name="coder"):
            pass
        with transformers_agents_extra.using_code_action("1"):
            pass
    finally:
        hfao.reset_for_testing()
    named, unnamed = (dict(s.attributes or {}) for s in mem.get_finished_spans())
    start = datetime(2026, 1, 15, tzinfo=timezone.utc)
    obs = normalize(
        OtlpSpan(trace_id="t", span_id="s", name="x", start_time=start, attributes=named)
    )[0]
    assert obs.agent_role == "coder"
    assert "agent.name" not in unnamed
    assert "hfao.agent.name" not in unnamed


def test_observe_follows_reinit_after_reset() -> None:
    first = InMemorySpanExporter()
    second = InMemorySpanExporter()

    @hfao.observe(name="work")
    def work() -> int:
        return 1

    try:
        for mem in (first, second):
            hfao.reset_for_testing()
            tp = TracerProvider()
            tp.add_span_processor(SimpleSpanProcessor(mem))
            hfao.init(tracer_provider=tp, auto_instrument=False, patch_mcp=False)
            work()
        assert [s.name for s in first.get_finished_spans()] == ["work"]
        assert [s.name for s in second.get_finished_spans()] == ["work"]
    finally:
        hfao.reset_for_testing()


# ---------------------------------------------------------------------------
# Session identity must not leak via W3C baggage (finding 13)
# ---------------------------------------------------------------------------


def test_session_ids_are_not_propagated_as_baggage(sdk: SDK) -> None:
    ctx, exporter = sdk
    tracer = ctx.tracer_provider.get_tracer("t")
    with hfao.session(session_id="s1", user_id="alice@example.com"):
        carrier: dict[str, str] = {}
        propagate.inject(carrier)
        assert "baggage" not in carrier, carrier
        assert "traceparent" in carrier
        with tracer.start_as_current_span("child"):
            pass

    child = dict(_by_name(exporter, "child").attributes or {})
    assert child["session.id"] == "s1"
    assert child["user.id"] == "alice@example.com"
    assert child["gen_ai.conversation.id"] == "s1"


def test_langgraph_thread_id_is_not_propagated_as_baggage(sdk: SDK) -> None:
    ctx, exporter = sdk
    langgraph_extra.install(ctx.tracer_provider)
    tracer = ctx.tracer_provider.get_tracer("t")
    with langgraph_extra.using_thread("t1"):
        carrier: dict[str, str] = {}
        propagate.inject(carrier)
        assert "baggage" not in carrier, carrier
        with tracer.start_as_current_span("chain"):
            pass
    attrs = dict(_by_name(exporter, "chain").attributes or {})
    assert attrs["session.id"] == "t1"
    assert attrs["gen_ai.conversation.id"] == "t1"


def test_langgraph_install_defaults_to_hfao_provider(sdk: SDK) -> None:
    ctx, exporter = sdk
    langgraph_extra.install()
    tracer = ctx.tracer_provider.get_tracer("t")
    with langgraph_extra.using_thread("t9"), tracer.start_as_current_span("chain"):
        pass
    assert (_by_name(exporter, "chain").attributes or {})["session.id"] == "t9"


# ---------------------------------------------------------------------------
# HFAOContext.score / .observe, single exception event (finding 14 a, b)
# ---------------------------------------------------------------------------


def test_context_exposes_score_and_observe(sdk: SDK) -> None:
    ctx, exporter = sdk

    @ctx.observe(name="ctx.work", type="TOOL")
    def work() -> int:
        ctx.score("q", value=1.0)
        return 1

    @ctx.observe
    def bare() -> int:
        return 2

    assert work() == 1
    assert bare() == 2
    span = _by_name(exporter, "ctx.work")
    assert (span.attributes or {})["openinference.span.kind"] == "TOOL"
    assert [e.name for e in span.events] == ["gen_ai.evaluation.result"]
    assert any(s.name.endswith("bare") for s in exporter.get_finished_spans())


def test_observe_records_exception_exactly_once(sdk: SDK) -> None:
    _, exporter = sdk

    @hfao.observe(name="sync")
    def sync_fail() -> None:
        raise ValueError("x")

    @hfao.observe(name="async")
    async def async_fail() -> None:
        raise ValueError("x")

    with pytest.raises(ValueError):
        sync_fail()
    with pytest.raises(ValueError):
        asyncio.run(async_fail())
    with pytest.raises(ValueError), transformers_agents_extra.using_code_action("x"):
        raise ValueError("x")

    for name in ("sync", "async", "smolagents.code_action"):
        span = _by_name(exporter, name)
        assert [e.name for e in span.events] == ["exception"], name
        assert span.status.status_code is StatusCode.ERROR
        assert span.status.description == "ValueError: x"


# ---------------------------------------------------------------------------
# OpenAI Agents SDK processor (findings 4, 5)
# ---------------------------------------------------------------------------


class HandoffSpanData:
    def __init__(self) -> None:
        self.from_agent: str | None = "triage"
        self.to_agent: str | None = None


class GuardrailSpanData:
    def __init__(self) -> None:
        self.name = "pii"
        self.triggered = False


class MCPListToolsSpanData:
    def __init__(self) -> None:
        self.server: str | None = "fs"
        self.result: list[str] | None = None


class FunctionSpanData:
    def __init__(self, name: str) -> None:
        self.name = name
        self.input: str | None = None
        self.output: str | None = None


class _AgentsSpan:
    """Shape of ``agents.tracing.Span``: ids + mutable ``span_data``."""

    def __init__(
        self, span_id: str, data: object, parent_id: str | None = None
    ) -> None:
        self.span_id = span_id
        self.parent_id = parent_id
        self.span_data = data
        self.error: object = None


def test_agents_processor_captures_fields_filled_after_start(sdk: SDK) -> None:
    _, exporter = sdk
    proc = openai_agents_extra.HFAOTracingProcessor()

    h_data = HandoffSpanData()
    handoff = _AgentsSpan("h", h_data)
    g_data = GuardrailSpanData()
    guard = _AgentsSpan("g", g_data)
    m_data = MCPListToolsSpanData()
    mcp = _AgentsSpan("m", m_data)
    f_data = FunctionSpanData("lookup")
    fn = _AgentsSpan("f", f_data)
    for s in (handoff, guard, mcp, fn):
        proc.on_span_start(s)
    h_data.to_agent = "billing"
    g_data.triggered = True
    m_data.result = ["a", "b"]
    f_data.input = '{"q": 1}'
    f_data.output = "42"
    for s in (handoff, guard, mcp, fn):
        proc.on_span_end(s)

    h = _by_name(exporter, "handoff")
    h_attrs = dict(h.attributes or {})
    assert h_attrs["openinference.handoff.target"] == "billing"
    assert h_attrs["agent.name"] == "triage"

    g_attrs = dict(_by_name(exporter, "pii").attributes or {})
    assert g_attrs["guardrail.triggered"] == "True"

    m_attrs = dict(_by_name(exporter, "mcp.list_tools").attributes or {})
    assert m_attrs["mcp.tools.count"] == "2"
    assert m_attrs["tool.name"] == "mcp.list_tools"

    f_attrs = dict(_by_name(exporter, "lookup").attributes or {})
    assert f_attrs["input.value"] == '{"q": 1}'
    assert f_attrs["output.value"] == "42"

    # Through the normalizer the handoff carries its target (§4.1).
    [wire] = [s for s in _wire_roundtrip([h]) if s.name == "handoff"]
    [obs] = normalize(wire)
    assert obs.type == "AGENT"
    assert obs.handoff_target_agent_id == "billing"


def test_agents_processor_out_of_order_end_keeps_context_clean(sdk: SDK) -> None:
    _, exporter = sdk
    proc = openai_agents_extra.HFAOTracingProcessor()
    a = _AgentsSpan("a", FunctionSpanData("A"))
    b = _AgentsSpan("b", FunctionSpanData("B"))
    before = otel_trace.get_current_span()
    proc.on_span_start(a)
    proc.on_span_start(b)
    proc.on_span_end(a)
    proc.on_span_end(b)
    assert otel_trace.get_current_span() is before
    assert {s.name for s in exporter.get_finished_spans()} == {"A", "B"}


def test_agents_processor_cross_task_end_no_detach_error(
    sdk: SDK, caplog: pytest.LogCaptureFixture
) -> None:
    _, exporter = sdk
    proc = openai_agents_extra.HFAOTracingProcessor()
    span = _AgentsSpan("x", FunctionSpanData("cross"))

    async def main() -> None:
        async def start() -> None:
            proc.on_span_start(span)

        async def end() -> None:
            proc.on_span_end(span)

        await asyncio.create_task(start())
        await asyncio.create_task(end())

    with caplog.at_level("ERROR"):
        asyncio.run(main())
    assert "Failed to detach context" not in caplog.text
    assert [s.name for s in exporter.get_finished_spans()] == ["cross"]


def test_agents_processor_uses_sdk_parent_id(sdk: SDK) -> None:
    _, exporter = sdk
    proc = openai_agents_extra.HFAOTracingProcessor()
    parent = _AgentsSpan("p", FunctionSpanData("parent"))
    child = _AgentsSpan("c", FunctionSpanData("child"), parent_id="p")
    sibling_task = _AgentsSpan("s", FunctionSpanData("unrelated"))
    proc.on_span_start(parent)
    proc.on_span_start(sibling_task)
    proc.on_span_start(child)
    proc.on_span_end(child)
    proc.on_span_end(sibling_task)
    proc.on_span_end(parent)
    p = _by_name(exporter, "parent")
    c = _by_name(exporter, "child")
    assert c.parent is not None
    assert c.parent.span_id == p.context.span_id


def test_agents_processor_user_spans_nest_under_agents_span(sdk: SDK) -> None:
    # Review finding: spans opened inside an Agents SDK span body (user
    # @observe functions, auto-instrumented LLM clients) lost their parent.
    _, exporter = sdk
    proc = openai_agents_extra.HFAOTracingProcessor()
    agent = _AgentsSpan("ag", FunctionSpanData("agent_body"))
    tool = _AgentsSpan("t", FunctionSpanData("lookup"), parent_id="ag")

    @hfao.observe(name="inner")
    def inner() -> int:
        return 1

    before = otel_trace.get_current_span()
    proc.on_span_start(agent)
    proc.on_span_start(tool)
    inner()
    proc.on_span_end(tool)
    inner()
    proc.on_span_end(agent)
    assert otel_trace.get_current_span() is before

    spans = exporter.get_finished_spans()
    lookup = _by_name(exporter, "lookup")
    body = _by_name(exporter, "agent_body")
    inners = [s for s in spans if s.name == "inner"]
    assert len(inners) == 2
    assert inners[0].parent is not None
    assert inners[0].parent.span_id == lookup.context.span_id
    assert inners[1].parent is not None
    assert inners[1].parent.span_id == body.context.span_id


def test_agents_processor_nesting_within_task_and_clean_across_tasks(
    sdk: SDK, caplog: pytest.LogCaptureFixture
) -> None:
    _, exporter = sdk
    proc = openai_agents_extra.HFAOTracingProcessor()
    span = _AgentsSpan("x", FunctionSpanData("tool_in_task"))
    after: list[object] = []

    @hfao.observe(name="inner_task")
    def inner() -> None:
        return None

    async def main() -> None:
        async def start() -> None:
            proc.on_span_start(span)
            inner()

        async def end() -> None:
            proc.on_span_end(span)
            after.append(otel_trace.get_current_span())

        await asyncio.create_task(start())
        await asyncio.create_task(end())
        # An ended processor span is never used as a parent later on.
        proc.on_span_start(_AgentsSpan("y", FunctionSpanData("later")))
        proc.on_span_end(_AgentsSpan("y", FunctionSpanData("later")))

    with caplog.at_level("ERROR"):
        asyncio.run(main())
    assert "Failed to detach context" not in caplog.text
    tool = _by_name(exporter, "tool_in_task")
    inner_span = _by_name(exporter, "inner_task")
    assert inner_span.parent is not None
    assert inner_span.parent.span_id == tool.context.span_id
    assert _by_name(exporter, "later").parent is None
    assert after == [otel_trace.INVALID_SPAN]


# ---------------------------------------------------------------------------
# CLI: `hfao up` without the cockpit package (finding 9, CLI part)
# ---------------------------------------------------------------------------


def test_up_without_cockpit_package_fails_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    monkeypatch.setitem(sys.modules, "gradio", types.ModuleType("gradio"))
    monkeypatch.setitem(sys.modules, "apps.cockpit.cockpit", None)
    r = CliRunner().invoke(app, ["up", "--port", "7999"])
    assert r.exit_code == 1, repr(r.exception)
    assert isinstance(r.exception, SystemExit)
    assert "apps.cockpit" in r.output
    # The remedy must be one the user has not already followed: running from
    # the repository root is not enough, the root must be on the import path.
    flat = " ".join(r.output.split())
    assert "PYTHONPATH=. uv run hfao up" in flat
    assert "Traceback" not in r.output


def test_docs_quote_the_current_hfao_up_error() -> None:
    root = Path(__file__).resolve().parents[2]
    for doc in ("known-limitations.md", "cockpit.md", "getting-started.md"):
        text = (root / "docs" / doc).read_text()
        assert "No module named 'apps'" not in text, doc
        assert "PYTHONPATH=. uv run hfao up" in text, doc
