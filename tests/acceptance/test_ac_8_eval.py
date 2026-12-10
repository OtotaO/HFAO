"""AC §8 acceptance tests — eval-engine subset.

Covers the §8.5 lines that pertain to the Phase-1 eval engine:

    - test_eval_run_offline_writes_scores
    - test_eval_run_gate_exits_nonzero

plus per-evaluator coverage for the eight built-ins per §8.2, the online
sampler, the calibration helpers, and the CLI ``hfao eval run`` integration.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from hfao.compute.causal.judge import DeterministicJudge
from hfao.compute.eval import (
    EvalContext,
    apply_bias,
    compute_bias,
    evaluate_gate,
    pair_scores,
    parse_gate,
    register,
    registry,
    resolve,
    run_offline,
    should_sample_online,
)
from hfao.compute.eval.builtin import (
    CostPerCall,
    ExactMatch,
    JSONSchemaMatch,
    LatencyP95,
    LevenshteinRatio,
    LLMJudgeEvaluator,
    RegexMatch,
    ToolUseCorrect,
)
from hfao.schema.scores import Score
from hfao.storage.control_plane import ControlPlane
from hfao.storage.duckdb_backend import DuckDBBackend
from typer.testing import CliRunner

_NOW = datetime(2026, 5, 31, 12, 0, 0, tzinfo=timezone.utc)


@pytest.fixture
def backend(tmp_path: Path) -> Iterator[DuckDBBackend]:
    b = DuckDBBackend(str(tmp_path / "hfao.duckdb"))
    b.init_schema()
    yield b
    b.close()


@pytest.fixture
def control(tmp_path: Path) -> Iterator[ControlPlane]:
    c = ControlPlane(f"sqlite:///{tmp_path / 'cp.db'}")
    c.init_schema()
    yield c
    c.close()


@pytest.fixture
def seeded(
    control: ControlPlane,
) -> tuple[str, str]:
    """Seed a project + dataset with two items, return (project_id, dataset_id)."""
    ws = control.create_workspace(slug="acme", name="Acme")
    proj = control.create_project(workspace_id=ws["id"], slug="demo", name="Demo")
    ds = control.create_dataset(project_id=proj["id"], name="goldens")
    control.add_dataset_item(
        project_id=proj["id"],
        dataset_id=ds["id"],
        input="2+2",
        expected_output="4",
        metadata={"cost_usd": "0.01", "duration_ms": "300"},
    )
    control.add_dataset_item(
        project_id=proj["id"],
        dataset_id=ds["id"],
        input="capital of France",
        expected_output="Paris",
        metadata={"cost_usd": "0.02", "duration_ms": "500"},
    )
    return proj["id"], ds["id"]


# --------------------------------------------------------------------------- #
# Built-in evaluators — one focused test per evaluator
# --------------------------------------------------------------------------- #


def test_exact_match_evaluator() -> None:
    ev = ExactMatch()
    assert ev(EvalContext(input="x", output="hi", expected_output="hi")).value == 1.0
    assert ev(EvalContext(input="x", output="hi", expected_output="bye")).value == 0.0
    # Empty expected → no match.
    assert ev(EvalContext(input="x", output="hi")).value == 0.0


def test_regex_match_evaluator() -> None:
    ev = RegexMatch(pattern=r"\b4\b")
    assert ev(EvalContext(input="2+2", output="the answer is 4")).value == 1.0
    assert ev(EvalContext(input="2+2", output="no match here")).value == 0.0
    # Pattern from metadata.
    ev2 = RegexMatch()
    ctx = EvalContext(input="x", output="abc 123", metadata={"pattern": r"\d{3}"})
    assert ev2(ctx).value == 1.0
    # No pattern → 0 with comment.
    assert ev2(EvalContext(input="x", output="anything")).value == 0.0


def test_json_schema_match_evaluator() -> None:
    schema = {"type": "object", "required": ["answer"]}
    ev = JSONSchemaMatch(schema=schema)
    assert ev(EvalContext(input="q", output='{"answer": "Paris"}')).value == 1.0
    assert ev(EvalContext(input="q", output='{"wrong": "field"}')).value == 0.0
    # Not valid JSON.
    assert ev(EvalContext(input="q", output="not json")).value == 0.0
    # Wrong type.
    assert ev(
        EvalContext(input="q", output="[]")
    ).value == 0.0


def test_levenshtein_ratio_evaluator() -> None:
    ev = LevenshteinRatio()
    assert ev(EvalContext(input="x", output="Paris", expected_output="Paris")).value == 1.0
    score = ev(EvalContext(input="x", output="Paris", expected_output="Pari"))
    assert score.value is not None and 0.5 < score.value < 1.0


def test_latency_p95_evaluator() -> None:
    ev = LatencyP95(target_ms=500.0)
    fast = EvalContext(input="x", output="y", metadata={"latencies_ms": [100, 200, 300, 400]})
    assert ev(fast).value == 1.0
    slow = EvalContext(input="x", output="y", metadata={"latencies_ms": [1500, 1600, 1700]})
    assert ev(slow).value == 0.0
    # Single duration_ms also accepted.
    single = EvalContext(input="x", output="y", metadata={"duration_ms": 250.0})
    assert ev(single).value == 1.0


def test_cost_per_call_evaluator() -> None:
    ev = CostPerCall(budget_usd=0.10)
    cheap = EvalContext(input="x", output="y", metadata={"cost_usd": 0.02})
    score = ev(cheap)
    assert score.value is not None and 0.7 < score.value < 0.9
    over = EvalContext(input="x", output="y", metadata={"cost_usd": 0.15})
    assert ev(over).value == 0.0


def test_tool_use_correct_evaluator() -> None:
    ev = ToolUseCorrect()
    ctx = EvalContext(
        input="x",
        output={"tool_calls": ["search", "fetch", "summarise"]},
        expected_output={"tool_calls": ["search", "fetch", "summarise"]},
    )
    assert ev(ctx).value == 1.0
    # Partial overlap on a subsequence: LCS is 2 of max(3,4) = 0.5
    partial = EvalContext(
        input="x",
        output={"tool_calls": ["search", "browse", "summarise"]},
        expected_output={"tool_calls": ["search", "fetch", "summarise", "post"]},
    )
    score = partial
    val = ev(score).value
    assert val is not None and 0.4 < val < 0.6


def test_llm_judge_evaluator_uses_injected_judge() -> None:
    """A custom Judge can be injected so the evaluator doesn't hit the network."""

    class StubJudge:
        model = "stub-judge"

        def score(self, _system: str, _user: str) -> str:
            return '{"value": 0.85, "reason": "good"}'

    ev = LLMJudgeEvaluator(rubric="Is the answer concise?", judge=StubJudge())
    score = ev(EvalContext(input="x", output="Paris", expected_output="Paris"))
    assert score.source == "LLM_JUDGE"
    assert score.value == 0.85
    assert score.judge_model == "stub-judge"
    assert "good" in (score.comment or "")


def test_llm_judge_evaluator_no_rubric_returns_zero() -> None:
    ev = LLMJudgeEvaluator(judge=DeterministicJudge())
    score = ev(EvalContext(input="x", output="y"))
    assert score.value == 0.0


def test_resolve_unknown_evaluator_raises() -> None:
    with pytest.raises(KeyError):
        resolve("nope_no_evaluator")


def test_registry_lists_all_builtins() -> None:
    names = set(registry().keys())
    expected = {
        "exact_match",
        "regex_match",
        "json_schema_match",
        "levenshtein_ratio",
        "llm_judge",
        "latency_p95",
        "cost_per_call",
        "tool_use_correct",
    }
    assert expected <= names


def test_register_custom_evaluator() -> None:
    """User-defined evaluators register and resolve."""

    class CustomEval:
        name = "custom_exact"
        version = "v1"

        def __call__(self, ctx: EvalContext) -> Score:
            return Score(
                project_id="",
                trace_id="",
                observation_id=None,
                name=self.name,
                value=1.0,
                source="HEURISTIC",
                comment="custom",
                timestamp=_NOW,
            )

    register("custom_exact", CustomEval)
    resolved = resolve("custom_exact")
    assert resolved.name == "custom_exact"
    assert resolved(EvalContext(input="x", output="y")).value == 1.0


# --------------------------------------------------------------------------- #
# Gate parser
# --------------------------------------------------------------------------- #


def test_parse_gate_supports_all_operators() -> None:
    for op in (">=", "<=", "==", "!=", ">", "<"):
        gate = parse_gate(f"acc{op}0.5")
        assert gate.op == op
        assert gate.threshold == 0.5


def test_parse_gate_rejects_invalid_expression() -> None:
    for bad in ("nope", "metric=>0.5", "no_value>=", ">=0.5"):
        with pytest.raises(ValueError, match="invalid gate"):
            parse_gate(bad)


def test_evaluate_gate_handles_missing_metric() -> None:
    gate = parse_gate("exact_match>=0.9")
    passed, reason = evaluate_gate(gate, {"some_other": 1.0})
    assert passed is False
    assert "missing metric" in reason


# --------------------------------------------------------------------------- #
# Offline runner — the SPEC §8.5 lines
# --------------------------------------------------------------------------- #


def test_eval_run_offline_writes_scores(
    backend: DuckDBBackend, control: ControlPlane, seeded: tuple[str, str]
) -> None:
    """§8.5 line 1: an offline run writes Score rows the backend can return."""
    project_id, dataset_id = seeded
    result = run_offline(
        backend=backend,
        control=control,
        project_id=project_id,
        dataset_id=dataset_id,
        evaluators=["exact_match", "levenshtein_ratio"],
        runtime=lambda ctx: ctx.expected_output,  # perfect-runtime echo
    )
    assert result.eval_run.status == "done"
    assert result.eval_run.sample_count == 2
    # 2 evaluators × 2 items = 4 scores persisted.
    assert len(result.scores) == 4
    # Mean exact_match for a perfect runtime should be 1.0.
    assert result.eval_run.summary["exact_match"] == 1.0
    # Scores carry the eval_run_id so the cockpit Evals tab can group them.
    assert all(s.eval_run_id == result.eval_run.id for s in result.scores)
    # And they're actually in the backend (per-trace lookup).
    sample = result.scores[0]
    persisted = backend.get_scores(project_id, sample.trace_id)
    assert any(s.name == "exact_match" for s in persisted)


def test_eval_run_gate_exits_nonzero(
    backend: DuckDBBackend, control: ControlPlane, seeded: tuple[str, str]
) -> None:
    """§8.5 line 2: a failing gate produces gate_passed=False on the result."""
    project_id, dataset_id = seeded
    # Use a runtime that always returns the wrong answer → exact_match = 0.0.
    result = run_offline(
        backend=backend,
        control=control,
        project_id=project_id,
        dataset_id=dataset_id,
        evaluators=["exact_match"],
        runtime=lambda _ctx: "wrong-answer",
        gate=parse_gate("exact_match>=0.9"),
    )
    assert result.eval_run.gate_passed is False
    assert result.eval_run.status == "failed"


def test_eval_run_offline_default_echo_runtime(
    backend: DuckDBBackend, control: ControlPlane, seeded: tuple[str, str]
) -> None:
    """No runtime → echo (output = input)."""
    project_id, dataset_id = seeded
    result = run_offline(
        backend=backend,
        control=control,
        project_id=project_id,
        dataset_id=dataset_id,
        evaluators=["levenshtein_ratio"],
    )
    # Echo means output != expected_output, so ratio is low.
    assert result.eval_run.summary["levenshtein_ratio"] < 0.8


def test_eval_run_offline_handles_runtime_exception(
    backend: DuckDBBackend, control: ControlPlane, seeded: tuple[str, str]
) -> None:
    """A raising runtime must not crash the run; evaluators see output=None."""
    project_id, dataset_id = seeded

    def boom(_ctx):
        raise RuntimeError("runtime exploded")

    result = run_offline(
        backend=backend,
        control=control,
        project_id=project_id,
        dataset_id=dataset_id,
        evaluators=["exact_match"],
        runtime=boom,
    )
    assert result.eval_run.sample_count == 2
    # exact_match against None output is 0.
    assert result.eval_run.summary["exact_match"] == 0.0


def test_eval_run_offline_rejects_empty_evaluator_list(
    backend: DuckDBBackend, control: ControlPlane, seeded: tuple[str, str]
) -> None:
    project_id, dataset_id = seeded
    with pytest.raises(ValueError, match="at least one evaluator"):
        run_offline(
            backend=backend,
            control=control,
            project_id=project_id,
            dataset_id=dataset_id,
            evaluators=[],
        )


# --------------------------------------------------------------------------- #
# Online sampler
# --------------------------------------------------------------------------- #


def test_should_sample_online_zero_pct_never_samples() -> None:
    assert should_sample_online(trace_id="abc123def456", sample_pct=0) is False


def test_should_sample_online_full_pct_always_samples() -> None:
    assert should_sample_online(trace_id="abc123def456", sample_pct=100) is True


def test_should_sample_online_deterministic() -> None:
    """Same trace_id + sample_pct → same answer, every call."""
    tid = "deadbeefcafef00d"
    a = should_sample_online(trace_id=tid, sample_pct=37)
    b = should_sample_online(trace_id=tid, sample_pct=37)
    assert a == b


def test_should_sample_online_rough_rate() -> None:
    """Across 1000 random hex trace_ids, sampling rate is within ±10%."""
    import random

    rng = random.Random(1337)
    sampled = 0
    for _ in range(1000):
        tid = "".join(rng.choice("0123456789abcdef") for _ in range(16))
        if should_sample_online(trace_id=tid, sample_pct=20):
            sampled += 1
    # 20% nominal ± 10% slack.
    assert 100 <= sampled <= 300


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #


def _score(
    name: str, source: str, value: float, *, trace_id: str = "t1", judge_model: str = "judge-1"
) -> Score:
    return Score(
        project_id="p1",
        trace_id=trace_id,
        observation_id=None,
        name=name,
        value=value,
        source=source,
        comment=None,
        judge_model=judge_model if source == "LLM_JUDGE" else None,
        timestamp=_NOW,
    )


def test_calibration_pairs_and_bias() -> None:
    judge_scores = [
        _score("quality", "LLM_JUDGE", 0.9, trace_id="t1"),
        _score("quality", "LLM_JUDGE", 0.7, trace_id="t2"),
    ]
    human_scores = [
        _score("quality", "ANNOTATION", 0.7, trace_id="t1"),
        _score("quality", "ANNOTATION", 0.6, trace_id="t2"),
    ]
    pairs = pair_scores(judge_scores, human_scores)
    assert len(pairs) == 2
    bias = compute_bias(judge_scores, human_scores)
    report = bias[("quality", "judge-1")]
    assert report.samples == 2
    # Mean of (0.9-0.7, 0.7-0.6) = 0.15
    assert abs(report.bias - 0.15) < 1e-9


def test_calibration_apply_bias_clamps() -> None:
    s = _score("quality", "LLM_JUDGE", 0.5)
    shifted = apply_bias(s, bias=-2.0)  # would push to 2.5, clamped to 1.0
    assert shifted.value == 1.0
    assert shifted.calibration_bias == -2.0


# --------------------------------------------------------------------------- #
# CLI integration
# --------------------------------------------------------------------------- #


def test_cli_eval_run_writes_scores_and_exits_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`hfao eval run` against a passing runtime returns exit-code 0."""
    duck = tmp_path / "hfao.duckdb"
    cp_path = tmp_path / "cp.db"
    monkeypatch.setenv("HFAO_DUCKDB_PATH", str(duck))
    monkeypatch.setenv("HFAO_CONTROL_PLANE_DSN", f"sqlite:///{cp_path}")
    monkeypatch.setenv("HFAO_PROJECT", "ac8")
    monkeypatch.setenv("HFAO_BACKEND", "duckdb")
    sys.modules.pop("hfao.cli", None)

    # Pre-seed dataset.
    cp = ControlPlane(f"sqlite:///{cp_path}")
    cp.init_schema()
    ws = cp.create_workspace(slug="default", name="Default")
    cp.create_project_with_id(
        project_id="ac8", workspace_id=ws["id"], slug="ac8", name="ac8"
    )
    ds = cp.create_dataset(project_id="ac8", name="goldens")
    cp.add_dataset_item(
        project_id="ac8", dataset_id=ds["id"], input="2+2", expected_output="4"
    )
    cp.close()

    # Import cli AFTER env is set, so its globals see the test config.
    from hfao.cli import app

    runner = CliRunner()
    result = runner.invoke(
        app,
        ["eval", "run", ds["id"], "-e", "exact_match"],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.stdout
    assert "exact_match" in result.stdout


def test_cli_eval_run_gate_exits_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`hfao eval run --gate exact_match>=0.9` fails when score is below threshold."""
    duck = tmp_path / "hfao.duckdb"
    cp_path = tmp_path / "cp.db"
    monkeypatch.setenv("HFAO_DUCKDB_PATH", str(duck))
    monkeypatch.setenv("HFAO_CONTROL_PLANE_DSN", f"sqlite:///{cp_path}")
    monkeypatch.setenv("HFAO_PROJECT", "ac8")
    monkeypatch.setenv("HFAO_BACKEND", "duckdb")
    sys.modules.pop("hfao.cli", None)

    cp = ControlPlane(f"sqlite:///{cp_path}")
    cp.init_schema()
    ws = cp.create_workspace(slug="default", name="Default")
    cp.create_project_with_id(
        project_id="ac8", workspace_id=ws["id"], slug="ac8", name="ac8"
    )
    ds = cp.create_dataset(project_id="ac8", name="goldens")
    # Dataset item whose echo-runtime output does NOT equal expected_output.
    cp.add_dataset_item(
        project_id="ac8",
        dataset_id=ds["id"],
        input="2+2",
        expected_output="answer-is-4-which-will-never-match-the-echo",
    )
    cp.close()

    from hfao.cli import app

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "eval", "run", ds["id"],
            "-e", "exact_match",
            "--gate", "exact_match>=0.9",
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 1
    assert "passed=False" in result.stdout

    # A passing gate exits 0; bad input is a clean usage error (exit 2),
    # never a traceback.
    sys.modules.pop("hfao.cli", None)
    from hfao.cli import app as app2

    ok = runner.invoke(
        app2,
        ["eval", "run", ds["id"], "-e", "exact_match", "--gate", "exact_match>=0"],
    )
    assert ok.exit_code == 0, ok.output
    assert "passed=True" in ok.stdout
    for args in (
        ["eval", "run", ds["id"], "-e", "exact_match", "--gate", "exact_match>>0.9"],
        ["eval", "run", "no-such-dataset", "-e", "exact_match"],
    ):
        bad = runner.invoke(app2, args)
        assert bad.exit_code == 2, (args, bad.output, bad.exception)
        assert not isinstance(bad.exception, (KeyError, ValueError)), bad.exception
        assert "Traceback" not in bad.output


# --------------------------------------------------------------------------- #
# Regressions: offline runner, gate parser, sampler, latency / cost evaluators
# --------------------------------------------------------------------------- #

_HEX32 = re.compile(r"^[0-9a-f]{32}$")


def test_eval_run_offline_scores_attach_to_run_trace_not_source(
    backend: DuckDBBackend, control: ControlPlane
) -> None:
    ws = control.create_workspace(slug="w", name="W")
    proj = control.create_project(workspace_id=ws["id"], slug="p", name="P")
    ds = control.create_dataset(project_id=proj["id"], name="from-prod")
    source = "a" * 32
    control.add_dataset_item(
        project_id=proj["id"], dataset_id=ds["id"], input="q1",
        expected_output="x", source_trace_id=source,
    )
    control.add_dataset_item(
        project_id=proj["id"], dataset_id=ds["id"], input="q2", expected_output="y",
    )
    seen: dict[str, str] = {}

    def runtime(ctx: EvalContext) -> str:
        seen[str(ctx.metadata["dataset_item_id"])] = str(ctx.metadata["trace_id"])
        return "out"

    trace_ids_by_run: list[set[str]] = []
    for _ in range(2):
        seen.clear()
        result = run_offline(
            backend=backend, control=control, project_id=proj["id"],
            dataset_id=ds["id"], evaluators=["exact_match"], runtime=runtime,
        )
        ids = {s.trace_id for s in result.scores}
        assert len(ids) == 2
        for s in result.scores:
            assert _HEX32.match(s.trace_id)
            assert s.trace_id != source
            assert s.observation_id is None
        assert ids == set(seen.values())
        trace_ids_by_run.append(ids)
    assert trace_ids_by_run[0].isdisjoint(trace_ids_by_run[1])
    assert backend.get_scores(proj["id"], source) == []


def test_http_runtime_propagates_traceparent(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx
    from hfao.compute.eval import http_runtime

    captured: dict[str, Any] = {}

    def fake_post(url: str, **kwargs: Any) -> httpx.Response:
        captured.update(kwargs)
        return httpx.Response(200, json={"output": "ok"})

    monkeypatch.setattr(httpx, "post", fake_post)
    tid = "b" * 32
    out = http_runtime("http://agent.invalid/run")(
        EvalContext(input="x", output=None, metadata={"trace_id": tid})
    )
    assert out == "ok"
    assert re.match(rf"^00-{tid}-[0-9a-f]{{16}}-01$", captured["headers"]["traceparent"])


def test_eval_run_offline_measures_latency(
    backend: DuckDBBackend, control: ControlPlane
) -> None:
    ws = control.create_workspace(slug="w", name="W")
    proj = control.create_project(workspace_id=ws["id"], slug="p", name="P")
    ds = control.create_dataset(project_id=proj["id"], name="lat")
    control.add_dataset_item(project_id=proj["id"], dataset_id=ds["id"], input="q")

    def slow(_ctx: EvalContext) -> str:
        time.sleep(0.01)
        return "a"

    result = run_offline(
        backend=backend, control=control, project_id=proj["id"],
        dataset_id=ds["id"], evaluators=["latency_p95", "cost_per_call"],
        runtime=slow, gate=parse_gate("latency_p95>=0.8"),
    )
    lat = next(s for s in result.scores if s.name == "latency_p95")
    assert lat.value == 1.0
    assert (lat.comment or "").startswith("p95=")
    assert result.eval_run.gate_passed is True
    # No cost data at all → no fake 0.0 in the summary; a gate on it fails.
    cost = next(s for s in result.scores if s.name == "cost_per_call")
    assert cost.value is None
    assert "cost_per_call" not in result.eval_run.summary
    passed, reason = evaluate_gate(parse_gate("cost_per_call>=0.5"), result.eval_run.summary)
    assert passed is False and "missing metric" in reason


def test_seeded_duration_is_not_overwritten_by_measurement(
    backend: DuckDBBackend, control: ControlPlane
) -> None:
    ws = control.create_workspace(slug="w", name="W")
    proj = control.create_project(workspace_id=ws["id"], slug="p", name="P")
    ds = control.create_dataset(project_id=proj["id"], name="lat")
    control.add_dataset_item(
        project_id=proj["id"], dataset_id=ds["id"], input="q",
        metadata={"duration_ms": "4321"},
    )
    result = run_offline(
        backend=backend, control=control, project_id=proj["id"],
        dataset_id=ds["id"], evaluators=["latency_p95"],
    )
    assert "p95=4321ms" in (result.scores[0].comment or "")


def test_latency_and_cost_without_data_are_none() -> None:
    assert LatencyP95()(EvalContext(input="x", output="y")).value is None
    assert CostPerCall()(EvalContext(input="x", output="y")).value is None
    bad_cost = EvalContext(input="x", output="y", metadata={"cost_usd": "n/a"})
    assert CostPerCall()(bad_cost).value is None


def test_latency_p95_does_not_extrapolate_past_max() -> None:
    ev = LatencyP95(target_ms=1000.0)
    ctx = EvalContext(input="x", output="y", metadata={"latencies_ms": [900, 950, 1000]})
    assert ev(ctx).value == 1.0
    two = ev(EvalContext(input="x", output="y", metadata={"latencies_ms": [100, 200]}))
    match = re.search(r"p95=(\d+)ms", two.comment or "")
    assert match is not None and int(match.group(1)) <= 200


def test_latency_p95_tolerates_non_numeric_samples() -> None:
    ev = LatencyP95(target_ms=1000.0)
    for md in ({"latencies_ms": ["fast"]}, {"duration_ms": "n/a"}):
        assert ev(EvalContext(input="x", output="y", metadata=md)).value is None
    mixed = ev(
        EvalContext(input="x", output="y", metadata={"latencies_ms": ["120", "fast", "130"]})
    )
    assert mixed.value == 1.0
    assert "p95=130ms" in (mixed.comment or "")


def test_eval_run_offline_survives_bad_duration_metadata(
    backend: DuckDBBackend, control: ControlPlane
) -> None:
    ws = control.create_workspace(slug="w", name="W")
    proj = control.create_project(workspace_id=ws["id"], slug="p", name="P")
    ds = control.create_dataset(project_id=proj["id"], name="bad")
    control.add_dataset_item(
        project_id=proj["id"], dataset_id=ds["id"], input="a", expected_output="a",
        metadata={"duration_ms": "n/a"},
    )
    control.add_dataset_item(
        project_id=proj["id"], dataset_id=ds["id"], input="b", expected_output="b",
    )
    result = run_offline(
        backend=backend, control=control, project_id=proj["id"],
        dataset_id=ds["id"], evaluators=["exact_match", "latency_p95"],
    )
    assert len(result.scores) == 4
    assert result.eval_run.summary["exact_match"] == 1.0


def test_empty_dataset_gate_does_not_pass_vacuously(
    backend: DuckDBBackend, control: ControlPlane
) -> None:
    ws = control.create_workspace(slug="w", name="W")
    proj = control.create_project(workspace_id=ws["id"], slug="p", name="P")
    ds = control.create_dataset(project_id=proj["id"], name="empty")
    result = run_offline(
        backend=backend, control=control, project_id=proj["id"],
        dataset_id=ds["id"], evaluators=["exact_match"],
        gate=parse_gate("exact_match<=0.5"),
    )
    assert result.eval_run.gate_passed is False
    assert result.eval_run.status == "failed"
    assert "exact_match" not in result.eval_run.summary
    assert "no items" in (result.eval_run.failure_reason or "")


def test_runtime_errors_surface_in_failure_reason(
    backend: DuckDBBackend, control: ControlPlane, seeded: tuple[str, str]
) -> None:
    project_id, dataset_id = seeded

    def down(_ctx: EvalContext) -> str:
        raise RuntimeError("endpoint down")

    result = run_offline(
        backend=backend, control=control, project_id=project_id,
        dataset_id=dataset_id, evaluators=["exact_match"], runtime=down,
    )
    reason = result.eval_run.failure_reason or ""
    assert "2/2" in reason and "endpoint down" in reason


def test_parse_gate_accepts_valid_thresholds_and_names() -> None:
    assert parse_gate("exact_match>=1.").threshold == 1.0
    assert parse_gate("exact_match>=1e-3").threshold == pytest.approx(0.001)
    assert parse_gate("x>=-0.5").threshold == -0.5
    assert parse_gate("my-eval>=0.5").name == "my-eval"
    assert parse_gate("a.b<0.5").name == "a.b"
    passed, _ = evaluate_gate(parse_gate("my-eval>=0.5"), {"my-eval": 0.6})
    assert passed is True
    for bad in ("x>=nan", "x>=inf", "x>=abc", "a>=1 and b>=2"):
        with pytest.raises(ValueError, match="invalid gate"):
            parse_gate(bad)


def test_should_sample_online_non_hex_is_process_independent() -> None:
    ids = [f"trace-{i}" for i in range(32)] + ["exp-abc-1-v1-0", "dsi_zzz"]
    code = (
        "import json, sys\n"
        "from hfao.compute.eval import should_sample_online\n"
        f"ids = {ids!r}\n"
        "print(json.dumps([should_sample_online(trace_id=t, sample_pct=50) for t in ids]))\n"
    )
    outs = []
    for seed in ("1", "2"):
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONHASHSEED": seed},
            capture_output=True, text=True, check=True,
        )
        outs.append(json.loads(proc.stdout))
    local = [should_sample_online(trace_id=t, sample_pct=50) for t in ids]
    assert outs[0] == outs[1] == local


def test_should_sample_online_nan_pct_samples_nothing() -> None:
    assert should_sample_online(trace_id="abcdef12", sample_pct=float("nan")) is False


def test_should_sample_online_non_hex_rough_rate() -> None:
    hits = sum(
        should_sample_online(trace_id=f"trace-{i}", sample_pct=20) for i in range(4000)
    )
    assert 600 <= hits <= 1000


def test_cli_eval_run_uses_the_cli_duckdb_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With HFAO_DUCKDB_PATH unset, `hfao eval run` writes to ./hfao.duckdb
    like every other CLI command, never to the Appendix A /data default."""
    import hfao.storage.duckdb_backend as duck_mod

    cp_path = tmp_path / "cp.db"
    monkeypatch.delenv("HFAO_DUCKDB_PATH", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HFAO_CONTROL_PLANE_DSN", f"sqlite:///{cp_path}")
    monkeypatch.setenv("HFAO_PROJECT", "ac8")
    monkeypatch.setenv("HFAO_BACKEND", "duckdb")
    sys.modules.pop("hfao.cli", None)

    cp = ControlPlane(f"sqlite:///{cp_path}")
    cp.init_schema()
    ws = cp.create_workspace(slug="default", name="Default")
    cp.create_project_with_id(
        project_id="ac8", workspace_id=ws["id"], slug="ac8", name="ac8"
    )
    ds = cp.create_dataset(project_id="ac8", name="goldens")
    cp.add_dataset_item(
        project_id="ac8", dataset_id=ds["id"], input="2+2", expected_output="4"
    )
    cp.close()

    opened: list[str] = []
    orig_init = duck_mod.DuckDBBackend.__init__

    def _recording_init(
        self: duck_mod.DuckDBBackend, path: str | Path = ":memory:"
    ) -> None:
        opened.append(str(path))
        orig_init(self, path)

    monkeypatch.setattr(duck_mod.DuckDBBackend, "__init__", _recording_init)

    from hfao.cli import app

    result = CliRunner().invoke(
        app, ["eval", "run", "goldens", "-e", "exact_match"], catch_exceptions=False
    )
    assert result.exit_code == 0, result.stdout
    assert opened, "eval run opened no DuckDB backend"
    assert set(opened) == {str(tmp_path / "hfao.duckdb")}

    # The scores land in the store `hfao query` / dashboard read.
    b = duck_mod.DuckDBBackend(str(tmp_path / "hfao.duckdb"))
    try:
        rows = b.execute_readonly_sql("ac8", "SELECT count() AS n FROM scores")
        assert int(rows[0]["n"]) >= 1
    finally:
        b.close()
