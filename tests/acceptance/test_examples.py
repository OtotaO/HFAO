"""Examples tree (SPEC §3 layout, §12.3, §15.2 weeks 9-10).

* Every example directory ships ``app.py`` / ``README.md`` /
  ``requirements.txt`` and its ``app.py`` compiles.
* The smolagents quickstart still carries the SPEC §12.3 lines.
* The framework examples refuse to run (non-zero exit, a clear ``error:``
  line, nothing on stdout) when their framework or API key is missing — they
  never print invented output.
* The two marquee demos run end-to-end in a subprocess, offline, with every
  model API key stripped from the environment and a temp data home, and what
  they print is backed by rows in the DuckDB / control-plane files they leave
  behind.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from hfao.storage.control_plane import ControlPlane
from hfao.storage.duckdb_backend import DuckDBBackend

EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples"

FRAMEWORK_EXAMPLES = [
    "smolagents-quickstart",
    "crewai-research-team",
    "openai-agents-handoff",
    "claude-agent-coder",
    "langgraph-rag",
]
MARQUEE_EXAMPLES = ["multi-framework-a2a", "experiment-prompt-bake-off"]
ALL_EXAMPLES = FRAMEWORK_EXAMPLES + MARQUEE_EXAMPLES

_KEY_VARS = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "HUGGINGFACEHUB_API_TOKEN",
)


def _keyless_env(tmp_path: Path) -> dict[str, str]:
    """The current environment minus every model API key, with temp homes."""
    env = {k: v for k, v in os.environ.items() if k not in _KEY_VARS}
    env["HFAO_DEMO_HOME"] = str(tmp_path / "hfao-home")
    env["HF_HOME"] = str(tmp_path / "hf-home")  # no cached `huggingface-cli login`
    env["HF_HUB_OFFLINE"] = "1"
    return env


def _run(example: str, tmp_path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 — fixed argv, repo-local script
        [sys.executable, str(EXAMPLES_DIR / example / "app.py")],
        env=_keyless_env(tmp_path),
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )


# --------------------------------------------------------------------------- #
# Layout
# --------------------------------------------------------------------------- #


def test_examples_tree_has_every_spec_directory() -> None:
    present = {p.name for p in EXAMPLES_DIR.iterdir() if p.is_dir()}
    assert set(ALL_EXAMPLES) <= present


@pytest.mark.parametrize("example", ALL_EXAMPLES)
def test_example_has_three_files_and_app_compiles(example: str) -> None:
    root = EXAMPLES_DIR / example
    for name in ("app.py", "README.md", "requirements.txt"):
        path = root / name
        assert path.is_file(), f"{example}/{name} missing"
        assert path.read_text().strip(), f"{example}/{name} is empty"
    source = (root / "app.py").read_text()
    compile(source, str(root / "app.py"), "exec")


def test_smolagents_quickstart_matches_spec_12_3() -> None:
    """The §12.3 statements appear verbatim, in order."""
    source = (EXAMPLES_DIR / "smolagents-quickstart" / "app.py").read_text()
    spec_lines = [
        "import hfao",
        "from smolagents import CodeAgent, InferenceClientModel",
        'hfao.init(project="smol-demo")',
        "agent = CodeAgent(model=InferenceClientModel(), tools=[])",
        'with hfao.session(user_id="alice"):',
        '    result = agent.run("What is the capital of France?")',
        "    print(result)",
    ]
    # Ignore trailing lint comments, but not indentation.
    lines = [line.split("  #")[0].rstrip() for line in source.splitlines()]
    cursor = 0
    for wanted in spec_lines:
        matches = [i for i in range(cursor, len(lines)) if lines[i] == wanted]
        assert matches, f"SPEC §12.3 line missing or out of order: {wanted!r}"
        cursor = matches[0] + 1


# --------------------------------------------------------------------------- #
# Framework examples: fail loudly, never fake
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("example", FRAMEWORK_EXAMPLES)
def test_framework_example_refuses_without_framework_or_key(
    example: str, tmp_path: Path
) -> None:
    proc = _run(example, tmp_path)
    assert proc.returncode != 0, proc.stdout
    assert proc.stderr.lstrip().startswith("error:"), proc.stderr
    assert proc.stdout.strip() == "", "must not print output it did not compute"


# --------------------------------------------------------------------------- #
# Marquee demo 1: multi-framework A2A causal attribution
# --------------------------------------------------------------------------- #


def test_multi_framework_a2a_runs_offline_end_to_end(tmp_path: Path) -> None:
    proc = _run("multi-framework-a2a", tmp_path)
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout

    assert "== HFAO multi-framework A2A causal attribution ==" in out
    assert "9 spans accepted over OTLP/HTTP; 9 observations stored in DuckDB" in out
    assert "outcome   : FAILED - fact check failed" in out
    assert "-- Ranked hypotheses (decision support, not verdicts) --" in out
    assert "No API keys were used." in out
    for framework in ("[langgraph]", "[crewai]", "[openai_agents]"):
        assert framework in out

    # Appendix C rule 2: every ranked entry is labelled a hypothesis and none
    # is called a cause / root cause / verdict.
    ranked = re.findall(r"^\d+\. confidence=([\d.]+)  (\S+)  \((.+)\)$", out, re.MULTILINE)
    assert len(ranked) >= 3
    assert all(label.startswith("hypothesis") for _, _, label in ranked)
    confidences = [float(c) for c, _, _ in ranked]
    assert confidences == sorted(confidences, reverse=True)
    assert not re.search(r"root cause|the cause|caused by", out, re.IGNORECASE)
    assert "Top hypothesis: langgraph.node.plan [langgraph]" in out
    assert ranked[0][2] == "hypothesis, replay-verified"
    assert any(label == "hypothesis, judge only, unverified" for _, _, label in ranked)

    # The printout is backed by rows the real pipeline persisted.
    trace_id = re.search(r"^trace_id  : ([0-9a-f]{32})$", out, re.MULTILINE)
    assert trace_id is not None
    backend = DuckDBBackend(str(tmp_path / "hfao-home" / "hfao.duckdb"))
    try:
        observations = backend.get_trace("multi-framework-a2a", trace_id.group(1))
        edges = backend.get_causal_edges("multi-framework-a2a", trace_id.group(1))
    finally:
        backend.close()
    assert len(observations) == 9
    assert sum(o.status == "error" for o in observations) == 1
    assert all(o.session_id == "ctx-analyst-desk-7" for o in observations)
    methods = {e.method for e in edges}
    assert {"STATIC", "LLM_JUDGE", "COUNTERFACTUAL_REPLAY"} <= methods
    by_id = {o.observation_id: o for o in observations}
    replay = [e for e in edges if e.method == "COUNTERFACTUAL_REPLAY"]
    assert [by_id[e.target_observation_id].name for e in replay] == ["langgraph.node.plan"]
    judge = [e for e in edges if e.method == "LLM_JUDGE"]
    assert all(e.judge_model == "deterministic-judge" for e in judge)
    assert {e.edge_type for e in edges} >= {"HANDOFF", "TOOL_DEPENDENCY", "DATAFLOW"}


# --------------------------------------------------------------------------- #
# Marquee demo 2: prompt bake-off with paired statistics
# --------------------------------------------------------------------------- #


def test_experiment_prompt_bake_off_runs_offline_end_to_end(tmp_path: Path) -> None:
    proc = _run("experiment-prompt-bake-off", tmp_path)
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout

    assert "== HFAO experiment: prompt bake-off ==" in out
    assert "status=complete" in out
    assert "-- Verdict: exact_match --" in out
    assert "-- Verdict: levenshtein_ratio --" in out
    assert "95% bootstrap CI" in out
    assert out.count("paired test   : wilcoxon_signed_rank  p_value=") == 2
    assert "No API keys were used." in out

    # The printout is backed by rows the real runner persisted.
    experiment_id = re.search(r"^experiment    : (exp_\w+)", out, re.MULTILINE)
    assert experiment_id is not None
    home = tmp_path / "hfao-home"
    control = ControlPlane(f"sqlite:///{home / 'control.db'}")
    try:
        project = "prompt-bake-off"
        exp = control.get_experiment(project_id=project, experiment_id=experiment_id.group(1))
        definition = control.get_experiment_definition(
            project_id=project, def_id=str(exp["definition_id"])
        )
        items = control.list_dataset_items(
            project_id=project, dataset_id=str(definition["dataset_id"])
        )
        runs = control.list_experiment_runs(project_id=project, experiment_id=exp["id"])
        pairings = control.list_pairings(experiment_id=exp["id"])
        verdicts = control.list_verdicts(experiment_id=exp["id"])
    finally:
        control.close()

    assert exp["status"] == "complete"
    variants = json.loads(definition["variants"])
    assert [v["id"] for v in variants] == ["baseline", "challenger"]
    assert {v["axis"] for v in variants} == {"prompt"}
    assert variants[0]["config_hash"] != variants[1]["config_hash"]
    assert len(pairings) == len(items) >= 20
    assert len(runs) == 2 * len(pairings)
    assert {v["evaluator"] for v in verdicts} == {"exact_match", "levenshtein_ratio"}
    for verdict in verdicts:
        means = json.loads(verdict["mean_by_variant"])
        lows = json.loads(verdict["ci_low_by_variant"])
        highs = json.loads(verdict["ci_high_by_variant"])
        assert verdict["paired_test"] == "wilcoxon_signed_rank"
        assert verdict["n_pairings"] == len(pairings)
        assert verdict["p_value"] is not None and 0.0 <= verdict["p_value"] <= 1.0
        assert json.loads(verdict["ranking"])[0] == max(means, key=lambda k: means[k])
        for vid in ("baseline", "challenger"):
            assert 0.0 <= lows[vid] <= means[vid] <= highs[vid] <= 1.0

    # Scores for the runs landed in the DuckDB hot tier.
    backend = DuckDBBackend(str(home / "hfao.duckdb"))
    try:
        scores = backend.get_scores(project, str(runs[0]["trace_id"]))
    finally:
        backend.close()
    assert {s.name for s in scores} == {"exact_match", "levenshtein_ratio"}
