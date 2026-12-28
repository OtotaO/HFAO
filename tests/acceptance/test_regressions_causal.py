"""Regression tests for confirmed causal-attribution defects (SPEC §8.1).

Each test here failed against the pre-fix code and pins the corrected
behaviour. They sit beside the §8.5 AC subset in ``test_ac_8_causal.py`` /
``test_ac_8_counterfactual.py`` (tests beyond the §14 minimum are allowed).
"""

from __future__ import annotations

import json
import logging
import random
import time
from collections.abc import Iterator, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from hfao.compute.causal import (
    REPLAY_SUPPORTED_FRAMEWORKS,
    DeterministicJudge,
    JudgeHypothesis,
    attribute_failure,
    framework_of,
    is_replay_supported,
    select_judge,
    should_attribute,
    stage1_static,
    stage3_judge,
)
from hfao.compute.causal import pipeline as causal_pipeline
from hfao.compute.causal.counterfactual import (
    DeterministicReplayDriver,
    ReplayOutcome,
    Stage2Result,
    clear_drivers,
    get_driver,
    rank_for_replay,
    register_driver,
    stage2_counterfactual,
)
from hfao.compute.causal.judge import (
    _EXCERPT_CHARS,  # pyright: ignore[reportPrivateUsage]  # private budget under test
    _MAX_PROMPT_CHARS,  # pyright: ignore[reportPrivateUsage]  # private budget under test
    AnthropicJudge,
    HFJudge,
    OpenAIJudge,
    _parse_judge_json,  # pyright: ignore[reportPrivateUsage]  # private parser under test
    _render_trace,  # pyright: ignore[reportPrivateUsage]  # private renderer under test
    _select_candidates,  # pyright: ignore[reportPrivateUsage]  # private helper under test
)
from hfao.config import HFAOConfig, JudgeProvider
from hfao.schema.causal import CausalEdge
from hfao.schema.events import (
    CostBreakdown,
    Observation,
    ObservationType,
    Status,
    TokenUsage,
    ToolCall,
)
from hfao.schema.scores import Score
from hfao.storage.duckdb_backend import DuckDBBackend

_NOW = datetime(2026, 6, 10, 12, 0, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def _isolate_driver_registry() -> Iterator[None]:
    clear_drivers()
    yield
    clear_drivers()


def _obs(
    *,
    obs_id: str,
    name: str = "step",
    obs_type: ObservationType = "GENERATION",
    parent: str | None = None,
    agent_id: str | None = None,
    handoff_target_agent_id: str | None = None,
    input: str | None = None,  # noqa: A002 — matches schema field name
    output: str | None = None,
    status: Status = "ok",
    status_message: str | None = None,
    metadata: dict[str, str] | None = None,
    tool_calls: list[ToolCall] | None = None,
    start_offset_ms: int = 0,
) -> Observation:
    start = _NOW + timedelta(milliseconds=start_offset_ms)
    return Observation(
        project_id="p1",
        trace_id="t1",
        observation_id=obs_id,
        parent_observation_id=parent,
        name=name,
        type=obs_type,
        start_time=start,
        end_time=start + timedelta(milliseconds=10),
        duration_ms=10,
        ingested_at=start,
        status=status,
        status_message=status_message,
        input=input,
        output=output,
        agent_id=agent_id,
        handoff_target_agent_id=handoff_target_agent_id,
        usage=TokenUsage(),
        cost=CostBreakdown(),
        metadata=metadata or {},
        tool_calls=tool_calls or [],
        event_version=1,
    )


def _hint(target_id: str, confidence: float = 0.8) -> CausalEdge:
    return CausalEdge(
        project_id="p1",
        trace_id="t1",
        source_observation_id="o0",
        target_observation_id=target_id,
        edge_type="DECISIVE_ERROR",
        confidence=confidence,
        method="STATIC",
        evidence="hint",
        replay_supported=True,
        computed_at=_NOW,
    )


# --------------------------------------------------------------------------- #
# replay_supported is per target, not trace-wide
# --------------------------------------------------------------------------- #


def _mixed_framework_trace() -> list[Observation]:
    lg = _obs(obs_id="lg", obs_type="AGENT", metadata={"framework": "langgraph"})
    cr = _obs(
        obs_id="cr",
        parent="lg",
        status="error",
        metadata={"framework": "crewai"},
        start_offset_ms=100,
    )
    l2 = _obs(
        obs_id="l2",
        parent="lg",
        metadata={"framework": "langgraph"},
        start_offset_ms=200,
    )
    return [lg, cr, l2]


def test_replay_supported_per_edge_in_mixed_framework_trace() -> None:
    edges = stage1_static(_mixed_framework_trace())
    to_cr = [e for e in edges if e.target_observation_id == "cr"]
    to_l2 = [e for e in edges if e.target_observation_id == "l2"]
    assert to_cr and to_l2
    assert all(e.replay_supported is False for e in to_cr)
    assert all(e.replay_supported is True for e in to_l2)


def test_judge_replay_supported_false_for_crewai_span_in_mixed_trace() -> None:
    obs = _mixed_framework_trace()
    edges = stage3_judge(obs, [], judge=DeterministicJudge())
    on_cr = [e for e in edges if e.target_observation_id == "cr"]
    assert on_cr
    assert all(e.replay_supported is False for e in on_cr)


def test_replay_flag_never_claims_more_than_the_target_framework() -> None:
    obs = _mixed_framework_trace()
    by_id = {o.observation_id: o for o in obs}
    edges = stage1_static(obs) + stage3_judge(obs, [], judge=DeterministicJudge())
    for e in edges:
        if e.replay_supported:
            assert is_replay_supported(framework_of(by_id[e.target_observation_id]))


# --------------------------------------------------------------------------- #
# Framework keys are canonical across the flag and the driver registry
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("driver_key", "tag"),
    [
        ("openai_agents", "openai-agents"),
        ("claude_agent_sdk", "claude-agent-sdk"),
        ("openai_agents", "OpenAI-Agents"),
    ],
)
def test_hyphenated_framework_tag_finds_underscore_driver(
    driver_key: str, tag: str
) -> None:
    stub = DeterministicReplayDriver(framework=driver_key, flips={"x": True})
    register_driver(stub)
    obs = _obs(
        obs_id="x",
        obs_type="AGENT",
        status="error",
        metadata={"framework": tag, "langgraph.thread_id": "t"},
    )
    assert is_replay_supported(framework_of(obs))
    assert get_driver(framework_of(obs)) is stub
    assert len(rank_for_replay([obs], [_hint("x")])) == 1
    result = stage2_counterfactual([obs], [_hint("x")])
    assert [e.method for e in result.edges] == ["COUNTERFACTUAL_REPLAY"]


def test_span_name_prefix_hyphenated_framework_finds_driver() -> None:
    stub = DeterministicReplayDriver(framework="openai_agents")
    register_driver(stub)
    obs = _obs(
        obs_id="x",
        name="openai-agents.run",
        obs_type="AGENT",
        status="error",
        metadata={"langgraph.thread_id": "t"},
    )
    assert get_driver(framework_of(obs)) is stub
    assert len(rank_for_replay([obs], [_hint("x")])) == 1


def test_every_replay_supported_key_resolves_to_a_shipped_driver_key() -> None:
    for key in ("langgraph", "openai_agents", "claude_agent_sdk"):
        register_driver(DeterministicReplayDriver(framework=key))
    for key in REPLAY_SUPPORTED_FRAMEWORKS:
        assert get_driver(key) is not None, key


# --------------------------------------------------------------------------- #
# Stage 1 substring matcher: exact and sub-quadratic
# --------------------------------------------------------------------------- #


def _brute_shares(a: str, b: str, min_len: int) -> bool:
    if len(a) < min_len or len(b) < min_len:
        return False
    return any(b[i : i + min_len] in a for i in range(len(b) - min_len + 1))


def test_shares_substring_matches_brute_force_on_boundaries() -> None:
    from hfao.compute.causal.static import (
        MIN_LEN,
        shares_substring,
    )

    rng = random.Random(1234)

    def rnd(n: int, alphabet: str = "abcdefghij") -> str:
        return "".join(rng.choice(alphabet) for _ in range(n))

    cases: list[tuple[str, str]] = []
    for overlap in (MIN_LEN - 1, MIN_LEN, MIN_LEN + 1):
        shared = "".join(chr(0x4E00 + i) for i in range(overlap))
        # Prefixes put the overlap at the start, straddling 16-char block
        # boundaries, and near the end of either string.
        for pre_a in (0, 1, 15, 16, 17, 40):
            for pre_b in (0, 7, 16, 33):
                a = rnd(pre_a) + shared + rnd(20)
                b = rnd(pre_b) + shared + rnd(5)
                cases.extend([(a, b), (b, a)])
        cases.append((shared, shared))
        cases.append(("x" * 10 + shared, shared + "y"))
        cases.append((rnd(50) + shared, shared))
    cases.extend([("short", "short"), ("a" * 31, "a" * 31), ("a" * 40, "a" * 33)])
    for _ in range(2000):
        cases.append((rnd(rng.randint(0, 120)), rnd(rng.randint(0, 120))))
    for _ in range(500):  # tiny alphabet -> many near-threshold runs
        cases.append(
            (rnd(rng.randint(30, 90), "ab"), rnd(rng.randint(30, 90), "ab"))
        )
    for a, b in cases:
        assert shares_substring(a, b, MIN_LEN) == _brute_shares(a, b, MIN_LEN), (
            a,
            b,
        )


def test_stage1_static_200_spans_with_4k_bodies_under_2s() -> None:
    """§14.3 gate: Stage 1 < 2s on a 200-span trace. ~4 KiB bodies with no
    shared runs used to take minutes (quadratic sliding-window scan)."""
    rng = random.Random(7)
    letters = "abcdefghijklmnopqrstuvwxyz "
    obs = [
        _obs(
            obs_id=f"g{i:03d}",
            parent="root",
            input="".join(rng.choice(letters) for _ in range(4096)),
            output="".join(rng.choice(letters) for _ in range(4096)),
            start_offset_ms=i,
        )
        for i in range(200)
    ]
    t0 = time.perf_counter()
    stage1_static(obs)
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0, f"stage1_static took {elapsed:.2f}s"


# --------------------------------------------------------------------------- #
# Explicit handoffs resolve forward in time
# --------------------------------------------------------------------------- #


def _handoff_pairs(edges: list[CausalEdge]) -> set[tuple[str, str]]:
    return {
        (e.source_observation_id, e.target_observation_id)
        for e in edges
        if e.edge_type == "HANDOFF"
    }


def test_static_handoff_ping_pong_resolves_forward() -> None:
    a1 = _obs(obs_id="a1", agent_id="A", handoff_target_agent_id="B")
    b1 = _obs(
        obs_id="b1", agent_id="B", handoff_target_agent_id="A", start_offset_ms=10
    )
    a2 = _obs(obs_id="a2", agent_id="A", start_offset_ms=20)
    expected = {("a1", "b1"), ("b1", "a2")}
    for order in ([a1, b1, a2], [a2, b1, a1], [b1, a2, a1]):
        assert _handoff_pairs(stage1_static(order)) == expected


def test_static_handoff_self_target_emits_no_edge() -> None:
    s = _obs(obs_id="s", agent_id="A", handoff_target_agent_id="A")
    assert _handoff_pairs(stage1_static([s])) == set()


def test_static_handoff_target_only_in_past_emits_no_edge() -> None:
    b0 = _obs(obs_id="b0", agent_id="B")
    a1 = _obs(
        obs_id="a1", agent_id="A", handoff_target_agent_id="B", start_offset_ms=10
    )
    assert _handoff_pairs(stage1_static([b0, a1])) == set()


# --------------------------------------------------------------------------- #
# TOOL_DEPENDENCY: TOOL input fallback and JSON-escaped arguments
# --------------------------------------------------------------------------- #

_QUOTE = "the quarterly revenue figure was restated to 4.2 million dollars"


def _tool_dep_pairs(edges: list[CausalEdge]) -> list[tuple[str, str]]:
    return [
        (e.source_observation_id, e.target_observation_id)
        for e in edges
        if e.edge_type == "TOOL_DEPENDENCY"
    ]


def test_static_tool_dataflow_from_tool_input() -> None:
    o1 = _obs(obs_id="o1", obs_type="RETRIEVAL", output=f"Found: {_QUOTE}.")
    o2 = _obs(
        obs_id="o2",
        obs_type="TOOL",
        name="fetch",
        input=json.dumps({"q": _QUOTE}),
        start_offset_ms=10,
    )
    assert _tool_dep_pairs(stage1_static([o1, o2])) == [("o1", "o2")]


def test_static_tool_dataflow_from_tool_input_with_empty_tool_call() -> None:
    o1 = _obs(obs_id="o1", obs_type="RETRIEVAL", output=f"Found: {_QUOTE}.")
    o2 = _obs(
        obs_id="o2",
        obs_type="TOOL",
        name="fetch",
        input=json.dumps({"q": _QUOTE}),
        tool_calls=[ToolCall(id="", name="fetch", arguments="")],
        start_offset_ms=10,
    )
    assert _tool_dep_pairs(stage1_static([o1, o2])) == [("o1", "o2")]


def test_static_tool_dataflow_no_duplicate_when_args_and_input_both_quote() -> None:
    args = json.dumps({"q": _QUOTE})
    o1 = _obs(obs_id="o1", obs_type="RETRIEVAL", output=f"Found: {_QUOTE}.")
    o2 = _obs(
        obs_id="o2",
        obs_type="TOOL",
        name="fetch",
        input=args,
        tool_calls=[ToolCall(id="c1", name="fetch", arguments=args)],
        start_offset_ms=10,
    )
    assert _tool_dep_pairs(stage1_static([o1, o2])) == [("o1", "o2")]


def test_static_generation_input_is_not_a_tool_dependency() -> None:
    o1 = _obs(obs_id="o1", obs_type="RETRIEVAL", parent="x", output=_QUOTE)
    o2 = _obs(
        obs_id="o2", obs_type="GENERATION", parent="y", input=_QUOTE, start_offset_ms=10
    )
    assert _tool_dep_pairs(stage1_static([o1, o2])) == []


_JA = "東京の本社で四半期の売上高が四百二十万ドルに修正されたと報告された件について"


@pytest.mark.parametrize(
    "output",
    [
        _JA,
        json.dumps([{"content": _JA}], ensure_ascii=False),
    ],
)
def test_static_tool_dataflow_matches_json_escaped_non_ascii(output: str) -> None:
    assert len(_JA) >= 32
    o1 = _obs(obs_id="o1", obs_type="RETRIEVAL", output=output)
    o2 = _obs(
        obs_id="o2",
        obs_type="TOOL",
        tool_calls=[ToolCall(id="c", name="search", arguments=json.dumps({"q": _JA}))],
        start_offset_ms=10,
    )
    assert _tool_dep_pairs(stage1_static([o1, o2])) == [("o1", "o2")]


def test_static_tool_dataflow_matches_escaped_quotes_and_newlines() -> None:
    text = 'one says "hello"\ntwo says "world"\nthree "ends" it\nfour'
    o1 = _obs(obs_id="o1", obs_type="RETRIEVAL", output=text)
    o2 = _obs(
        obs_id="o2",
        obs_type="TOOL",
        tool_calls=[ToolCall(id="c", name="t", arguments=json.dumps({"q": text}))],
        start_offset_ms=10,
    )
    assert _tool_dep_pairs(stage1_static([o1, o2])) == [("o1", "o2")]


def test_static_tool_dataflow_json_views_no_false_positive() -> None:
    o1 = _obs(
        obs_id="o1",
        obs_type="RETRIEVAL",
        output=json.dumps({"doc": "completely unrelated body about gardening tips"}),
    )
    # Two short leaves that only form a long shared run when concatenated.
    o2 = _obs(
        obs_id="o2",
        obs_type="TOOL",
        tool_calls=[
            ToolCall(
                id="c",
                name="t",
                arguments=json.dumps(
                    {"a": "completely unrelated", "b": " body about gardening"}
                ),
            )
        ],
        start_offset_ms=10,
    )
    assert _tool_dep_pairs(stage1_static([o1, o2])) == []


# --------------------------------------------------------------------------- #
# Stage 3 judge: confidence sanity, reply parsing, prompt bound
# --------------------------------------------------------------------------- #

_HYP = '{"hypotheses": [{"observation_id": "cr", "confidence": 0.7, "reason": "r"}]}'


@pytest.mark.parametrize(
    "reply",
    [
        _HYP,
        f"```json\n{_HYP}\n```",
        f"```json\n{_HYP}\n```\nHope this helps!",
        f"Here is my answer:\n{_HYP}",
        f"{_HYP}\nLet me know if you need more.",
        'Note {not json} then ' + _HYP,
    ],
)
def test_parse_judge_json_tolerates_fences_and_prose(reply: str) -> None:
    assert _parse_judge_json(reply) == [JudgeHypothesis("cr", 0.7, "r")]


@pytest.mark.parametrize(
    "reply", ["I cannot determine the cause.", "[1]", '"str"', "null", "5", ""]
)
def test_parse_judge_json_raises_when_no_object(reply: str) -> None:
    with pytest.raises(ValueError):
        _parse_judge_json(reply)


@pytest.mark.parametrize("end", ["", ",", ", {", ', {"observation_id": "b"', "]"])
def test_parse_judge_json_raises_when_the_envelope_is_cut(end: str) -> None:
    """A complete entry inside a cut-off envelope is not the whole answer."""
    for fence in ("", "```json\n"):
        with pytest.raises(ValueError):
            _parse_judge_json(fence + _HYP.removesuffix("]}") + end)


@pytest.mark.parametrize(
    "reply",
    [
        "{}", '{"hypotheses": {"a": 1}}', '{"hypotheses": null}', '{"hypotheses": [1]}',
        '{"hypotheses": [{"confidence": 0.5}]}',
    ],
)
def test_parse_judge_json_raises_without_a_usable_list(reply: str) -> None:
    """Q-64: only an empty list blames nothing."""
    assert _parse_judge_json('{"hypotheses": []}') == []
    with pytest.raises(ValueError):
        _parse_judge_json(reply)


@pytest.mark.parametrize("bad", ["NaN", '"nan"', "Infinity", "-Infinity", "true"])
def test_parse_judge_json_drops_non_finite_or_bool_confidence(bad: str) -> None:
    reply = (
        '{"hypotheses": ['
        f'{{"observation_id": "x", "confidence": {bad}, "reason": "junk"}},'
        '{"observation_id": "y", "confidence": 0.6, "reason": "real"}]}'
    )
    assert _parse_judge_json(reply) == [JudgeHypothesis("y", 0.6, "real")]


class _FixedJudge:
    model = "fixed"

    def __init__(self, hyps: list[JudgeHypothesis]) -> None:
        self._hyps = hyps

    def attribute(
        self,
        observations: Sequence[Observation],
        candidates: Sequence[Observation],
    ) -> list[JudgeHypothesis]:
        del observations, candidates
        return self._hyps


def test_stage3_drops_nan_confidence_hypothesis() -> None:
    a = _obs(obs_id="a", status="error")
    b = _obs(obs_id="b", status="error", start_offset_ms=5)
    judge = _FixedJudge(
        [JudgeHypothesis("a", float("nan"), "junk"), JudgeHypothesis("b", 0.6, "real")]
    )
    edges = stage3_judge([a, b], [], judge=judge)
    assert [(e.target_observation_id, e.confidence) for e in edges] == [("b", 0.6)]
    assert all(0.0 <= e.confidence <= 1.0 for e in edges)


@pytest.fixture
def backend(tmp_path: Path) -> Iterator[DuckDBBackend]:
    b = DuckDBBackend(str(tmp_path / "hfao.duckdb"))
    b.init_schema()
    yield b
    b.close()


class _ReplyJudge:
    """Judge that parses a canned raw reply, like the provider judges do."""

    model = "reply"

    def __init__(self, reply: str) -> None:
        self._reply = reply

    def attribute(
        self,
        observations: Sequence[Observation],
        candidates: Sequence[Observation],
    ) -> list[JudgeHypothesis]:
        del observations, candidates
        return _parse_judge_json(self._reply)


def _error_trace() -> list[Observation]:
    root = _obs(obs_id="root", obs_type="AGENT")
    err = _obs(
        obs_id="err", parent="root", status="error", start_offset_ms=10
    )
    return [root, err]


def test_pipeline_unparseable_judge_reply_sets_skipped_judge(
    backend: DuckDBBackend, caplog: pytest.LogCaptureFixture
) -> None:
    backend.write_events(_error_trace())
    with caplog.at_level(logging.WARNING, logger="hfao.compute.causal.pipeline"):
        result = attribute_failure(
            backend,
            project_id="p1",
            trace_id="t1",
            config=HFAOConfig(),
            judge=_ReplyJudge("no json here"),
            persist=False,
        )
    assert result.skipped_judge is True
    assert result.static_edge_count >= 1
    assert any(
        r.name == "hfao.compute.causal.pipeline"
        and r.levelno == logging.WARNING
        and "t1" in r.getMessage()
        for r in caplog.records
    )


def test_pipeline_empty_hypotheses_is_not_skipped(backend: DuckDBBackend) -> None:
    backend.write_events(_error_trace())
    result = attribute_failure(
        backend,
        project_id="p1",
        trace_id="t1",
        config=HFAOConfig(),
        judge=_ReplyJudge('{"hypotheses": []}'),
        persist=False,
    )
    assert result.skipped_judge is False
    assert result.judge_edge_count == 0


def test_render_trace_bounded_for_large_trace() -> None:
    obs = [_obs(obs_id="root", obs_type="AGENT", name="root")]
    for i in range(1, 10_000):
        # A long chain so ancestor trajectories are deep, with bulky names.
        obs.append(
            _obs(
                obs_id=f"o{i:05d}",
                parent=obs[-1].observation_id,
                name="step-" + "x" * 150,
                input="y" * 2000,
                output="z" * 2000,
                start_offset_ms=i,
            )
        )
    obs.append(
        _obs(obs_id="leaf", parent="o09999", status="error", start_offset_ms=20_000)
    )
    for i in (100, 2000, 7000):
        obs[i] = _obs(
            obs_id=obs[i].observation_id,
            parent=obs[i].parent_observation_id,
            status="error",
            input="w" * 5000,
            start_offset_ms=i,
        )
    cands = _select_candidates(obs, [], k=5)
    assert len(cands) == 4
    rendered = _render_trace(obs, cands)
    assert len(rendered) <= _MAX_PROMPT_CHARS
    parsed = json.loads(rendered)
    for c in cands:
        assert c.observation_id in rendered
        assert c.observation_id in parsed["candidates"]


def test_render_trace_only_candidate_trajectories() -> None:
    root = _obs(obs_id="root", obs_type="AGENT")
    mid = _obs(obs_id="mid", parent="root", start_offset_ms=1)
    leaf = _obs(obs_id="leaf", parent="mid", status="error", start_offset_ms=2)
    sibling = _obs(obs_id="unrelated-sibling", parent="root", start_offset_ms=3)
    rendered = _render_trace([root, mid, leaf, sibling], [leaf])
    assert "unrelated-sibling" not in rendered
    traj = json.loads(rendered)["trajectories"][0]["trajectory"]
    assert [s["observation_id"] for s in traj] == ["root", "mid", "leaf"]


def test_render_trace_includes_truncated_io() -> None:
    big = "".join(chr(ord("a") + i % 26) for i in range(10_000))
    o = _obs(obs_id="o", status="error", input=big, output="short out")
    step = json.loads(_render_trace([o], [o]))["trajectories"][0]["trajectory"][0]
    assert big.startswith(step["input"])
    assert 0 < len(step["input"]) <= _EXCERPT_CHARS
    assert step["output"] == "short out"


# --------------------------------------------------------------------------- #
# Pipeline runs Stage 2 before Stage 3 (§8.1 pseudocode)
# --------------------------------------------------------------------------- #


def _lg(
    obs_id: str,
    *,
    parent: str | None = None,
    status: Status = "ok",
    start_offset_ms: int = 0,
) -> Observation:
    return _obs(
        obs_id=obs_id,
        obs_type="AGENT",
        parent=parent,
        status=status,
        start_offset_ms=start_offset_ms,
        metadata={"framework": "langgraph", "langgraph.thread_id": f"t-{obs_id}"},
    )


def test_pipeline_runs_stage2_before_stage3_per_spec_8_1(
    backend: DuckDBBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    register_driver(DeterministicReplayDriver(flips={"lg1": True}))
    backend.write_events(
        [_lg("root"), _lg("lg1", parent="root", status="error", start_offset_ms=10)]
    )
    calls: list[str] = []
    stage2_hints: list[CausalEdge] = []
    stage3_hints: list[CausalEdge] = []
    real_stage2 = causal_pipeline.stage2_counterfactual
    real_stage3 = causal_pipeline.stage3_judge

    def rec_stage2(
        observations: list[Observation],
        hint_edges: list[CausalEdge],
        *,
        project_id: str | None = None,
        trace_id: str | None = None,
    ) -> Stage2Result:
        calls.append("stage2")
        stage2_hints.extend(hint_edges)
        return real_stage2(
            observations, hint_edges, project_id=project_id, trace_id=trace_id
        )

    def rec_stage3(
        observations: list[Observation],
        hint_edges: list[CausalEdge],
        *,
        judge: DeterministicJudge,
    ) -> list[CausalEdge]:
        calls.append("stage3")
        stage3_hints.extend(hint_edges)
        return real_stage3(observations, hint_edges, judge=judge)

    monkeypatch.setattr(causal_pipeline, "stage2_counterfactual", rec_stage2)
    monkeypatch.setattr(causal_pipeline, "stage3_judge", rec_stage3)
    result = attribute_failure(
        backend,
        project_id="p1",
        trace_id="t1",
        config=HFAOConfig(),
        judge=DeterministicJudge(),
        persist=False,
    )
    assert calls == ["stage2", "stage3"]
    assert stage2_hints and all(e.method != "LLM_JUDGE" for e in stage2_hints)
    assert any(e.method == "COUNTERFACTUAL_REPLAY" for e in stage3_hints)
    assert result.stage2_flipped == 1


# --------------------------------------------------------------------------- #
# Stage 2 counters and candidate filtering
# --------------------------------------------------------------------------- #


def test_rank_skips_non_replayable_before_truncation() -> None:
    register_driver(DeterministicReplayDriver(flips={"lg6": True}))
    blocked = [_lg(f"lg{i}", status="error") for i in range(1, 6)]
    for o in blocked:
        o.metadata.pop("langgraph.thread_id")
    replayable = _lg("lg6", status="error")
    obs = [*blocked, replayable]
    hints = [_hint(o.observation_id, 0.9) for o in blocked] + [_hint("lg6", 0.5)]
    ranked = rank_for_replay(obs, hints)
    assert [c.observation.observation_id for c in ranked] == ["lg6"]
    result = stage2_counterfactual(obs, hints)
    assert [e.target_observation_id for e in result.edges] == ["lg6"]
    assert result.candidates_evaluated == 1
    assert result.candidates_skipped_unsupported == 5


def test_stage2_evaluated_counts_only_attempted_replays() -> None:
    register_driver(DeterministicReplayDriver())
    o = _lg("lg1", status="error")
    o.metadata.pop("langgraph.thread_id")
    result = stage2_counterfactual([o], [_hint("lg1")])
    assert result.candidates_evaluated == 0
    assert result.candidates_skipped_unsupported == 1


def test_stage2_empty_branch_reports_candidates_not_spans() -> None:
    crew = [
        _obs(obs_id=f"c{i}", obs_type="AGENT", metadata={"framework": "crewai"})
        for i in range(7)
    ]
    assert stage2_counterfactual(crew, []).candidates_skipped_unsupported == 0
    assert stage2_counterfactual(crew, [_hint("c0")]).candidates_skipped_unsupported == 1


class _ErrorFlipDriver:
    framework = "langgraph"

    def can_replay(self, observation: Observation) -> bool:
        del observation
        return True

    def replay(
        self, *, trace: Sequence[Observation], candidate: Observation
    ) -> ReplayOutcome:
        del trace
        return ReplayOutcome(
            framework="langgraph",
            observation_id=candidate.observation_id,
            flipped=True,
            new_status="ok",
            evidence="x",
            driver_error="resume failed",
        )


def test_stage2_no_edge_when_outcome_has_driver_error() -> None:
    register_driver(_ErrorFlipDriver())
    result = stage2_counterfactual([_lg("lg1", status="error")], [_hint("lg1")])
    assert result.edges == []
    assert any("resume failed" in e for e in result.driver_errors)


# --------------------------------------------------------------------------- #
# Regressions: §8.1 score trigger, duplicate edges, re-run semantics, judge
# provider chain (Q-1)
# --------------------------------------------------------------------------- #


def _success(value: float) -> Score:
    return Score(
        project_id="p1", trace_id="t1", name="success", value=value,
        source="API", timestamp=_NOW,
    )


def test_should_attribute_success_score_trigger() -> None:
    ok = [_obs(obs_id="a1")]
    assert should_attribute(ok, [_success(0.2)]) is True
    assert should_attribute(ok, [_success(0.5)]) is False
    assert should_attribute(ok, [_success(0.9)]) is False
    assert should_attribute([_obs(obs_id="a1", status="error")], []) is True


def test_pipeline_triggers_on_low_success_score(backend: DuckDBBackend) -> None:
    backend.write_events([_obs(obs_id="o1"), _obs(obs_id="o2", start_offset_ms=50)])
    backend.write_scores([_success(0.2)])
    result = attribute_failure(
        backend, project_id="p1", trace_id="t1",
        config=HFAOConfig(), judge=DeterministicJudge(),
    )
    assert result.edges, "a success score < 0.5 is a §8.1 trigger"


def test_pipeline_no_trigger_on_passing_success_score(backend: DuckDBBackend) -> None:
    backend.write_events([_obs(obs_id="o1")])
    backend.write_scores([_success(0.5)])
    result = attribute_failure(
        backend, project_id="p1", trace_id="t1",
        config=HFAOConfig(), judge=DeterministicJudge(),
    )
    assert result.edges == []


def test_static_tool_dependency_one_edge_per_pair() -> None:
    quote = "the quick brown fox jumps over the lazy dog and runs"
    search = _obs(
        obs_id="o1", obs_type="RETRIEVAL", name="search",
        output=quote + " — and more padding to push it well past 32 chars",
    )
    tool = _obs(
        obs_id="o2", obs_type="TOOL", name="multi",
        tool_calls=[
            ToolCall(id="c1", name="fetch", arguments='{"q": "' + quote + '"}'),
            ToolCall(id="c2", name="lookup", arguments='{"k": "' + quote + '"}'),
        ],
        start_offset_ms=100,
    )
    edges = [e for e in stage1_static([search, tool]) if e.edge_type == "TOOL_DEPENDENCY"]
    assert [(e.source_observation_id, e.target_observation_id) for e in edges] == [
        ("o1", "o2")
    ]


class _ScriptedJudge:
    model = "scripted"

    def __init__(self, hyps: list[JudgeHypothesis]) -> None:
        self._hyps = hyps

    def attribute(
        self, observations: Sequence[Observation], candidates: Sequence[Observation]
    ) -> list[JudgeHypothesis]:
        del observations, candidates
        return list(self._hyps)


class _Shown:
    """Records what it was shown and blames nothing."""

    model = "shown"

    def __init__(self) -> None:
        self.ids: list[str] = []

    def attribute(
        self, observations: Sequence[Observation], candidates: Sequence[Observation]
    ) -> list[JudgeHypothesis]:
        del observations
        self.ids = [c.observation_id for c in candidates]
        return []


def _shown(obs: list[Observation]) -> list[str]:
    judge = _Shown()
    stage3_judge(obs, stage1_static(obs), judge=judge)
    return judge.ids


def test_the_judge_is_shown_what_failed_first() -> None:
    """Q-65: in a long trace every step is the target of an equal static edge."""
    root = _obs(obs_id="root", status="error")
    steps = [
        _obs(
            obs_id=f"s{i:02}", parent="root", start_offset_ms=i + 1,
            status="error" if i in (30, 45) else "ok",
        )
        for i in range(60)
    ]
    shown = _shown([root, *steps])
    # The root failed only because a step in it did.
    assert shown[:3] == ["s30", "s45", "root"]
    assert len(shown) == 5
    # Whatever order the store returns them in.
    assert _shown([*reversed(steps), root])[:3] == ["s30", "s45", "root"]


def test_failed_ancestors_do_not_push_out_the_step_that_failed() -> None:
    chain = [
        _obs(
            obs_id=f"c{i}", parent=f"c{i - 1}" if i else None, start_offset_ms=i,
            # The failure also crosses a step that caught it.
            status="ok" if i == 7 else "error",
        )
        for i in range(10)
    ]
    assert _shown(chain) == ["c9", "c0", "c1", "c2", "c3"]


def test_candidates_of_a_trace_without_a_failed_step() -> None:
    """Static edges, or else the latest steps; a parent loop ends."""
    root = _obs(obs_id="root")
    child = _obs(obs_id="child", parent="root", start_offset_ms=1)
    assert _shown([root, child]) == ["child"]
    assert _shown([root]) == ["root"]
    loop = [
        _obs(obs_id="a", parent="b", status="error"),
        _obs(obs_id="b", parent="a", status="error"),
    ]
    assert sorted(_shown(loop)) == ["a", "b"]


def test_judge_dedups_repeated_observation_id() -> None:
    o = _obs(obs_id="x", status="error")
    judge = _ScriptedJudge(
        [JudgeHypothesis("x", 0.4, "weak"), JudgeHypothesis("x", 0.9, "strong")]
    )
    edges = stage3_judge([o], [], judge=judge)
    assert [(e.source_observation_id, e.confidence) for e in edges] == [("x", 0.9)]
    assert edges[0].evidence == "strong"


def test_pipeline_rerun_with_different_judge_verdict_replaces_hypothesis(
    backend: DuckDBBackend,
) -> None:
    backend.write_events(
        [_obs(obs_id="x", status="error"), _obs(obs_id="y", status="error",
                                                start_offset_ms=50)]
    )
    for blamed in ("x", "y"):
        attribute_failure(
            backend, project_id="p1", trace_id="t1", config=HFAOConfig(),
            judge=_ScriptedJudge([JudgeHypothesis(blamed, 0.9, "it")]),
        )
    judged = {
        e.source_observation_id
        for e in backend.get_causal_edges("p1", "t1")
        if e.method == "LLM_JUDGE"
    }
    assert judged == {"y"}


@pytest.fixture
def no_judge_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for var in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "HF_TOKEN",
                "HUGGING_FACE_HUB_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HF_HOME", "/nonexistent-hfao-test")
    return monkeypatch


def _fake_installed(monkeypatch: pytest.MonkeyPatch, *names: str) -> None:
    import importlib.util

    real = importlib.util.find_spec

    def fake(name: str, package: str | None = None) -> object:
        if name in ("anthropic", "openai"):
            return object() if name in names else None
        return real(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", fake)


def test_select_judge_falls_back_to_openai_with_its_model(
    no_judge_env: pytest.MonkeyPatch,
) -> None:
    _fake_installed(no_judge_env, "openai")
    no_judge_env.setenv("OPENAI_API_KEY", "sk-test")
    judge = select_judge(HFAOConfig())
    assert isinstance(judge, OpenAIJudge)
    assert judge.model == "gpt-6-luna"


def test_select_judge_prefers_anthropic_when_usable(
    no_judge_env: pytest.MonkeyPatch,
) -> None:
    _fake_installed(no_judge_env, "anthropic", "openai")
    no_judge_env.setenv("ANTHROPIC_API_KEY", "a")
    no_judge_env.setenv("OPENAI_API_KEY", "o")
    judge = select_judge(HFAOConfig())
    assert isinstance(judge, AnthropicJudge)
    assert judge.model == "claude-haiku-4-5"


def test_select_judge_openai_provider_model(no_judge_env: pytest.MonkeyPatch) -> None:
    _fake_installed(no_judge_env, "openai")
    no_judge_env.setenv("OPENAI_API_KEY", "o")
    default = select_judge(HFAOConfig(judge_provider="openai"))
    assert isinstance(default, OpenAIJudge)
    assert default.model == "gpt-6-luna"
    custom = select_judge(HFAOConfig(judge_provider="openai", judge_model="gpt-4o"))
    assert isinstance(custom, OpenAIJudge)
    assert custom.model == "gpt-4o"


def test_select_judge_hf_never_gets_anthropic_model(
    no_judge_env: pytest.MonkeyPatch,
) -> None:
    _fake_installed(no_judge_env)
    no_judge_env.setenv("HF_TOKEN", "hf_test")
    judge = select_judge(HFAOConfig(judge_provider="hf", judge_model="Qwen/Qwen3-8B"))
    assert isinstance(judge, HFJudge)
    assert judge.model == "Qwen/Qwen3-8B"


def test_no_judge_available_skips_stage3(
    no_judge_env: pytest.MonkeyPatch,
    backend: DuckDBBackend,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """No usable provider: no stub edges, Stage 3 skipped and logged (Q-29)."""
    import logging

    _fake_installed(no_judge_env)
    assert not isinstance(select_judge(HFAOConfig()), DeterministicJudge)
    backend.write_events([_obs(obs_id="o1", status="error")])
    with caplog.at_level(logging.WARNING, logger="hfao.compute.causal.pipeline"):
        result = attribute_failure(
            backend, project_id="p1", trace_id="t1", config=HFAOConfig(),
        )
    assert result.skipped_judge is True
    assert result.judge_edge_count == 0
    assert "no judge provider is available" in caplog.text


@pytest.mark.parametrize(
    ("provider", "model"),
    [("openai", "gpt-4o"), ("hf", "meta-llama/Llama-3.1-8B-Instruct")],
)
def test_select_judge_anthropic_fallback_never_gets_foreign_model(
    no_judge_env: pytest.MonkeyPatch, provider: JudgeProvider, model: str
) -> None:
    """HFAO_JUDGE_MODEL meant for another provider is not sent to Anthropic."""
    _fake_installed(no_judge_env, "anthropic")
    no_judge_env.setenv("ANTHROPIC_API_KEY", "a")
    judge = select_judge(
        HFAOConfig(judge_provider=provider, judge_model=model)
    )
    assert isinstance(judge, AnthropicJudge)
    assert judge.model == "claude-haiku-4-5"


def test_select_judge_anthropic_provider_keeps_custom_model(
    no_judge_env: pytest.MonkeyPatch,
) -> None:
    _fake_installed(no_judge_env, "anthropic")
    no_judge_env.setenv("ANTHROPIC_API_KEY", "a")
    judge = select_judge(HFAOConfig(judge_model="claude-sonnet-4-5"))
    assert isinstance(judge, AnthropicJudge)
    assert judge.model == "claude-sonnet-4-5"
