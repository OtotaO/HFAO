"""Regression tests for confirmed causal-attribution defects (SPEC §8.1).

Each test here failed against the pre-fix code and pins the corrected
behaviour. They sit beside the §8.5 AC subset in ``test_ac_8_causal.py`` /
``test_ac_8_counterfactual.py`` (tests beyond the §14 minimum are allowed).
"""

from __future__ import annotations

import json
import random
import time
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone

import pytest
from hfao.compute.causal import (
    REPLAY_SUPPORTED_FRAMEWORKS,
    DeterministicJudge,
    framework_of,
    is_replay_supported,
    stage1_static,
    stage3_judge,
)
from hfao.compute.causal.counterfactual import (
    DeterministicReplayDriver,
    clear_drivers,
    get_driver,
    rank_for_replay,
    register_driver,
    stage2_counterfactual,
)
from hfao.schema.causal import CausalEdge
from hfao.schema.events import (
    CostBreakdown,
    Observation,
    ObservationType,
    Status,
    TokenUsage,
    ToolCall,
)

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
