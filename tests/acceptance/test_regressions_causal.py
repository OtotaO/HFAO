"""Regression tests for confirmed causal-attribution defects (SPEC §8.1).

Each test here failed against the pre-fix code and pins the corrected
behaviour. They sit beside the §8.5 AC subset in ``test_ac_8_causal.py`` /
``test_ac_8_counterfactual.py`` (tests beyond the §14 minimum are allowed).
"""

from __future__ import annotations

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
