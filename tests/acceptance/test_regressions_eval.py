"""Regression tests for confirmed eval-engine defects (SPEC §8.2, §16 Q-10a).

Each test here failed against the pre-fix code and pins the corrected
behaviour. They extend, not replace, the §14 acceptance minimum in
``test_ac_8_eval.py`` / ``test_ac_4_experiments.py``.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from hfao.compute.causal.judge import DeterministicJudge
from hfao.compute.eval import EvalContext
from hfao.compute.eval.builtin import (
    DeterministicRubricJudge,
    LLMJudgeEvaluator,
)

# --------------------------------------------------------------------------- #
# llm_judge: the rubric, input, output and expected output reach the judge
# --------------------------------------------------------------------------- #


class _SpyJudge:
    model = "spy-judge"

    def __init__(self, reply: str = '{"value": 0.7, "reason": "ok"}') -> None:
        self.reply = reply
        self.calls: list[tuple[str, str]] = []
        self.attribute_calls = 0

    def score(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        return self.reply

    def attribute(self, _obs: Any, _cands: Any) -> list[Any]:
        self.attribute_calls += 1
        return []


def test_llm_judge_sends_rubric_and_context_to_judge() -> None:
    spy = _SpyJudge()
    ev = LLMJudgeEvaluator(rubric="be polite", judge=spy)
    score = ev(
        EvalContext(input="greet me", output="hello there", expected_output="hi")
    )
    assert len(spy.calls) == 1
    system, user = spy.calls[0]
    assert "eval judge" in system
    assert "causal-attribution" not in system
    payload = json.loads(user)
    assert payload["rubric"] == "be polite"
    assert payload["input"] == "greet me"
    assert payload["output"] == "hello there"
    assert payload["expected_output"] == "hi"
    assert spy.attribute_calls == 0
    assert score.value == pytest.approx(0.7)
    assert score.source == "LLM_JUDGE"
    assert score.judge_model == "spy-judge"


def test_llm_judge_score_depends_on_output_with_deterministic_judge() -> None:
    for judge in (DeterministicRubricJudge(), DeterministicJudge()):
        ev = LLMJudgeEvaluator(rubric="correct answer", judge=judge)
        good = ev(EvalContext(input="2+2", output="4", expected_output="4"))
        bad = ev(EvalContext(input="2+2", output="garbage", expected_output="4"))
        assert good.value == 1.0
        assert bad.value == 0.0


def test_llm_judge_deterministic_without_expected_is_none() -> None:
    ev = LLMJudgeEvaluator(rubric="x", judge=DeterministicRubricJudge())
    score = ev(EvalContext(input="q", output="a"))
    assert score.value is None
    assert score.source == "LLM_JUDGE"


@pytest.mark.parametrize(
    "reply",
    ["not json at all", "[1, 2]", '{"reason": "no value"}', '{"value": "high"}'],
)
def test_llm_judge_unparsable_reply_is_none(reply: str) -> None:
    ev = LLMJudgeEvaluator(rubric="x", judge=_SpyJudge(reply))
    score = ev(EvalContext(input="q", output="a", expected_output="a"))
    assert score.value is None
    assert score.source == "LLM_JUDGE"


def test_llm_judge_code_fenced_reply_is_parsed() -> None:
    ev = LLMJudgeEvaluator(
        rubric="x", judge=_SpyJudge('```json\n{"value": 0.3, "reason": "meh"}\n```')
    )
    score = ev(EvalContext(input="q", output="a"))
    assert score.value == pytest.approx(0.3)
    assert score.comment == "meh"


def test_llm_judge_raising_judge_is_none() -> None:
    class Boom:
        model = "boom"

        def score(self, _s: str, _u: str) -> str:
            raise RuntimeError("provider down")

    score = LLMJudgeEvaluator(rubric="x", judge=Boom())(
        EvalContext(input="q", output="a")
    )
    assert score.value is None
    assert score.source == "LLM_JUDGE"
    assert "provider down" in (score.comment or "")


def test_llm_judge_attribute_only_judge_is_not_graded() -> None:
    class AttributeOnly:
        model = "attr-only"

        def attribute(self, _obs: Any, _cands: Any) -> list[Any]:
            return []

    score = LLMJudgeEvaluator(rubric="x", judge=AttributeOnly())(
        EvalContext(input="q", output="a", expected_output="a")
    )
    assert score.value is None
    assert score.judge_model == "attr-only"
