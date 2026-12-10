"""Regression tests for confirmed eval-engine defects (SPEC §8.2, §16 Q-10a).

Each test here failed against the pre-fix code and pins the corrected
behaviour. They extend, not replace, the §14 acceptance minimum in
``test_ac_8_eval.py`` / ``test_ac_4_experiments.py``.
"""

from __future__ import annotations

import json
import math
import random
import statistics
from typing import Any

import pytest
from hfao.compute.causal.judge import DeterministicJudge
from hfao.compute.eval import EvalContext
from hfao.compute.eval.builtin import (
    DeterministicRubricJudge,
    LLMJudgeEvaluator,
)
from hfao.compute.eval.experiments import (
    _paired_t,  # pyright: ignore[reportPrivateUsage]  # unit-testing the stats helper
    _sign_test,  # pyright: ignore[reportPrivateUsage]  # unit-testing the stats helper
    compute_verdicts,
)
from hfao.schema.experiments import Variant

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


# --------------------------------------------------------------------------- #
# Paired statistics (experiments.py)
# --------------------------------------------------------------------------- #


def _diffs_with_t(t: float, n: int) -> list[float]:
    """n paired differences whose one-sample t statistic is exactly ``t``."""
    base = [float((-1) ** i) for i in range(n)]
    if n % 2:
        base[-1] = 0.0
    m = statistics.fmean(base)
    sd = statistics.stdev(base)
    shift = t / math.sqrt(n)
    return [(x - m) / sd + shift for x in base]


def test_paired_t_matches_student_t() -> None:
    assert _paired_t([0.1, 0.2, 0.4], [0.0, 0.0, 0.0]) == pytest.approx(
        0.11808, abs=1e-4
    )
    # Two-sided 5% critical values of Student-t.
    for t, n in ((12.706, 2), (4.303, 3), (2.228, 11), (2.042, 31)):
        p = _paired_t(_diffs_with_t(t, n), [0.0] * n)
        assert p == pytest.approx(0.05, abs=1e-3), (t, n, p)


def test_paired_t_null_false_positive_rate_is_nominal() -> None:
    rng = random.Random(7)
    trials = 5000
    rejections = 0
    for _ in range(trials):
        a = [rng.gauss(0.0, 1.0) for _ in range(3)]
        b = [rng.gauss(0.0, 1.0) for _ in range(3)]
        p = _paired_t(a, b)
        assert p is not None
        if p < 0.05:
            rejections += 1
    assert rejections / trials < 0.08


_AB = [
    Variant(id="a", name="A", axis="prompt", config_hash="sha256:a", config={}),
    Variant(id="b", name="B", axis="prompt", config_hash="sha256:b", config={}),
]


def test_paired_t_verdict_p_value_end_to_end() -> None:
    [verdict] = compute_verdicts(
        experiment_id="e1",
        variants=_AB,
        evaluator_ids=["m"],
        paired_samples={"m": {"a": [0.1, 0.2, 0.4], "b": [0.0, 0.0, 0.0]}},
        bootstrap_iterations=50,
        paired_test="paired_t",
    )
    assert verdict.p_value == pytest.approx(0.11808, abs=1e-4)


def test_sign_test_is_symmetric_in_variant_order() -> None:
    cases: list[tuple[list[float], list[float]]] = [
        ([1.0] * 5, [0.0] * 5),
        ([1.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]),
        ([0.3, 0.9, 0.1, 0.5, 0.7], [0.2, 0.1, 0.4, 0.6, 0.6]),
    ]
    for a, b in cases:
        assert _sign_test(a, b) == pytest.approx(_sign_test(b, a))
    assert _sign_test([1.0] * 5, [0.0] * 5) == pytest.approx(0.0625)
    assert _sign_test([0.0] * 5, [1.0] * 5) == pytest.approx(0.0625)
    p = _sign_test([0.0] * 20, [1.0] * 20)
    assert p is not None and p < 0.001
    assert _sign_test([1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1]) == 1.0


def test_sign_test_verdict_second_variant_wins() -> None:
    [verdict] = compute_verdicts(
        experiment_id="e1",
        variants=_AB,
        evaluator_ids=["m"],
        paired_samples={"m": {"a": [0.0] * 8, "b": [1.0] * 8}},
        bootstrap_iterations=50,
        paired_test="sign_test",
    )
    assert verdict.ranking[0] == "b"
    assert verdict.p_value is not None and verdict.p_value < 0.05


def test_compute_verdicts_rejects_zero_bootstrap_iterations() -> None:
    with pytest.raises(ValueError, match="bootstrap_iterations"):
        compute_verdicts(
            experiment_id="e1",
            variants=_AB[:1],
            evaluator_ids=["m"],
            paired_samples={"m": {"a": [1.0, 0.0]}},
            bootstrap_iterations=0,
        )
