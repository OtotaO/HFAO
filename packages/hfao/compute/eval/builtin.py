"""Built-in evaluators (SPEC §8.2).

Eight evaluators land here:

  * ``exact_match``       — strict equality, normalised (JSON-looking
    strings are canonicalised on both sides).
  * ``regex_match``       — regex ``pattern`` (configured per call) matches.
  * ``json_schema_match`` — JSON Schema validation via ``jsonschema`` or a
    lightweight fallback when that optional dep is absent.
  * ``levenshtein_ratio`` — 1 - edit_distance / max(len) (pure-Python).
  * ``llm_judge``         — judge-model rubric eval (same provider chain
    as :mod:`hfao.compute.causal.judge`, separate rubric-scoring call).
  * ``latency_p95``       — p95 of ``metadata['latencies_ms']`` if present.
  * ``cost_per_call``     — ``metadata['cost_usd']`` as a numeric score.
  * ``tool_use_correct``  — tool-call sequence equality vs ``expected_output``.

Every evaluator is registered with :func:`hfao.compute.eval.engine.register`
at import time, so ``from hfao.compute.eval import resolve`` then
``resolve("exact_match")`` works without explicit construction.

Each evaluator's ``__call__`` returns a :class:`Score` populated with:
  * ``name``     = evaluator name
  * ``source``   = ``HEURISTIC`` (numeric/lexical) or ``LLM_JUDGE``
  * ``value``    = numeric in [0.0, 1.0]
  * ``comment``  = short human-readable rationale
  * ``timestamp`` = ``datetime.now(timezone.utc)``

The runner attaches ``project_id`` / ``trace_id`` / ``observation_id`` /
``eval_run_id`` to each Score before persistence (the evaluator doesn't know
about the run it's part of).
"""

from __future__ import annotations

import json
import math
import re
import statistics
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Protocol, cast, runtime_checkable

from hfao.compute.eval.engine import EvalContext, Evaluator, register
from hfao.schema.scores import Score

if TYPE_CHECKING:
    from hfao.compute.causal.judge import Judge


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _empty_score(name: str, comment: str) -> Score:
    return Score(
        project_id="",
        trace_id="",
        observation_id=None,
        name=name,
        value=0.0,
        source="HEURISTIC",
        comment=comment,
        timestamp=_now(),
    )


def _no_data_score(name: str, comment: str) -> Score:
    """A score for "nothing to measure": ``value=None`` (nullable per §4), so
    missing data is not reported as the worst possible grade."""
    return Score(
        project_id="",
        trace_id="",
        observation_id=None,
        name=name,
        value=None,
        source="HEURISTIC",
        comment=comment,
        timestamp=_now(),
    )


def _finite_float(raw: Any) -> float | None:
    """``float(raw)`` if it parses and is finite, else ``None``."""
    if raw is None or isinstance(raw, bool):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def canonical_text(value: Any) -> str:
    """Canonical text for equality checks, symmetric on both sides.

    Strings that look like JSON (same rule as the runner's ``maybe_json``)
    are parsed first, so ``'{"a":1}'`` and the dict ``{"a": 1}`` (or a quoted
    JSON string and its bare value) canonicalise identically.
    """
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or stripped[0] not in '{["':
            return stripped
        try:
            value = json.loads(stripped)
        except json.JSONDecodeError:
            return stripped
    return _norm(value)


def _norm(value: Any) -> str:
    """Normalise scalars / nested structures for textual comparison."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True, default=str)
    return str(value).strip()


# --------------------------------------------------------------------------- #
# exact_match
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ExactMatch(Evaluator):
    name: str = "exact_match"
    version: str = "v1"

    def __call__(self, ctx: EvalContext) -> Score:
        # Canonicalise both sides the same way: the runner JSON-parses
        # ``expected_output`` (maybe_json) but the runtime's output arrives
        # raw, so '{"a":1}' must compare equal to the parsed {"a": 1}.
        out = canonical_text(ctx.output)
        exp = canonical_text(ctx.expected_output)
        ok = bool(exp) and out == exp
        return Score(
            project_id="",
            trace_id="",
            observation_id=None,
            name=self.name,
            value=1.0 if ok else 0.0,
            source="HEURISTIC",
            comment="exact match" if ok else f"mismatch: {out[:60]!r} != {exp[:60]!r}",
            timestamp=_now(),
        )


# --------------------------------------------------------------------------- #
# regex_match
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class RegexMatch(Evaluator):
    pattern: str = ""
    name: str = "regex_match"
    version: str = "v1"

    def __call__(self, ctx: EvalContext) -> Score:
        pattern: str = self.pattern or str(ctx.metadata.get("pattern") or "")
        if not pattern:
            return _empty_score(self.name, "no pattern configured")
        out = _norm(ctx.output)
        try:
            ok = re.search(pattern, out) is not None
        except re.error as exc:
            return _empty_score(self.name, f"invalid regex: {exc}")
        return Score(
            project_id="",
            trace_id="",
            observation_id=None,
            name=self.name,
            value=1.0 if ok else 0.0,
            source="HEURISTIC",
            comment=f"regex={pattern!r} {'matched' if ok else 'did not match'}",
            timestamp=_now(),
        )


# --------------------------------------------------------------------------- #
# json_schema_match
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class JSONSchemaMatch(Evaluator):
    schema: dict[str, Any] | None = None
    name: str = "json_schema_match"
    version: str = "v1"

    def __call__(self, ctx: EvalContext) -> Score:
        schema_raw = self.schema or ctx.metadata.get("schema") or ctx.expected_output
        if not isinstance(schema_raw, dict):
            return _empty_score(self.name, "no schema configured")
        schema = cast("dict[str, Any]", schema_raw)
        raw = ctx.output
        if isinstance(raw, str):
            try:
                data = json.loads(raw)
            except json.JSONDecodeError as exc:
                return Score(
                    project_id="",
                    trace_id="",
                    observation_id=None,
                    name=self.name,
                    value=0.0,
                    source="HEURISTIC",
                    comment=f"output is not valid JSON: {exc.msg}",
                    timestamp=_now(),
                )
        else:
            data = raw
        ok, why = _validate_schema(data, schema)
        return Score(
            project_id="",
            trace_id="",
            observation_id=None,
            name=self.name,
            value=1.0 if ok else 0.0,
            source="HEURISTIC",
            comment="schema match" if ok else f"schema mismatch: {why}",
            timestamp=_now(),
        )


def _validate_schema(data: Any, schema: dict[str, Any]) -> tuple[bool, str]:
    """Validate ``data`` against ``schema``.

    Uses the ``jsonschema`` package if available; otherwise falls back to a
    minimal validator that covers ``type`` and ``required`` for ``object``
    schemas (good enough for the AC tests and the cockpit's prompts/datasets
    surface).
    """
    try:
        import jsonschema  # type: ignore[import-untyped]
    except ImportError:
        return _fallback_validate(data, schema)
    try:
        jsonschema.validate(data, schema)  # type: ignore[no-untyped-call]
    except Exception as exc:  # noqa: BLE001 - ValidationError + SchemaError
        return False, str(exc).split("\n", 1)[0]
    return True, ""


def _fallback_validate(data: Any, schema: dict[str, Any]) -> tuple[bool, str]:
    expected = schema.get("type")
    if expected == "object":
        if not isinstance(data, dict):
            return False, f"expected object, got {type(data).__name__}"
        required_list = cast("list[str]", schema.get("required") or [])
        for required in required_list:
            if required not in data:
                return False, f"missing required key {required!r}"
    elif expected == "array":
        if not isinstance(data, list):
            return False, f"expected array, got {type(data).__name__}"
    elif expected == "string":
        if not isinstance(data, str):
            return False, f"expected string, got {type(data).__name__}"
    elif expected == "number":
        if not isinstance(data, (int, float)):
            return False, f"expected number, got {type(data).__name__}"
    elif expected == "boolean":
        if not isinstance(data, bool):
            return False, f"expected boolean, got {type(data).__name__}"
    return True, ""


# --------------------------------------------------------------------------- #
# levenshtein_ratio
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class LevenshteinRatio(Evaluator):
    name: str = "levenshtein_ratio"
    version: str = "v1"

    def __call__(self, ctx: EvalContext) -> Score:
        out = _norm(ctx.output)
        exp = _norm(ctx.expected_output)
        if not exp and not out:
            ratio = 1.0
        elif not exp or not out:
            ratio = 0.0
        else:
            distance = _levenshtein(out, exp)
            longest = max(len(out), len(exp))
            ratio = 1.0 - (distance / longest)
        return Score(
            project_id="",
            trace_id="",
            observation_id=None,
            name=self.name,
            value=max(0.0, min(1.0, ratio)),
            source="HEURISTIC",
            comment=f"levenshtein ratio = {ratio:.3f}",
            timestamp=_now(),
        )


def _levenshtein(a: str, b: str) -> int:
    """Iterative two-row Levenshtein. O(len(a)*len(b)) time, O(len(b)) space."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    cur = [0] * (len(b) + 1)
    for i, ca in enumerate(a, start=1):
        cur[0] = i
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            cur[j] = min(
                cur[j - 1] + 1,         # insert
                prev[j] + 1,            # delete
                prev[j - 1] + cost,     # substitute
            )
        prev, cur = cur, prev
    return prev[-1]


# --------------------------------------------------------------------------- #
# llm_judge
# --------------------------------------------------------------------------- #


_JUDGE_SYSTEM_PROMPT = (
    "You are an HFAO eval judge. You receive: a task input, a model output, "
    "an optional expected output, and a rubric. Respond ONLY with a JSON "
    'object: {"value": 0.0..1.0, "reason": "..."} where value reflects how '
    "well the output meets the rubric on a continuous scale."
)


@runtime_checkable
class RubricJudge(Protocol):
    """Judge backend for rubric scoring (the ``llm_judge`` evaluator).

    Distinct from the causal :class:`~hfao.compute.causal.judge.Judge`
    protocol, whose ``attribute`` call carries the causal-attribution system
    prompt and a trace payload. ``score`` sends the caller's system + user
    prompts verbatim and returns the model's raw reply text.
    """

    model: str

    def score(self, system_prompt: str, user_prompt: str) -> str: ...


@dataclass
class DeterministicRubricJudge:
    """Network-free rubric judge for tests / CI and the no-provider fallback.

    It cannot read a rubric, so it grades the only thing it can check
    deterministically: canonicalised equality of ``output`` against
    ``expected_output`` (1.0 / 0.0). Without an ``expected_output`` it
    returns ``value: null`` rather than inventing a grade.
    """

    model: str = "deterministic-judge"

    def score(self, system_prompt: str, user_prompt: str) -> str:
        del system_prompt
        try:
            payload = json.loads(user_prompt)
        except json.JSONDecodeError:
            return json.dumps({"value": None, "reason": "unparsable judge prompt"})
        if not isinstance(payload, dict):
            return json.dumps({"value": None, "reason": "unparsable judge prompt"})
        fields = cast("dict[str, Any]", payload)
        expected = fields.get("expected_output")
        if expected is None:
            return json.dumps(
                {
                    "value": None,
                    "reason": (
                        "deterministic judge cannot grade a rubric without "
                        "expected_output"
                    ),
                }
            )
        ok = canonical_text(fields.get("output")) == canonical_text(expected)
        return json.dumps(
            {
                "value": 1.0 if ok else 0.0,
                "reason": (
                    "deterministic judge: output equals expected_output"
                    if ok
                    else "deterministic judge: output differs from expected_output"
                ),
            }
        )


@dataclass
class AnthropicRubricJudge:
    model: str

    _client: Any = field(default=None, init=False, repr=False)

    def _ensure_client(self) -> Any:
        if self._client is None:
            import anthropic  # type: ignore[import-not-found]  # optional dep

            self._client = anthropic.Anthropic()  # pyright: ignore[reportUnknownMemberType]
        return self._client  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]

    def score(self, system_prompt: str, user_prompt: str) -> str:
        resp = self._ensure_client().messages.create(
            model=self.model,
            max_tokens=1024,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        pieces: list[str] = []
        for block in getattr(resp, "content", []) or []:
            text = getattr(block, "text", None)
            if text:
                pieces.append(str(text))
        return "".join(pieces)


@dataclass
class OpenAIRubricJudge:
    model: str

    _client: Any = field(default=None, init=False, repr=False)

    def _ensure_client(self) -> Any:
        if self._client is None:
            import openai  # type: ignore[import-not-found]  # optional dep

            self._client = openai.OpenAI()  # pyright: ignore[reportUnknownMemberType]
        return self._client  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]

    def score(self, system_prompt: str, user_prompt: str) -> str:
        resp = self._ensure_client().chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
        )
        return str(resp.choices[0].message.content or "")


@dataclass
class HFRubricJudge:
    """HF Inference Provider chat completion."""

    model: str

    _client: Any = field(default=None, init=False, repr=False)

    def _ensure_client(self) -> Any:
        if self._client is None:
            from huggingface_hub import InferenceClient

            self._client = InferenceClient()
        return self._client

    def score(self, system_prompt: str, user_prompt: str) -> str:
        resp = self._ensure_client().chat_completion(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=1024,
        )
        return str(resp.choices[0].message.content or "")


def as_rubric_judge(judge: object) -> RubricJudge | None:
    """Adapt ``judge`` to the :class:`RubricJudge` protocol.

    Objects that already implement ``score`` are returned unchanged. The
    causal-attribution judges from :mod:`hfao.compute.causal.judge` (what
    :func:`~hfao.compute.causal.judge.select_judge` returns) are mapped to
    the rubric judge for the same provider + model. Anything else → ``None``.
    """
    if isinstance(judge, RubricJudge):
        return judge
    from hfao.compute.causal.judge import (
        AnthropicJudge,
        DeterministicJudge,
        HFJudge,
        OpenAIJudge,
    )

    if isinstance(judge, AnthropicJudge):
        return AnthropicRubricJudge(model=judge.model)
    if isinstance(judge, OpenAIJudge):
        return OpenAIRubricJudge(model=judge.model)
    if isinstance(judge, HFJudge):
        return HFRubricJudge(model=judge.model)
    if isinstance(judge, DeterministicJudge):
        return DeterministicRubricJudge(model=judge.model)
    return None


@dataclass
class LLMJudgeEvaluator(Evaluator):
    """LLM-judge eval. ``rubric`` is either passed in or read from
    ``ctx.metadata['rubric']``.

    ``judge`` may be a :class:`RubricJudge` or one of the causal judges (it
    is adapted via :func:`as_rubric_judge`). When omitted, the provider chain
    of :func:`~hfao.compute.causal.judge.select_judge` picks the backend.
    """

    rubric: str = ""
    judge: RubricJudge | Judge | None = None
    name: str = "llm_judge"
    version: str = "v1"
    _resolved_judge: RubricJudge | None = field(default=None, init=False, repr=False)

    def _ensure_judge(self) -> RubricJudge | None:
        if self._resolved_judge is not None:
            return self._resolved_judge
        if self.judge is not None:
            self._resolved_judge = as_rubric_judge(self.judge)
            return self._resolved_judge
        from hfao.compute.causal.judge import select_judge
        from hfao.config import HFAOConfig

        self._resolved_judge = as_rubric_judge(select_judge(HFAOConfig.from_env()))
        return self._resolved_judge

    def __call__(self, ctx: EvalContext) -> Score:
        rubric = self.rubric or str(ctx.metadata.get("rubric") or "")
        if not rubric:
            return _empty_score(self.name, "no rubric provided")
        prompt = _render_judge_prompt(ctx, rubric)
        judge = self._ensure_judge()
        if judge is None:
            model = getattr(self.judge, "model", None)
            return Score(
                project_id="",
                trace_id="",
                observation_id=None,
                name=self.name,
                value=None,
                source="LLM_JUDGE",
                comment=(
                    f"judge {type(self.judge).__name__} does not support "
                    "rubric scoring"
                ),
                judge_model=str(model) if model is not None else None,
                timestamp=_now(),
            )
        value, reason = _ask_judge(judge, prompt)
        return Score(
            project_id="",
            trace_id="",
            observation_id=None,
            name=self.name,
            value=max(0.0, min(1.0, value)) if value is not None else None,
            source="LLM_JUDGE",
            comment=reason,
            judge_model=judge.model,
            timestamp=_now(),
        )


def _render_judge_prompt(ctx: EvalContext, rubric: str) -> str:
    return json.dumps(
        {
            "rubric": rubric,
            "input": ctx.input,
            "output": ctx.output,
            "expected_output": ctx.expected_output,
        },
        default=str,
    )


def _ask_judge(judge: RubricJudge, prompt: str) -> tuple[float | None, str]:
    """Send the rubric prompt to ``judge`` and parse its ``{value, reason}`` reply.

    A judge exception, an unparsable reply, or a missing / non-numeric
    ``value`` yields ``value=None`` with the reason in the comment — never a
    fabricated grade.
    """
    try:
        raw = judge.score(_JUDGE_SYSTEM_PROMPT, prompt)
    except Exception as exc:  # noqa: BLE001 — judge failure → None with reason
        return None, f"judge error: {exc!s}"
    text = str(raw).strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[len("json") :]
        text = text.strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None, f"unparsable judge reply: {text[:80]!r}"
    if not isinstance(payload, dict):
        return None, f"unparsable judge reply: {text[:80]!r}"
    fields = cast("dict[str, Any]", payload)
    reason = str(fields.get("reason") or "")
    raw_value = fields.get("value")
    if raw_value is None or isinstance(raw_value, bool):
        return None, reason or "judge returned no value"
    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        return None, f"judge value not numeric: {raw_value!r}"
    if not math.isfinite(value):
        return None, f"judge value not finite: {raw_value!r}"
    return value, reason


# --------------------------------------------------------------------------- #
# latency_p95
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class LatencyP95(Evaluator):
    """Score is 1 - normalised p95, lower latency = higher score.

    Reads ``ctx.metadata['latencies_ms']`` (list[float]) or
    ``ctx.metadata['duration_ms']`` (single value; the runners fill it with
    the measured runtime latency when the item carries none). ``target_ms``
    is the "p95 budget"; latencies at or below it score 1.0, latencies double
    the budget score 0.0, linear in between. Unparseable / non-finite samples
    are skipped; with no usable sample the score value is ``None``.
    """

    target_ms: float = 1000.0
    name: str = "latency_p95"
    version: str = "v1"

    def __call__(self, ctx: EvalContext) -> Score:
        raw_samples: list[Any] = []
        raw = ctx.metadata.get("latencies_ms")
        if isinstance(raw, list) and raw:
            raw_samples = cast("list[Any]", raw)
        elif ctx.metadata.get("duration_ms") is not None:
            raw_samples = [ctx.metadata["duration_ms"]]
        samples: list[float] = [
            v for v in (_finite_float(x) for x in raw_samples) if v is not None
        ]
        skipped = len(raw_samples) - len(samples)
        if not samples:
            comment = "no latency samples in metadata"
            if skipped:
                comment += f" ({skipped} unusable)"
            return _no_data_score(self.name, comment)
        p95 = _percentile(samples, 0.95)
        if p95 <= self.target_ms:
            value = 1.0
        elif p95 >= 2 * self.target_ms:
            value = 0.0
        else:
            value = 1.0 - (p95 - self.target_ms) / self.target_ms
        return Score(
            project_id="",
            trace_id="",
            observation_id=None,
            name=self.name,
            value=value,
            source="HEURISTIC",
            comment=(
                f"p95={p95:.0f}ms target={self.target_ms:.0f}ms"
                + (f" ({skipped} unusable samples skipped)" if skipped else "")
            ),
            timestamp=_now(),
        )


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    try:
        # "inclusive" interpolates within the observed range (min <= p <= max);
        # the default "exclusive" method extrapolates past the max for small n.
        return float(
            statistics.quantiles(values, n=100, method="inclusive")[int(q * 100) - 1]
        )
    except statistics.StatisticsError:
        return max(values)


# --------------------------------------------------------------------------- #
# cost_per_call
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class CostPerCall(Evaluator):
    """Score reflects how *under* budget the call was (lower cost → higher score).

    Reads ``ctx.metadata['cost_usd']``. ``budget_usd`` is the per-call ceiling
    above which the score is 0.0. Missing or non-numeric cost → ``value=None``
    (no data), not 0.0.
    """

    budget_usd: float = 0.05
    name: str = "cost_per_call"
    version: str = "v1"

    def __call__(self, ctx: EvalContext) -> Score:
        raw = ctx.metadata.get("cost_usd")
        if raw is None:
            return _no_data_score(self.name, "no cost_usd in metadata")
        cost = _finite_float(raw)
        if cost is None:
            return _no_data_score(self.name, f"cost_usd not numeric: {raw!r}")
        if cost <= 0:
            value = 1.0
        elif cost >= self.budget_usd:
            value = 0.0
        else:
            value = 1.0 - (cost / self.budget_usd)
        return Score(
            project_id="",
            trace_id="",
            observation_id=None,
            name=self.name,
            value=value,
            source="HEURISTIC",
            comment=f"cost=${cost:.4f} budget=${self.budget_usd:.4f}",
            timestamp=_now(),
        )


# --------------------------------------------------------------------------- #
# tool_use_correct
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ToolUseCorrect(Evaluator):
    """Compares actual tool-call name sequence to expected.

    Reads actual tool names from ``ctx.metadata['actual_tool_calls']`` (or the
    output's ``tool_calls`` field if dict-shaped). Expected sequence comes
    from ``ctx.expected_output['tool_calls']`` or ``ctx.metadata['expected_tool_calls']``.
    Score is the Jaccard overlap on the *ordered* sequence (longest common
    subsequence / longest sequence).
    """

    name: str = "tool_use_correct"
    version: str = "v1"

    def __call__(self, ctx: EvalContext) -> Score:
        expected = _expected_tools(ctx)
        actual = _actual_tools(ctx)
        if not expected and not actual:
            value, reason = 1.0, "both empty"
        elif not expected:
            value, reason = 0.0, f"expected empty, actual: {actual}"
        elif not actual:
            value, reason = 0.0, f"actual empty, expected: {expected}"
        else:
            lcs = _lcs_length(actual, expected)
            value = lcs / max(len(actual), len(expected))
            reason = (
                f"lcs={lcs} actual={actual} expected={expected}"
                if value < 1
                else "tool-call sequence match"
            )
        return Score(
            project_id="",
            trace_id="",
            observation_id=None,
            name=self.name,
            value=value,
            source="HEURISTIC",
            comment=reason,
            timestamp=_now(),
        )


def _expected_tools(ctx: EvalContext) -> list[str]:
    out = ctx.expected_output
    if isinstance(out, dict):
        candidate = cast("dict[str, Any]", out).get("tool_calls")
        if isinstance(candidate, list):
            return [str(c) for c in cast("list[Any]", candidate)]
    md_value = ctx.metadata.get("expected_tool_calls")
    if isinstance(md_value, list):
        return [str(c) for c in cast("list[Any]", md_value)]
    return []


def _actual_tools(ctx: EvalContext) -> list[str]:
    md_value = ctx.metadata.get("actual_tool_calls")
    if isinstance(md_value, list):
        return [str(c) for c in cast("list[Any]", md_value)]
    out = ctx.output
    if isinstance(out, dict):
        candidate = cast("dict[str, Any]", out).get("tool_calls")
        if isinstance(candidate, list):
            return [str(c) for c in cast("list[Any]", candidate)]
    return []


def _lcs_length(a: list[str], b: list[str]) -> int:
    """Length of the longest common (not necessarily contiguous) subsequence."""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    cur = [0] * (len(b) + 1)
    for ai in a:
        for j, bj in enumerate(b, start=1):
            if ai == bj:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = max(prev[j], cur[j - 1])
        prev, cur = cur, prev
    return prev[-1]


# --------------------------------------------------------------------------- #
# Registry population (import-time side-effect)
# --------------------------------------------------------------------------- #


register("exact_match", lambda: ExactMatch())
register("regex_match", lambda: RegexMatch())
register("json_schema_match", lambda: JSONSchemaMatch())
register("levenshtein_ratio", lambda: LevenshteinRatio())
register("llm_judge", lambda: LLMJudgeEvaluator())
register("latency_p95", lambda: LatencyP95())
register("cost_per_call", lambda: CostPerCall())
register("tool_use_correct", lambda: ToolUseCorrect())


__all__ = [
    "AnthropicRubricJudge",
    "CostPerCall",
    "DeterministicRubricJudge",
    "HFRubricJudge",
    "OpenAIRubricJudge",
    "RubricJudge",
    "as_rubric_judge",
    "canonical_text",
    "ExactMatch",
    "JSONSchemaMatch",
    "LLMJudgeEvaluator",
    "LatencyP95",
    "LevenshteinRatio",
    "RegexMatch",
    "ToolUseCorrect",
]
