# Fine-tuning a judge

SPEC §8.1 allows the Stage 3 judge to be a model you fine-tune yourself, and
names Qwen3-8B trained on the public TracerTraj-2.5K dataset as the intended
recipe. SPEC §16 Q-2 settles how that ships: **documentation only**. No
fine-tuned weights are in this repository; if and when weights are published
they are to be linked from a separate Hugging Face Hub repository
(`f8n-ai/hfao-judge-qwen3-8b`).

!!! warning "Status of this page"
    - **No model was trained for this page**, and there are no accuracy
      numbers, benchmarks or comparisons to report. Do not read any into it.
    - This page does not claim that weights exist in the Hub repository named
      above, or that the repository exists. Hugging Face was not reachable
      from the environment these docs were built in, so neither that
      repository nor the TracerTraj-2.5K dataset could be looked up.
    - What *was* run: the two code blocks below, which show the exact
      input/output contract a judge must satisfy and how a custom judge plugs
      into the pipeline. They use a stub in place of a model.
    - Training commands, hyperparameters and a mapping from the dataset's
      columns to this contract are deliberately absent. The specification does
      not give them, and nothing here has been tested that could stand in for
      them.

## What the judge has to learn

A Stage 3 judge receives two messages and returns one JSON object. Whatever
base model and training method you choose, the fine-tuned model must work with
exactly this contract, because it is what HFAO sends at inference time.

**System message** — `hfao.compute.causal.judge.JUDGE_SYSTEM_PROMPT`:

```text
You are an HFAO causal-attribution judge. You are given a structured summary of a failing multi-agent trace. Identify which agent and which step most likely caused the failure, and explain why in one sentence. If the evidence is weak, say so by lowering the confidence. Reply ONLY with a JSON object of the form: {"hypotheses": [{"observation_id": "...", "confidence": 0.0..1.0, "reason": "..."}]} ranked by confidence descending, max 5 entries. These are hypotheses, not verdicts.
```

**User message** — a JSON object with two keys:

| Key | Content |
| :-- | :-- |
| `candidates` | sorted list of the observation ids the judge is asked to choose among (at most five) |
| `trajectories` | one entry per candidate: `{candidate, elided, trajectory}`, where `trajectory` is the chain of observations from the root down to the candidate and `elided` counts the ancestors left out |

Each step carries excerpts of its status message, `input`, `output` and
tool-call arguments. When the message would grow too long, the ancestors
farthest from the candidate are left out first, then the excerpts shrink.
Bodies [offloaded](../storage.md) to files are not read back.

**Expected reply** — `{"hypotheses": [{"observation_id", "confidence",
"reason"}, …]}`. The parser tolerates a Markdown code fence around the JSON.
A reply that is not valid JSON yields no hypotheses; a hypothesis whose
`observation_id` is not in the trace is dropped; `confidence` is clamped to
`[0, 1]`.

## Building training examples in the same shape

To keep training and inference aligned, render examples with the functions the
pipeline uses. `_render_trace` and `_parse_judge_json` are module-private
helpers (leading underscore): they are not a stable API, so pin the HFAO
version you render with.

```python
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from hfao.compute.causal import attribute_failure
from hfao.compute.causal.judge import (
    JUDGE_SYSTEM_PROMPT,
    JudgeHypothesis,
    _parse_judge_json,
    _render_trace,
)
from hfao.config import HFAOConfig
from hfao.schema.events import Observation
from hfao.storage.duckdb_backend import DuckDBBackend

t0 = datetime.now(timezone.utc)
observations = [
    Observation(project_id="demo", trace_id="t1", observation_id="plan", name="plan",
                type="AGENT", agent_id="planner", start_time=t0, ingested_at=t0),
    Observation(project_id="demo", trace_id="t1", observation_id="act", name="call_api",
                type="TOOL", agent_id="worker", parent_observation_id="plan", status="error",
                status_message="HTTP 404 from /v2/orders",
                start_time=t0 + timedelta(seconds=1), ingested_at=t0),
]

# 1. One chat-format training example in exactly the shape the judge sees at inference.
example = {
    "messages": [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": _render_trace(observations, observations)},
        {"role": "assistant", "content": json.dumps({"hypotheses": [
            {"observation_id": "act", "confidence": 0.9, "reason": "tool called a missing route"},
        ]})},
    ]
}
print(sorted(json.loads(example["messages"][1]["content"])))
print(_parse_judge_json(example["messages"][2]["content"]))
```

```text
['candidates', 'trajectories']
[JudgeHypothesis(observation_id='act', confidence=0.9, reason='tool called a missing route')]
```

The label in the assistant turn (which observation is to blame, and why) has
to come from your dataset. How TracerTraj-2.5K's annotations map onto
`observation_id` / `reason` was not verified here.

## Plugging the model in

There are two ways to make HFAO use your model.

**A custom judge object.** Anything with a `model` attribute and an
`attribute(observations, candidates)` method is a judge. Continuing the script
above:

```python
# 2. Any object with `model` and `attribute()` is a judge; this is where your model goes.
@dataclass
class MyFineTunedJudge:
    model: str = "my-org/my-judge"

    def attribute(
        self, observations: Sequence[Observation], candidates: Sequence[Observation]
    ) -> list[JudgeHypothesis]:
        prompt = _render_trace(observations, candidates)  # send this to your model
        del prompt
        reply = '{"hypotheses": [{"observation_id": "act", "confidence": 0.9, "reason": "stub"}]}'
        return _parse_judge_json(reply)


backend = DuckDBBackend(":memory:")
backend.init_schema()
backend.write_events(observations)
result = attribute_failure(backend, project_id="demo", trace_id="t1",
                           config=HFAOConfig(), judge=MyFineTunedJudge())
edge = next(e for e in result.edges if e.method == "LLM_JUDGE")
print(edge.method, edge.judge_model, edge.confidence, edge.evidence)
```

```text
LLM_JUDGE my-org/my-judge 0.9 stub
```

The `reply` line is a hard-coded stand-in. Replace it with a call to wherever
your model is served.

**The built-in Hugging Face judge.** Setting `HFAO_JUDGE_PROVIDER=hf` and
`HFAO_JUDGE_MODEL=<hub model id>` makes `select_judge` return an `HFJudge`,
which calls `huggingface_hub.InferenceClient().chat_completion(model=...)`
with the two messages above and `max_tokens=1024`. This only works for a model
that an inference provider actually serves for your account. This path was not
run.

## Whatever you train, it is still a hypothesis

Edges produced by any judge — stock or fine-tuned — are stored with
`method="LLM_JUDGE"` and must be presented as hypotheses
([Causal attribution](index.md)). Fine-tuning changes how often the guess is
right; it does not turn the guess into a verified cause. Before trusting a
fine-tuned judge, measure it against human labels on your own traces; the
[calibration helpers](../evals.md#judge-calibration) compare judge scores with
human scores.
