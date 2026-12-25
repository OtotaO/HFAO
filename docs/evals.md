# Evals & CI gates

The eval engine (SPEC §8.2) runs a dataset through your agent, scores every
item with one or more evaluators, and optionally turns the mean of one metric
into a pass/fail gate for CI.

!!! note "What was run"
    Every code block and command on this page was executed offline with stub
    runtimes. The HTTP runtime (`--runtime <url>`) and `llm_judge` against a
    real model were not run.

## Pieces

| Piece | What it is |
| :-- | :-- |
| **Dataset** | Named list of items (`input`, optional `expected_output`, `metadata`) in the control plane. |
| **Runtime** | The thing under test: a callable `EvalContext -> output`, an HTTP URL, or nothing (echo). |
| **Evaluator** | A callable `EvalContext -> Score`. |
| **Gate** | `<metric><op><number>`, checked against the per-metric mean. |

## Built-in evaluators

| Name | Score | Reads |
| :-- | :-- | :-- |
| `exact_match` | 1.0 if output equals expected output after trimming (dicts and lists compared as sorted JSON), else 0.0 | `output`, `expected_output` |
| `regex_match` | 1.0 if the pattern is found in the output | `metadata["pattern"]` |
| `json_schema_match` | 1.0 if the output validates against a JSON Schema. Uses `jsonschema` when installed, otherwise a minimal `type` / `required` check | `metadata["schema"]`, else `expected_output` |
| `levenshtein_ratio` | similarity between output and expected output, 0–1 | `output`, `expected_output` |
| `llm_judge` | 0–1 from a model graded on a rubric ([details](#llm_judge)) | `metadata["rubric"]` |
| `latency_p95` | 1.0 at or under 1000 ms, falling linearly to 0.0 at twice that | `metadata["latencies_ms"]` or `metadata["duration_ms"]` |
| `cost_per_call` | higher when further under a 0.05 USD budget; 0.0 above it | `metadata["cost_usd"]` |
| `tool_use_correct` | longest common subsequence of tool names ÷ longest sequence | `metadata["actual_tool_calls"]`, `expected_output["tool_calls"]` or `metadata["expected_tool_calls"]` |

When an evaluator is resolved by name (CLI, MCP, `run_offline`), it is built
with its defaults; per-run parameters come from each dataset item's metadata.

- `run_offline` and experiment runs time each runtime call and put the result
  in `metadata["duration_ms"]`, unless the item already has `duration_ms` or
  `latencies_ms`. So `latency_p95` works with no setup.
- Cost is not measured. `cost_per_call` reads only `metadata["cost_usd"]`.
- When there is no usable sample (no latency, or no numeric `cost_usd`),
  `latency_p95` and `cost_per_call` record a score whose value is `None`
  ("no data"), not 0.0.

## From Python

```python
from datetime import datetime, timezone

from hfao.compute.eval import (
    EvalContext,
    apply_bias,
    compute_bias,
    evaluate_gate,
    parse_gate,
    register,
    resolve,
    run_offline,
    should_sample_online,
)
from hfao.schema.scores import Score
from hfao.storage.control_plane import ControlPlane
from hfao.storage.duckdb_backend import DuckDBBackend

# --- 1. evaluators are callables on an EvalContext --------------------------------
ctx = EvalContext(input="2+2", output="4 ", expected_output="4")
for name in ("exact_match", "levenshtein_ratio"):
    score = resolve(name)(ctx)
    print(name, score.value, score.source)


# --- 2. register your own ---------------------------------------------------------
class MaxLength:
    name = "max_length"
    version = "v1"

    def __call__(self, ctx: EvalContext) -> Score:
        ok = len(str(ctx.output)) <= 10
        return Score(project_id="", trace_id="", observation_id=None, name=self.name,
                     value=1.0 if ok else 0.0, source="HEURISTIC",
                     timestamp=datetime.now(timezone.utc))


register("max_length", MaxLength)

# --- 3. run a dataset through a runtime, with a gate ------------------------------
backend = DuckDBBackend(":memory:")
backend.init_schema()
control = ControlPlane("sqlite:///:memory:")
control.init_schema()
ws = control.create_workspace(slug="default", name="Default")
control.create_project_with_id(project_id="demo", workspace_id=ws["id"], slug="demo", name="demo")
dataset = control.create_dataset(project_id="demo", name="sums")
for question, answer in [("1+1", "2"), ("2+2", "4"), ("3+3", "6"), ("10+10", "20")]:
    control.add_dataset_item(
        project_id="demo", dataset_id=dataset["id"], input=question, expected_output=answer
    )


def runtime(ctx: EvalContext) -> str:
    """Stand-in for your agent: gets the last item wrong."""
    a, b = str(ctx.input).split("+")
    total = int(a) + int(b)
    return str(total if total < 20 else 21)


result = run_offline(
    backend=backend,
    control=control,
    project_id="demo",
    dataset_id=dataset["id"],
    evaluators=["exact_match", "max_length"],
    runtime=runtime,
    gate=parse_gate("exact_match>=0.9"),
)
run = result.eval_run
print(run.status, run.summary, run.gate_expression, run.gate_passed, run.sample_count)
print(evaluate_gate(parse_gate("max_length==1"), run.summary))
print(len(result.scores), "scores written;", result.scores[0].eval_run_id == run.id)
```

```text
exact_match 1.0 HEURISTIC
levenshtein_ratio 1.0 HEURISTIC
failed {'exact_match': 0.75, 'max_length': 1.0} exact_match>=0.9 False 4
(True, 'max_length: 1.0000 == 1.0000 → pass')
8 scores written; True
```

What `run_offline` does and does not do:

- A runtime that raises is recorded as `output=None` for that item and the run
  continues.
- One `Score` per item per evaluator is written to the hot tier, tagged with
  `eval_run_id`. Its `trace_id` is a synthetic id derived from the run and the
  item, so neither a rerun nor the item's source trace is overwritten.
- The `EvalRun` summary object is **returned, not stored**. There is no
  `eval_runs` table; to look at a past run, aggregate its scores by
  `eval_run_id` (the cockpit's Evals tab does this).
- A run with a failing gate has `status="failed"`.

## Runtimes

| `runtime=` | Behaviour |
| :-- | :-- |
| a callable | called with the `EvalContext`; its return value is the output |
| a URL string | `POST {"input": …, "metadata": …}` as JSON; expects HTTP 200 with `{"output": …}`. Any other status, or a transport error, yields `None`. 30-second timeout. |
| `None` | echo: output = input |

## CI gates

```console
$ uv run hfao eval run goldens --evaluators exact_match,levenshtein_ratio --gate "exact_match>=0.9"
```

- Grammar: `<evaluator name><op><number>` with `op` one of `>=`, `<=`, `==`,
  `!=`, `>`, `<`. One gate per run.
- The gate compares against the **mean** score of that evaluator over the
  dataset.
- Exit status is `0` when the gate passes (or no gate is given) and `1` when
  it fails. Both were checked: the command above printed `passed=True` and
  exited 0 on the [Getting started](getting-started.md#run-a-gated-eval)
  dataset; with `--gate "exact_match>1.0"` it printed `status=failed` and
  exited 1.

In a CI job, run the command after your agent's runtime is reachable and let
the exit status fail the job. Options are listed in the
[CLI reference](reference/cli.md#hfao-eval-run). The same run is available to
agents as the MCP tool [`run_eval`](reference/mcp-tools.md).

## `llm_judge`

`llm_judge` requires a rubric (`metadata["rubric"]`, or `rubric=` on
`LLMJudgeEvaluator`). It renders the rubric, input, output and expected output
into a prompt and sends it, with a fixed system prompt, to a rubric judge
(`score(system_prompt, user_prompt) -> str`). The reply is parsed as
`{"value": ..., "reason": ...}`. A judge error, an unparsable reply or a
missing value gives `Score.value = None` with the reason in `comment`.
*(read)*

The judge follows the configured provider (`HFAO_JUDGE_PROVIDER` /
`HFAO_JUDGE_MODEL`); a causal judge passed in is adapted to the rubric judge
for the same provider and model. `DeterministicRubricJudge` is the
network-free judge for tests: it cannot read a rubric, so it grades
canonicalised equality with the expected output and returns `None` when
there is none.

## Online sampling

`should_sample_online(trace_id=…, sample_pct=…)` is a deterministic sampler:
the same trace id gives the same answer in every process. Continuing the
script above:

```python
# --- 4. online sampling is deterministic per trace --------------------------------
print([should_sample_online(trace_id=t, sample_pct=10.0) for t in ("00000100", "ffffff00")])
```

```text
[True, False]
```

It is a building block only. Nothing in the tree evaluates incoming production
traces automatically; SPEC §8.2's online mode has no worker.

## Judge calibration

If humans annotate some of the traces a judge scored, `compute_bias` measures
how far the judge sits from the humans, per `(score name, judge model)`.
Scores are paired on `(trace_id, observation_id, name)`, taking
`source="LLM_JUDGE"` from one side and `source="ANNOTATION"` from the other.

```python
# --- 5. calibrate a judge against human annotations -------------------------------
now = datetime.now(timezone.utc)


def s(trace: str, value: float, source: str, model: str | None = None) -> Score:
    return Score(project_id="demo", trace_id=trace, observation_id=None, name="helpfulness",
                 value=value, source=source, judge_model=model, timestamp=now)


judge_scores = [s("t1", 0.9, "LLM_JUDGE", "judge-x"), s("t2", 0.8, "LLM_JUDGE", "judge-x"),
                s("t3", 0.7, "LLM_JUDGE", "judge-x")]
human_scores = [s("t1", 0.7, "ANNOTATION"), s("t2", 0.6, "ANNOTATION"),
                s("t3", 0.6, "ANNOTATION")]
report = compute_bias(judge_scores, human_scores)[("helpfulness", "judge-x")]
print(report.samples, round(report.bias, 4), round(report.rmse, 4))
corrected = apply_bias(judge_scores[0], report.bias)
print(round(corrected.value, 4), round(corrected.calibration_bias, 4))
```

```text
3 0.1667 0.1732
0.7333 0.1667
```

- `bias` is the mean of (judge − human).
- `rmse` is the root mean square of the (judge − human) differences,
  sqrt(mean(d²)).
- `apply_bias` returns a copy with `value` shifted by the bias, clamped to
  `[0, 1]`, and `calibration_bias` recorded so the raw value can be recovered.

Calibration is something you call; no worker computes or applies it on its
own. Three paired samples, as above, illustrate the arithmetic and are far too
few to calibrate anything.
