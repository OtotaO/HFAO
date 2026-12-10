# Experiments

An experiment compares two or more **variants** of an agent on the same
dataset items with the same seeds, and reports per-evaluator statistics
(SPEC §16 Q-10 / Q-10a). It is a library API built on the
[eval engine](evals.md): there is no CLI command, MCP tool or cockpit tab for
launching one.

!!! note "What was run"
    The example on this page was executed offline with a stub runtime. The
    repository also contains `examples/experiment-prompt-bake-off/app.py`,
    which ran to completion offline (`uv run python
    examples/experiment-prompt-bake-off/app.py`, exit status 0).

## Objects

| Object | Role |
| :-- | :-- |
| `ExperimentDefinition` | Immutable intent: dataset, evaluators, variants, `held_constant`, `planned_runs_per_variant`. |
| `Variant` | One arm: `id`, `name`, `axis`, `config` (string map) and `config_hash`. |
| `Experiment` | A launch of a definition, with a status (`pending`, `running`, `complete`, `aborted`). |
| `ExperimentRun` | One variant × item × seed execution. |
| `Pairing` | The runs of every variant for the same item and seed. |
| `Verdict` | Per-evaluator result: ranking, means, confidence intervals, paired test. Append-only. |

`axis` names what differs between variants: `prompt`, `model`, `tools`,
`topology`, `agent_config`, `system_prompt` or `other`. It is a label; the
runner does not act on it. `canonical_config_hash(config)` returns
`sha256:<digest>` of the config's canonical JSON, so two variants with the same
config have the same hash.

## Example

```python
from hfao.compute.eval import run_experiment, verdict_matrix
from hfao.compute.eval.engine import EvalContext
from hfao.schema.experiments import Variant, canonical_config_hash
from hfao.storage.control_plane import ControlPlane
from hfao.storage.duckdb_backend import DuckDBBackend

backend = DuckDBBackend(":memory:")
backend.init_schema()
control = ControlPlane("sqlite:///:memory:")
control.init_schema()
ws = control.create_workspace(slug="default", name="Default")
control.create_project_with_id(project_id="demo", workspace_id=ws["id"], slug="demo", name="demo")

dataset = control.create_dataset(project_id="demo", name="capitals")
for country, capital in [("France", "Paris"), ("Japan", "Tokyo"), ("Peru", "Lima"),
                         ("Kenya", "Nairobi"), ("Norway", "Oslo"), ("Chile", "Santiago")]:
    control.add_dataset_item(
        project_id="demo", dataset_id=dataset["id"], input=country, expected_output=capital
    )

configs = {"terse": {"style": "terse"}, "chatty": {"style": "chatty"}}
variants = [
    {"id": name, "name": name, "axis": "prompt",
     "config_hash": canonical_config_hash(cfg), "config": cfg}
    for name, cfg in configs.items()
]
definition = control.create_experiment_definition(
    project_id="demo",
    name="capital-prompt-ab",
    dataset_id=dataset["id"],
    evaluator_ids=["exact_match"],
    variants=variants,
    held_constant={"model": "stub"},
    planned_runs_per_variant=1,
    created_by="docs",
)
experiment = control.create_experiment(project_id="demo", definition_id=definition["id"])

ANSWERS = {"France": "Paris", "Japan": "Tokyo", "Peru": "Lima",
           "Kenya": "Nairobi", "Norway": "Oslo", "Chile": "Santiago"}


def runtime(variant: Variant, ctx: EvalContext) -> str:
    """Stand-in for a model call: the chatty prompt wraps the answer in prose."""
    answer = ANSWERS[ctx.input]
    if variant.config["style"] == "chatty" and ctx.input != "Peru":
        return f"The capital of {ctx.input} is {answer}."
    return answer


result = run_experiment(
    backend=backend,
    control=control,
    project_id="demo",
    experiment_id=experiment["id"],
    runtime=runtime,
)
print(result.run_count, "runs,", result.pairing_count, "pairings")
verdict = result.verdicts[0]
print(verdict.evaluator, verdict.ranking, verdict.mean_by_variant)
print("CI low:", verdict.ci_low_by_variant, "CI high:", verdict.ci_high_by_variant)
print(verdict.paired_test, "p =", round(verdict.p_value, 4), "n =", verdict.n_pairings)
print(verdict_matrix(result.verdicts))
```

```text
12 runs, 6 pairings
exact_match ['terse', 'chatty'] {'terse': 1.0, 'chatty': 0.16666666666666666}
CI low: {'terse': 1.0, 'chatty': 0.0} CI high: {'terse': 1.0, 'chatty': 0.5}
wilcoxon_signed_rank p = 0.0625 n = 6
{'exact_match': {'terse': 1.0, 'chatty': 0.16666666666666666}}
```

The runtime here is a hard-coded function, so the numbers illustrate the
mechanics and say nothing about real prompts or models.

## How runs are paired

For every dataset item (index `i`) and repetition (index `r`), each variant is
run with the same seed:

```text
seed = rng_seed + i * 1009 + r        # rng_seed defaults to 1337
```

The seed is recorded on the run and the pairing. Whether it makes the variants
comparable depends on your runtime actually using it; the runner only
guarantees that the same item and seed are presented to every variant.

Your runtime is a callable `(Variant, EvalContext) -> output`. Each run's
scores go to the hot tier; the runs, pairings and verdicts go to the control
plane.

## The statistics

`compute_verdicts` produces one `Verdict` per evaluator:

| Field | How it is computed |
| :-- | :-- |
| `mean_by_variant` | arithmetic mean of that variant's scores |
| `ranking` | variant ids sorted by mean, best first |
| `ci_low_by_variant`, `ci_high_by_variant` | 95% percentile **bootstrap** interval of the mean, 2,000 resamples by default (`bootstrap_iterations`) |
| `n_pairings` | the smallest number of paired samples any variant has |
| `paired_test`, `p_value` | see below |

A p-value is computed only when the experiment has **exactly two variants**
and at least two pairings. With three or more variants `paired_test` is
recorded as `"none"` and `p_value` is `None`; you still get means, intervals
and a ranking, but no significance test and no multiple-comparison
correction.

| `paired_test=` | Implementation |
| :-- | :-- |
| `wilcoxon_signed_rank` (default) | two-sided; zero differences dropped; average ranks for ties; **exact** null distribution (conditional on tied ranks) for 50 or fewer non-zero differences, normal approximation (no continuity or tie correction) above that |
| `paired_t` | two-sided; sample standard deviation of the differences; exact Student's t tail at n−1 degrees of freedom |
| `sign_test` | exact two-sided binomial, zero differences dropped |
| `none` | no test |

These are implemented in pure Python to avoid a SciPy dependency. With the
six pairings above (five non-zero differences, all in the same direction) the
exact Wilcoxon p-value is 2/32 = 0.0625; the normal approximation is used only
above 50 non-zero differences. Six pairings is still a small sample: read the
p-value together with the bootstrap intervals.

`verdict_matrix(verdicts)` reshapes a list of verdicts into
`{evaluator: {variant_id: mean}}` for display.

## Reading results back

`ExperimentRunResult` carries `run_count`, `pairing_count` and the verdicts.
The same data is stored in the control-plane tables `experiment_runs`,
`experiment_pairings` and `experiment_verdicts`; verdicts are appended, never
updated, so re-computing with a different test leaves the earlier verdict in
place.
