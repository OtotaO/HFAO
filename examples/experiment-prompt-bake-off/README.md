# experiment-prompt-bake-off — A/B two prompts with paired statistics

"Can I A/B prompts?" Yes — as an HFAO experiment: two prompt variants, the
same dataset items and seeds for both, and a verdict per evaluator with
bootstrap confidence intervals and a paired significance test (SPEC §16 Q-10).
Runs offline, with no API keys.

```bash
uv run python examples/experiment-prompt-bake-off/app.py
```

Data goes to `$HFAO_DEMO_HOME` (default: a fresh temp directory).

## The experiment

- **Task**: route a support ticket to one of four labels. 28 tickets with a
  gold label, four of them deliberately hard.
- **Variant `baseline`**: a prompt that names the four labels.
- **Variant `challenger`**: the same prompt, with each label defined by cue
  words.
- **Held constant**: model, dataset. **Evaluators**: `exact_match`,
  `levenshtein_ratio`.

## What you get

From a real run (ids and the temp path vary; the numbers were the same on
two consecutive runs):

```text
persisted     : 56 experiment runs, 28 pairings, 2 verdicts

-- Verdict: exact_match --
rank variant        mean   95% bootstrap CI
1    challenger    0.821   [0.679, 0.964]
2    baseline      0.286   [0.143, 0.464]
n_pairings    : 28
paired test   : wilcoxon_signed_rank  p_value=1.49e-03
reading       : challenger leads by +0.536; the paired difference is significant at alpha=0.05.

-- Verdict: levenshtein_ratio --
rank variant        mean   95% bootstrap CI
1    challenger    0.870   [0.752, 0.968]
2    baseline      0.439   [0.300, 0.584]
n_pairings    : 28
paired test   : wilcoxon_signed_rank  p_value=4.10e-03
reading       : challenger leads by +0.431; the paired difference is significant at alpha=0.05.
```

Each pairing is one ticket run under both prompts with the same seed, so the
test compares like with like. The "reading" line is computed from the stored
p-value; if the difference is not significant it says so.

## What is real and what is a stand-in

Real — HFAO code paths, exercised on every run:

- An immutable experiment definition with two `Variant` rows (axis `prompt`,
  `config_hash` from `canonical_config_hash`).
- `hfao.compute.eval.run_experiment`: runs, pairings, built-in evaluators,
  one `Verdict` per evaluator (means, percentile-bootstrap 95% CIs, Wilcoxon
  signed-rank p-value).
- Scores in DuckDB; runs, pairings and verdicts in the SQLite control plane.
  The report is printed from what was read back out of storage.

Stand-in:

- **The model is not an LLM.** `KeywordRouterModel` is a deterministic
  function that reads the label lines out of the prompt and matches cue words
  against the ticket, breaking ties with the pairing's seed. It was written so
  that the outcome depends on the prompt text; the size of the gap between the
  two prompts says nothing about how real models respond to these prompts.
- Nothing about the statistics is a stand-in: with 50 or fewer non-zero
  differences (as here) the p-value comes from the exact Wilcoxon signed-rank
  null distribution, conditional on tied ranks. Above 50 the runner uses the
  normal approximation.

One run per item and variant is intentional: repeat runs of a deterministic
model are near-copies and would overstate the evidence. Raise
`RUNS_PER_VARIANT` when `runtime` calls a stochastic model.

## Using a real model

Replace `runtime(variant, ctx)` with a function that sends
`variant.config["prompt"]` and `ctx.input` to your model and returns its text.
Everything else stays the same. This was not run here (it needs an API key).

## Verified

- Ran `uv run python examples/experiment-prompt-bake-off/app.py`: exit 0,
  output as above.
- `tests/acceptance/test_examples.py::test_experiment_prompt_bake_off_runs_offline_end_to_end`
  runs it in a subprocess with model API keys stripped and checks the rows in
  the control-plane and DuckDB files it leaves behind.
