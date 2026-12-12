"""Prompt bake-off: A/B two prompts with paired statistics (SPEC §16 Q-10).

Runs fully offline with zero API keys:

    uv run python examples/experiment-prompt-bake-off/app.py

What is real here
-----------------
* The HFAO experiment pipeline: an immutable ``ExperimentDefinition`` with two
  ``Variant`` rows (axis ``prompt``), ``hfao.compute.eval.run_experiment``,
  the built-in ``exact_match`` / ``levenshtein_ratio`` evaluators, Score rows
  written to a DuckDB hot tier, and ExperimentRun / Pairing / Verdict rows
  written to the SQLite control plane. The printed numbers are read back from
  storage, not from in-memory state.
* The statistics: per-variant means, percentile-bootstrap 95% CIs and a
  paired Wilcoxon signed-rank p-value, all computed by the runner.

What is a stand-in
------------------
* The "model". ``KeywordRouterModel`` is a deterministic in-process function,
  not an LLM. It only knows what the prompt tells it: it reads the label lines
  out of the prompt text and routes a ticket to the label whose cue phrases
  match, breaking ties with the per-pairing seed. A prompt that defines its
  labels therefore does better than one that merely names them — for a reason
  you can read in ~30 lines of code below. Swap ``runtime`` for a function
  that calls your real model to run the same experiment for real.

Data goes under ``$HFAO_DEMO_HOME`` (default: a fresh temp dir), following
``scripts/demo.sh``.
"""

from __future__ import annotations

import json
import os
import random
import tempfile
from pathlib import Path

from hfao.compute.eval import EvalContext, run_experiment, verdict_matrix
from hfao.schema.experiments import Variant, canonical_config_hash
from hfao.storage.control_plane import ControlPlane
from hfao.storage.duckdb_backend import DuckDBBackend

PROJECT = "prompt-bake-off"
DATASET_NAME = "support-ticket-triage"
EVALUATORS = ["exact_match", "levenshtein_ratio"]
# One run per (item, variant). The stand-in model is deterministic, so repeat
# runs of the same item would be near-copies and would overstate the evidence
# (pseudo-replication). Raise this when ``runtime`` calls a stochastic model.
RUNS_PER_VARIANT = 1
ALPHA = 0.05

# --- the two prompts under test ---------------------------------------------

PROMPT_BASELINE = """\
You are a support-ticket router. Classify the ticket into one label.
Labels:
- billing
- shipping
- account
- technical
Answer with the label only.
"""

PROMPT_CHALLENGER = """\
You are a support-ticket router. Classify the ticket into one label.
Labels:
- billing: charge, charged, refund, invoice, payment, subscription, price
- shipping: delivery, package, parcel, courier, tracking, arrive, shipped
- account: password, login, log in, sign in, email address, profile, username
- technical: crash, crashes, error, bug, freezes, not loading, slow, sync
Answer with the label only.
"""

PROMPTS = {"baseline": PROMPT_BASELINE, "challenger": PROMPT_CHALLENGER}

# --- golden dataset: (ticket, expected label) --------------------------------

TICKETS: list[tuple[str, str]] = [
    ("I was charged twice for my subscription this month.", "billing"),
    ("Please send me the invoice for order 1142.", "billing"),
    ("I have a billing question about my plan.", "billing"),
    ("Can I get a refund for the annual plan?", "billing"),
    ("Why did the price go up without notice?", "billing"),
    ("My payment keeps getting declined at checkout.", "billing"),
    ("My package has not arrived after two weeks.", "shipping"),
    ("The courier left the parcel at the wrong house.", "shipping"),
    ("Where is the tracking number for my order?", "shipping"),
    ("What are the shipping options to Canada?", "shipping"),
    ("The delivery window passed and nobody came.", "shipping"),
    ("Has my order shipped yet?", "shipping"),
    ("I forgot my password and cannot get back in.", "account"),
    ("How do I change the email address on my profile?", "account"),
    ("I cannot log in from my new phone.", "account"),
    ("Please delete my account.", "account"),
    ("My username is taken, can I pick another?", "account"),
    ("Sign in with Google stopped working.", "account"),
    ("The app crashes every time I open settings.", "technical"),
    ("I get an error 500 when uploading a photo.", "technical"),
    ("The dashboard is not loading on Firefox.", "technical"),
    ("I think I found a technical bug in export.", "technical"),
    ("Sync between my laptop and phone is very slow.", "technical"),
    ("The screen freezes after the latest update.", "technical"),
    # Deliberately hard: cue words point at the wrong label, or at none.
    ("The app charged me twice after it crashed.", "billing"),
    ("I never got the confirmation for my order.", "shipping"),
    ("Something is wrong, please help.", "account"),
    ("My refund has not arrived and tracking shows nothing.", "billing"),
]


# --- deterministic stand-in model -------------------------------------------


class KeywordRouterModel:
    """Deterministic stand-in for an LLM. Knows only what the prompt says.

    Reads ``- label`` / ``- label: cue, cue, ...`` lines from the prompt. A
    label with no cues is matched by its own name. The ticket goes to the
    label with the most cue hits; ties (including "nothing matched") are
    broken by ``random.Random(seed)`` so the same seed gives the same
    tie-break for every variant — which is what makes the runs *paired*.
    """

    def complete(self, prompt: str, ticket: str, *, seed: int) -> str:
        labels = self._parse_labels(prompt)
        text = ticket.lower()
        hits = {label: sum(text.count(cue) for cue in cues) for label, cues in labels.items()}
        best = max(hits.values())
        tied = [label for label, n in hits.items() if n == best]
        return random.Random(seed).choice(tied)

    @staticmethod
    def _parse_labels(prompt: str) -> dict[str, list[str]]:
        labels: dict[str, list[str]] = {}
        for line in prompt.splitlines():
            if not line.startswith("- "):
                continue
            name, _, cues = line[2:].partition(":")
            name = name.strip().lower()
            parsed = [c.strip().lower() for c in cues.split(",") if c.strip()]
            labels[name] = parsed or [name]
        return labels


MODEL = KeywordRouterModel()


def runtime(variant: Variant, ctx: EvalContext) -> str:
    """``VariantRuntime``: render the variant's prompt, call the model."""
    prompt = variant.config["prompt"]
    return MODEL.complete(prompt, str(ctx.input), seed=int(ctx.metadata["seed"]))


# --- storage bootstrap --------------------------------------------------------


def _demo_home() -> Path:
    raw = os.environ.get("HFAO_DEMO_HOME")
    home = Path(raw) if raw else Path(tempfile.mkdtemp(prefix="hfao-bake-off."))
    home.mkdir(parents=True, exist_ok=True)
    return home


def _ensure_project(control: ControlPlane, project: str) -> None:
    try:
        control.get_project(project)
        return
    except KeyError:
        pass
    workspace = control.get_workspace_by_slug("default") or control.create_workspace(
        slug="default", name="Default"
    )
    control.create_project_with_id(
        project_id=project, workspace_id=workspace["id"], slug=project, name=project
    )


def _ensure_dataset(control: ControlPlane) -> str:
    for ds in control.list_datasets(project_id=PROJECT):
        if ds["name"] == DATASET_NAME:
            return str(ds["id"])
    ds = control.create_dataset(
        project_id=PROJECT,
        name=DATASET_NAME,
        description="Support tickets with a gold routing label.",
    )
    for ticket, label in TICKETS:
        control.add_dataset_item(
            project_id=PROJECT, dataset_id=ds["id"], input=ticket, expected_output=label
        )
    return str(ds["id"])


# --- main ---------------------------------------------------------------------


def main() -> int:
    home = _demo_home()
    backend = DuckDBBackend(str(home / "hfao.duckdb"))
    backend.init_schema()
    control = ControlPlane(f"sqlite:///{home / 'control.db'}")
    control.init_schema()
    try:
        _ensure_project(control, PROJECT)
        dataset_id = _ensure_dataset(control)

        variants = [
            {
                "id": name,
                "name": name,
                "axis": "prompt",
                "config_hash": canonical_config_hash({"prompt": prompt}),
                "config": {"prompt": prompt},
            }
            for name, prompt in PROMPTS.items()
        ]
        definition = control.create_experiment_definition(
            project_id=PROJECT,
            name="ticket-router prompt: baseline vs challenger",
            description="Does defining each label in the prompt beat naming it?",
            dataset_id=dataset_id,
            evaluator_ids=EVALUATORS,
            variants=variants,
            held_constant={"model": "keyword-router-standin", "dataset": DATASET_NAME},
            planned_runs_per_variant=RUNS_PER_VARIANT,
            created_by="examples/experiment-prompt-bake-off",
        )
        experiment = control.create_experiment(
            project_id=PROJECT, definition_id=definition["id"]
        )

        result = run_experiment(
            backend=backend,
            control=control,
            project_id=PROJECT,
            experiment_id=experiment["id"],
            runtime=runtime,
            paired_test="wilcoxon_signed_rank",
        )

        _report(home, control, backend, experiment_id=experiment["id"])
        print(
            f"\nrunner returned: {result.run_count} runs, "
            f"{result.pairing_count} pairings, {len(result.verdicts)} verdicts"
        )
        print("matrix view (verdict_matrix):")
        for evaluator, means in verdict_matrix(result.verdicts).items():
            cells = "  ".join(f"{vid}={mean:.3f}" for vid, mean in means.items())
            print(f"  {evaluator:<18} {cells}")
        print("\nNo API keys were used. The model is a deterministic stand-in;")
        print("the experiment runner, storage, and statistics are HFAO's own.")
        return 0
    finally:
        control.close()
        backend.close()


def _report(
    home: Path, control: ControlPlane, backend: DuckDBBackend, *, experiment_id: str
) -> None:
    """Print the experiment as read back from storage."""
    experiment = control.get_experiment(project_id=PROJECT, experiment_id=experiment_id)
    definition = control.get_experiment_definition(
        project_id=PROJECT, def_id=str(experiment["definition_id"])
    )
    runs = control.list_experiment_runs(project_id=PROJECT, experiment_id=experiment_id)
    pairings = control.list_pairings(experiment_id=experiment_id)
    verdicts = control.list_verdicts(experiment_id=experiment_id)
    stored_variants = json.loads(definition["variants"])

    print("== HFAO experiment: prompt bake-off ==")
    print(f"data home     : {home}")
    print(f"experiment    : {experiment['id']}  status={experiment['status']}")
    print(f"definition    : {definition['id']}  ({definition['name']})")
    items = control.list_dataset_items(
        project_id=PROJECT, dataset_id=str(definition["dataset_id"])
    )
    print(f"dataset       : {DATASET_NAME}  items={len(items)}")
    print(f"runs/variant  : {definition['planned_runs_per_variant']} per item")
    print(f"evaluators    : {', '.join(json.loads(definition['evaluator_ids']))}")
    print("variants      :")
    for v in stored_variants:
        print(f"  - {v['id']:<11} axis={v['axis']}  config_hash={v['config_hash'][:19]}…")
    print(
        f"persisted     : {len(runs)} experiment runs, {len(pairings)} pairings, "
        f"{len(verdicts)} verdicts"
    )

    sample_run = runs[0]
    sample_scores = backend.get_scores(PROJECT, str(sample_run["trace_id"]))
    print(
        f"sample run    : variant={sample_run['variant_id']} seed={sample_run['seed']} "
        f"scores=" + ", ".join(f"{s.name}={s.value:.2f}" for s in sample_scores)
    )

    for verdict in sorted(verdicts, key=lambda v: EVALUATORS.index(str(v["evaluator"]))):
        _print_verdict(verdict)


def _print_verdict(verdict: dict[str, object]) -> None:
    ranking: list[str] = json.loads(str(verdict["ranking"]))
    means: dict[str, float] = json.loads(str(verdict["mean_by_variant"]))
    lows: dict[str, float] = json.loads(str(verdict["ci_low_by_variant"]))
    highs: dict[str, float] = json.loads(str(verdict["ci_high_by_variant"]))
    p_value = verdict["p_value"]

    print(f"\n-- Verdict: {verdict['evaluator']} --")
    print(f"{'rank':<5}{'variant':<12}{'mean':>7}   95% bootstrap CI")
    for rank, vid in enumerate(ranking, start=1):
        print(f"{rank:<5}{vid:<12}{means[vid]:>7.3f}   [{lows[vid]:.3f}, {highs[vid]:.3f}]")
    print(f"n_pairings    : {verdict['n_pairings']}")
    if p_value is None:
        print(f"paired test   : {verdict['paired_test']}  p_value=n/a")
        print("reading       : no paired p-value available; treat the ranking as descriptive.")
        return
    p = float(str(p_value))
    print(f"paired test   : {verdict['paired_test']}  p_value={p:.2e}")
    delta = means[ranking[0]] - means[ranking[-1]]
    if p < ALPHA:
        print(
            f"reading       : {ranking[0]} leads by {delta:+.3f}; the paired difference "
            f"is significant at alpha={ALPHA}."
        )
    else:
        print(
            f"reading       : {ranking[0]} leads by {delta:+.3f}, but the paired difference "
            f"is NOT significant at alpha={ALPHA} — do not ship on this evidence."
        )


if __name__ == "__main__":
    raise SystemExit(main())
