"""Causal-attribution pipeline (SPEC §8.1).

Orchestrates, in the §8.1 order, Stage 1 (static dataflow), then Stage 2
(counterfactual replay, gated by ``PHASE >= 2`` — active since §16 Q-20 and
ranked on the Stage 1 edges), then Stage 3 (LLM judge, which receives the
static + replay-verified edges as hints) on a single trace, and persists the
resulting :class:`CausalEdge` records via the storage backend.

Triggers per §8.1:

  * any score with ``name == "success"`` and ``value < 0.5``;
  * any observation with ``status == "error"``;
  * a manual ``attribute_failure(...)`` call.

Re-runs **replace** (§16 Q-31): the new edges take the place of the trace's
stored edges, per method and only for stages that ran. A skipped judge keeps
the earlier ``LLM_JUDGE`` rows. Stage 2 runs once per candidate, so a
candidate whose replay did not complete this time keeps its earlier
``COUNTERFACTUAL_REPLAY`` row.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from hfao.compute.causal.counterfactual import (
    Stage2Result,
    stage2_counterfactual,
)
from hfao.compute.causal.judge import (
    Judge,
    select_usable_judge,
    stage3_judge,
    why_no_judge,
)
from hfao.compute.causal.static import stage1_static
from hfao.ingest.body_offload import read_back

if TYPE_CHECKING:
    from hfao.config import HFAOConfig
    from hfao.schema.causal import CausalEdge, Method
    from hfao.schema.events import Observation
    from hfao.schema.scores import Score
    from hfao.storage import StorageBackend


log = logging.getLogger(__name__)

PHASE: Literal[1, 2] = 2


@dataclass(frozen=True)
class AttributionResult:
    """What :func:`attribute_failure` returns."""

    trace_id: str
    edges: list[CausalEdge]
    static_edge_count: int
    judge_edge_count: int
    skipped_judge: bool
    stage2_evaluated: int = 0
    stage2_flipped: int = 0
    stage2_errors: tuple[str, ...] = ()


def should_attribute(
    observations: list[Observation], scores: Iterable[Score] = ()
) -> bool:
    """Return True iff the trace looks like a failure worth attributing.

    Failure signals per §8.1:
      * any score has ``name == "success"`` and ``value < 0.5``, or
      * any observation has ``status == "error"``.
    """
    if any(o.status == "error" for o in observations):
        return True
    return any(
        s.name == "success" and s.value is not None and s.value < 0.5 for s in scores
    )


def attribute_failure(
    backend: StorageBackend,
    *,
    project_id: str,
    trace_id: str,
    config: HFAOConfig,
    judge: Judge | None = None,
    persist: bool = True,
    force: bool = False,
    skip_judge: bool = False,
) -> AttributionResult:
    """Run the pipeline against an existing trace.

    Parameters
    ----------
    backend
        Storage backend implementing the ``StorageBackend`` protocol; used
        for read (``get_trace``) and write (``replace_causal_edges``).
    project_id, trace_id
        Identify the trace to attribute.
    config
        Used to construct the judge when ``judge`` is not supplied.
    judge
        Optional explicit judge. Useful for tests (``DeterministicJudge``) and
        for callers that want to share a configured client across many calls.
    persist
        When ``True`` (default), replace the stored edges of the stages that
        ran. Tests pass ``False`` to inspect the result without DB
        side effects.
    force
        When ``True``, run the pipeline even if :func:`should_attribute`
        returns ``False``. Manual triggers from the cockpit and MCP use this.
    skip_judge
        When ``True``, leave out Stage 3 (the worker's daily limit, §16 Q-52).
    """
    observations = backend.get_trace(project_id, trace_id)
    if not observations:
        return AttributionResult(
            trace_id=trace_id,
            edges=[],
            static_edge_count=0,
            judge_edge_count=0,
            skipped_judge=True,
        )
    if not force and not should_attribute(
        observations, backend.get_scores(project_id, trace_id)
    ):
        return AttributionResult(
            trace_id=trace_id,
            edges=[],
            static_edge_count=0,
            judge_edge_count=0,
            skipped_judge=True,
        )

    # Large bodies are evidence too (§6.6, §16 Q-60).
    observations = read_back(observations)

    # §8.1 order: Stage 1 → (PHASE >= 2) Stage 2 on the static edges →
    # Stage 3 with static + replay-verified edges as hints.
    static_edges = stage1_static(observations)

    stage2: Stage2Result = Stage2Result()
    if PHASE >= 2:
        try:
            stage2 = stage2_counterfactual(
                observations,
                list(static_edges),
                project_id=project_id,
                trace_id=trace_id,
            )
        except Exception:  # noqa: BLE001 — Stage 2 is non-fatal
            log.warning(
                "stage2 counterfactual failed for trace %s; skipping",
                trace_id,
                exc_info=True,
            )
            stage2 = Stage2Result()

    judge_obj = None if skip_judge else judge or select_usable_judge(config)
    judge_edges: list[CausalEdge] = []
    skipped_judge = judge_obj is None
    if judge_obj is None:
        if not skip_judge:
            log.warning(
                "stage3 skipped for trace %s: no judge provider is available (%s)",
                trace_id,
                why_no_judge(config),
            )
    else:
        try:
            judge_edges = stage3_judge(
                observations,
                list(static_edges) + list(stage2.edges),
                judge=judge_obj,
            )
        except Exception:  # noqa: BLE001 — judge failures must not break the pipeline
            # Skip Stage 3 on any judge error (network, API, context overflow,
            # JSON parse) but log it. Stage 1 edges still land. The caller can
            # detect this via ``skipped_judge`` and (re-)run with another judge.
            log.warning(
                "stage3 judge failed for trace %s; skipping", trace_id, exc_info=True
            )
            skipped_judge = True

    edges = list(static_edges) + list(judge_edges) + list(stage2.edges)
    if persist:
        ran: list[Method] = ["STATIC"]
        kept: list[CausalEdge] = []
        if stage2.replayed:
            ran.append("COUNTERFACTUAL_REPLAY")
            candidates = {e.target_observation_id for e in static_edges}
            kept = [
                e
                for e in backend.get_causal_edges(project_id, trace_id)
                if e.method == "COUNTERFACTUAL_REPLAY"
                and e.target_observation_id in candidates - stage2.replayed
            ]
        if not skipped_judge:
            ran.append("LLM_JUDGE")
        backend.replace_causal_edges(project_id, trace_id, edges + kept, ran)
    return AttributionResult(
        trace_id=trace_id,
        edges=edges,
        static_edge_count=len(static_edges),
        judge_edge_count=len(judge_edges),
        skipped_judge=skipped_judge,
        stage2_evaluated=stage2.candidates_evaluated,
        stage2_flipped=len(stage2.edges),
        stage2_errors=tuple(stage2.driver_errors),
    )


__all__ = [
    "PHASE",
    "AttributionResult",
    "attribute_failure",
    "should_attribute",
]
