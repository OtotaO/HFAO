"""SPEC §14.3 gate — causal attribution Stage 1: <2s on a 200-span trace.

Reads the 200-span trace back from DuckDB with ``get_trace`` (what
``attribute_failure`` does) and times ``stage1_static`` alone: Stage 1 is
the pure static-dataflow pass (§8.1); the judge and replay stages are not
part of this gate.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import pytest
from hfao.compute.causal.pipeline import should_attribute
from hfao.compute.causal.static import stage1_static
from hfao.schema.events import Observation
from hfao.storage.duckdb_backend import DuckDBBackend
from perf_workload import PERF_PROJECT, TRACE_SPANS, body_chars

STAGE1_BUDGET_S = 2.0  # §14.3
_RUNS = 3


@pytest.mark.perf
def test_causal_stage1_under_2s_on_200_span_trace(
    seeded_duckdb: Path,
    trace_observations: list[Observation],
    perf_report: Callable[[str], None],
) -> None:
    backend = DuckDBBackend(str(seeded_duckdb))
    try:
        observations = backend.get_trace(PERF_PROJECT, trace_observations[0].trace_id)
    finally:
        backend.close()
    assert len(observations) == TRACE_SPANS
    assert should_attribute(observations), "workload must be a failing trace (§8.1)"

    timings: list[float] = []
    edges = []
    for _ in range(_RUNS):
        started = time.perf_counter()
        edges = stage1_static(observations)
        timings.append(time.perf_counter() - started)

    by_type = Counter(e.edge_type for e in edges)
    perf_report(
        f"causal stage 1: {TRACE_SPANS} spans, body={body_chars()} chars -> "
        f"worst {max(timings):.3f}s, best {min(timings):.3f}s over {_RUNS} runs "
        f"(budget {STAGE1_BUDGET_S:.1f}s); edges={dict(sorted(by_type.items()))}"
    )

    # The timing only means something if Stage 1 did its real work.
    assert all(e.method == "STATIC" for e in edges)
    assert by_type["TOOL_DEPENDENCY"] > 0
    # §16 Q-30: one edge per pair; here the conditioning rule matches the pairs the
    # stronger dataflow rule does, so its evidence is merged into those edges.
    assert any("sibling observation's output verbatim" in (e.evidence or "") for e in edges)
    assert by_type["DATAFLOW"] >= TRACE_SPANS - 1  # parent/child edges alone

    assert max(timings) < STAGE1_BUDGET_S, (
        f"Stage 1 took {max(timings):.3f}s (worst of {_RUNS}) on a "
        f"{TRACE_SPANS}-span trace with {body_chars()}-char bodies; "
        f"budget is {STAGE1_BUDGET_S}s (SPEC §14.3)"
    )
