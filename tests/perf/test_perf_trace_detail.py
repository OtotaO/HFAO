"""SPEC §14.3 gate — cockpit Trace detail loads a 200-span trace in <500ms.

Times ``cockpit_trace_detail`` — the handler behind the Trace detail tab's
``cockpit.read.trace_detail`` endpoint. One call opens the DuckDB backend,
reads the trace, its scores and its causal edges, and renders the span-tree
HTML, the chat view, both tables and the summary line: everything the server
does to "load" the tab. Same seam the §10 acceptance tests use (no browser).

Not measured: Gradio's HTTP/queue hop and browser paint. Importing the
cockpit module (Gradio import + ``build_blocks``) is start-up cost, covered
by ``test_cockpit_boots_under_5s`` in the §10 suite, and is excluded here.
"""

from __future__ import annotations

import importlib
import sys
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import pytest
from hfao.compute.causal.static import stage1_static
from hfao.schema.events import Observation
from hfao.schema.scores import Score
from hfao.storage.duckdb_backend import DuckDBBackend
from perf_workload import PERF_PROJECT, TRACE_SPANS, body_chars

TRACE_DETAIL_BUDGET_S = 0.5  # §14.3
_RUNS = 5


@pytest.mark.perf
def test_trace_detail_loads_200_span_trace_under_500ms(
    seeded_duckdb: Path,
    trace_observations: list[Observation],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    perf_report: Callable[[str], None],
) -> None:
    trace_id = trace_observations[0].trace_id

    # A realistic detail page also has causal edges and scores to show:
    # persist the real Stage 1 edges and one score per generation.
    edges = stage1_static(trace_observations)
    now = datetime.now(timezone.utc)
    scores = [
        Score(
            project_id=PERF_PROJECT,
            trace_id=trace_id,
            observation_id=o.observation_id,
            name="relevance",
            value=0.5,
            source="HEURISTIC",
            timestamp=now,
        )
        for o in trace_observations
        if o.type == "GENERATION"
    ]
    # causal_edges is keyed on (project, trace, source, target, method), so
    # Stage 1 edges that differ only in edge_type collapse to one stored row.
    stored_edges = len(
        {(e.source_observation_id, e.target_observation_id, e.method) for e in edges}
    )
    backend = DuckDBBackend(str(seeded_duckdb))
    try:
        backend.write_causal_edges(edges)
        backend.write_scores(scores)
    finally:
        backend.close()

    monkeypatch.setenv("HFAO_BACKEND", "duckdb")
    monkeypatch.setenv("HFAO_DUCKDB_PATH", str(seeded_duckdb))
    monkeypatch.setenv("HFAO_BODIES_PATH", str(tmp_path / "bodies"))
    monkeypatch.setenv("HFAO_PROJECT", PERF_PROJECT)
    monkeypatch.setenv("HFAO_CONTROL_PLANE_DSN", f"sqlite:///{tmp_path / 'control.db'}")
    # The cockpit reads HFAOConfig.from_env() at import time.
    sys.modules.pop("apps.cockpit.cockpit", None)
    try:
        cockpit = importlib.import_module("apps.cockpit.cockpit")

        timings: list[float] = []
        payload: dict[str, object] = {}
        for _ in range(_RUNS):
            started = time.perf_counter()
            payload = cockpit.cockpit_trace_detail(PERF_PROJECT, trace_id)
            timings.append(time.perf_counter() - started)
    finally:
        sys.modules.pop("apps.cockpit.cockpit", None)

    tree_html = str(payload["tree_html"])
    perf_report(
        f"trace detail: {TRACE_SPANS} spans, body={body_chars()} chars, "
        f"{stored_edges} edges, {len(scores)} scores -> first call "
        f"{timings[0] * 1000:.0f}ms, worst {max(timings) * 1000:.0f}ms, "
        f"best {min(timings) * 1000:.0f}ms over {_RUNS} calls "
        f"(budget {TRACE_DETAIL_BUDGET_S * 1000:.0f}ms); "
        f"tree_html={len(tree_html) / 1024:.0f} KiB"
    )

    # The timing only means something if the whole trace was rendered.
    assert str(payload["summary"]).startswith(f"{TRACE_SPANS} spans")
    assert len(payload["edges_table"]) == stored_edges  # type: ignore[arg-type]
    assert len(payload["scores_table"]) == len(scores)  # type: ignore[arg-type]
    assert len(payload["chat_messages"]) > TRACE_SPANS // 2  # type: ignore[arg-type]
    assert tree_html.count("execute_tool") >= TRACE_SPANS // 4 - 2

    # Every call must fit the budget, including the first (cold caches).
    assert max(timings) < TRACE_DETAIL_BUDGET_S, (
        f"cockpit_trace_detail took {max(timings) * 1000:.0f}ms (worst of "
        f"{_RUNS}) for a {TRACE_SPANS}-span trace; budget is "
        f"{TRACE_DETAIL_BUDGET_S * 1000:.0f}ms (SPEC §14.3)"
    )
