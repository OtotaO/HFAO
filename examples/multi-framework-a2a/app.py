"""Multi-framework A2A causal-attribution demo (SPEC §8.1, §15.2 weeks 9-10).

Runs fully offline with zero API keys:

    uv run python examples/multi-framework-a2a/app.py

Three agents cooperate on one A2A task and the task fails. HFAO ingests the
trace and ranks *hypotheses* about which step was decisive.

What is real here
-----------------
* The wire: spans are created with the OpenTelemetry SDK via ``hfao.init()``
  and ``hfao.session()``, encoded as OTLP protobuf, and POSTed to HFAO's own
  ingest ASGI app (``hfao.ingest.server.create_app``) at ``/v1/traces``.
* Ingest and storage: normalize -> redact -> body-offload -> buffer ->
  ``IngestWriter`` -> DuckDB, in a throwaway ``$HFAO_DEMO_HOME``.
* The causal pipeline: ``hfao.compute.causal.attribute_failure`` runs Stage 1
  (static dataflow), Stage 3 (judge) and Stage 2 (counterfactual replay), and
  persists ``CausalEdge`` rows. The ranking printed at the end is read back
  from DuckDB.
* The replay drivers: HFAO's ``LangGraphReplayDriver`` and
  ``OpenAIAgentsReplayDriver`` classes, registered through their public
  ``install_replay_driver`` hooks. Each replay genuinely re-executes the
  agents below from the candidate step.

What is a stand-in
------------------
* The agents. No LangGraph, CrewAI or OpenAI Agents SDK code runs. The three
  agents are deterministic in-process Python functions that emit the
  OpenInference span shapes those frameworks' instrumentors emit, tagged with
  the matching ``framework`` metadata. The replay drivers therefore resume a
  stand-in graph / stand-in run state, not a real checkpointer.
* The judge. Stage 3 uses HFAO's ``DeterministicJudge`` (no network) instead
  of an LLM judge, so its hypothesis is a heuristic ("latest error").

The planted defect: the planner's system prompt carries a stale line ("the
latest closed fiscal year on file is FY2023"). The user asks about FY2024.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import hfao
from hfao.compute.causal import DeterministicJudge, attribute_failure
from hfao.config import HFAOConfig
from hfao.ingest.body_offload import BodyOffloader, LocalBodyStore
from hfao.ingest.buffer import make_buffer
from hfao.ingest.server import IngestWriter, create_app
from hfao.instrumentations import langgraph_extra, openai_agents_extra
from hfao.schema.causal import CausalEdge
from hfao.schema.events import Observation
from hfao.storage.duckdb_backend import DuckDBBackend
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceResponse,
)
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.trace import Status, StatusCode, Tracer
from starlette.testclient import TestClient

PROJECT = "multi-framework-a2a"
A2A_TASK_ID = "task-acme-revenue-brief"
A2A_CONTEXT_ID = "ctx-analyst-desk-7"
THREAD_ID = "thread-planner-001"

USER_REQUEST = (
    "Write a one-sentence brief on Acme Robotics total revenue for fiscal year FY2024."
)
STALE_CONTEXT_LINE = "Context: the latest closed fiscal year on file is FY2023."
PLANNER_SYSTEM_PROMPT = (
    "You are the planning node. Produce one search query for the researcher.\n"
    + STALE_CONTEXT_LINE
)

FILINGS = {
    "FY2023": "Acme Robotics annual report FY2023: total revenue was $41.8 million, "
    "up 12 percent year over year.",
    "FY2024": "Acme Robotics annual report FY2024: total revenue was $57.3 million, "
    "up 37 percent year over year.",
}

_FY = re.compile(r"FY\d{4}")
_FIGURE = re.compile(r"\$[\d.]+ million")


# --------------------------------------------------------------------------- #
# The three deterministic stand-in agents
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class TaskResult:
    brief: str | None
    error: str | None


def _oi(kind: str, framework: str, **extra: str) -> dict[str, str]:
    """OpenInference attributes common to every agent-side span."""
    return {
        "openinference.span.kind": kind,
        "metadata": json.dumps({"framework": framework, **extra}),
    }


def planner_node(tracer: Tracer, system_prompt: str, request: str) -> str:
    """LangGraph-shaped planning node. Deterministic stand-in for an LLM call.

    Behaviour: if the system prompt states a fiscal year, the node anchors on
    it; otherwise it uses the fiscal year in the user request.
    """
    prompt = f"{system_prompt}\nUser request: {request}"
    with tracer.start_as_current_span(
        "langgraph.node.plan",
        attributes={
            **_oi("LLM", "langgraph", **{"langgraph.thread_id": THREAD_ID}),
            "llm.model_name": "deterministic-planner",
            "input.value": prompt,
        },
    ) as span:
        years = _FY.findall(system_prompt) or _FY.findall(request)
        plan = f"Acme Robotics total revenue fiscal year {years[0]} annual report"
        span.set_attribute("output.value", plan)
        return plan


def researcher(tracer: Tracer, query: str) -> str:
    """CrewAI-shaped researcher: a search tool call, then a retrieval."""
    with tracer.start_as_current_span(
        "crewai.agent.researcher",
        attributes={
            **_oi("AGENT", "crewai"),
            "agent.id": "researcher-agent",
            "agent.name": "Researcher",
            "a2a.task_id": A2A_TASK_ID,
        },
    ):
        with tracer.start_as_current_span(
            "crewai.tool.search_filings",
            attributes={
                **_oi("TOOL", "crewai"),
                "tool.name": "search_filings",
                "tool.parameters": json.dumps({"query": query}),
                "input.value": query,
            },
        ) as span:
            fiscal_year = _FY.findall(query)[0]
            filing_id = f"acme-annual-report-{fiscal_year}"
            span.set_attribute("output.value", filing_id)
        with tracer.start_as_current_span(
            "crewai.retriever.fetch_filing",
            attributes={**_oi("RETRIEVER", "crewai"), "input.value": filing_id},
        ) as span:
            passage = FILINGS[fiscal_year]
            span.set_attribute("output.value", passage)
        return passage


def writer(tracer: Tracer, request: str, passage: str) -> TaskResult:
    """OpenAI-Agents-shaped writer: a generation, then a fact-check tool."""
    with tracer.start_as_current_span(
        "openai_agents.agent.writer",
        attributes={
            **_oi("AGENT", "openai_agents"),
            "agent.id": "writer-agent",
            "agent.name": "Writer",
            "a2a.task_id": A2A_TASK_ID,
        },
    ):
        run_state = json.dumps({"request": request, "passage": passage})
        prompt = f"User request: {request}\nSource passage: {passage}\nWrite the brief."
        with tracer.start_as_current_span(
            "openai_agents.generation",
            attributes={
                **_oi("LLM", "openai_agents", **{"openai_agents.run_state": run_state}),
                "llm.model_name": "deterministic-writer",
                "input.value": prompt,
            },
        ) as span:
            # Takes the figure from the passage and the period from the request
            # without checking that they agree.
            figure = _FIGURE.findall(passage)[0]
            asked_year = _FY.findall(request)[0]
            brief = (
                f"Acme Robotics reported total revenue of {figure} "
                f"for fiscal year {asked_year}."
            )
            span.set_attribute("output.value", brief)
        with tracer.start_as_current_span(
            "openai_agents.function.fact_check",
            attributes={
                **_oi("TOOL", "openai_agents"),
                "tool.name": "fact_check",
                "tool.parameters": json.dumps({"draft": brief, "source": passage}),
                "input.value": brief,
            },
        ) as span:
            source_year = _FY.findall(passage)[0]
            if source_year != asked_year:
                error = (
                    f"fact check failed: the brief presents a {source_year} figure "
                    f"as {asked_year}"
                )
                span.set_attribute("tool.error", error)
                span.set_status(Status(StatusCode.ERROR, error))
                return TaskResult(brief=None, error=error)
            span.set_attribute("output.value", "fact check passed")
            return TaskResult(brief=brief, error=None)


def run_task(tracer: Tracer, system_prompt: str, request: str) -> TaskResult:
    """Planner -> researcher -> writer, handed off over one A2A task."""
    with tracer.start_as_current_span(
        "langgraph.planner",
        attributes={
            **_oi("AGENT", "langgraph"),
            "agent.id": "planner-agent",
            "agent.name": "Planner",
            "a2a.task_id": A2A_TASK_ID,
            "input.value": request,
        },
    ):
        query = planner_node(tracer, system_prompt, request)
    passage = researcher(tracer, query)
    return writer(tracer, request, passage)


# --------------------------------------------------------------------------- #
# Replay targets for HFAO's real replay drivers (Stage 2)
# --------------------------------------------------------------------------- #

_SILENT = trace.NoOpTracer()  # replays must not write spans into the trace
REPLAY_LOG: list[str] = []  # one line per replay actually executed


class PlannerGraph:
    """What ``LangGraphReplayDriver`` resumes: ``.invoke(state, config=...)``.

    Re-runs the whole task from the planner node. The perturbation (supplied
    to the driver as ``perturb``) drops the stale context line from the
    node's system prompt.
    """

    def invoke(self, state: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
        del config  # a real graph would load the checkpoint for this thread_id
        system_prompt = PLANNER_SYSTEM_PROMPT
        if state.get("drop_stale_context"):
            system_prompt = system_prompt.replace("\n" + STALE_CONTEXT_LINE, "")
        result = run_task(_SILENT, system_prompt, USER_REQUEST)
        REPLAY_LOG.append(
            "langgraph.node.plan re-run without the stale context line -> "
            + (f"still fails ({result.error})" if result.error else f"ok: {result.brief}")
        )
        return {"brief": result.brief, "error": result.error}


def _drop_stale_context(state: dict[str, Any]) -> dict[str, Any]:
    return {**state, "drop_stale_context": True}


def resume_writer(state_json: str, perturb: dict[str, Any]) -> dict[str, Any]:
    """What ``OpenAIAgentsReplayDriver`` resumes: re-run the writer from its
    recorded run state (same request, same retrieved passage)."""
    del perturb
    state = json.loads(state_json)
    result = writer(_SILENT, state["request"], state["passage"])
    REPLAY_LOG.append(
        "openai_agents.generation re-run from its recorded run state -> "
        + (f"still fails ({result.error})" if result.error else f"ok: {result.brief}")
    )
    return {"final_output": result.brief}


# --------------------------------------------------------------------------- #
# In-process OTLP/HTTP export into HFAO's ingest app
# --------------------------------------------------------------------------- #


class InProcessOTLPExporter(SpanExporter):
    """POST OTLP protobuf to the ingest ASGI app without opening a socket."""

    def __init__(self, client: TestClient) -> None:
        self._client = client
        self.accepted = 0

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        body = encode_spans(spans).SerializeToString()
        response = self._client.post(
            "/v1/traces", content=body, headers={"content-type": "application/x-protobuf"}
        )
        if response.status_code != 200:
            return SpanExportResult.FAILURE
        # §5.1: the reply is an ExportTraceServiceResponse in the request's
        # encoding; spans not listed as rejected were accepted.
        reply = ExportTraceServiceResponse()
        reply.ParseFromString(response.content)
        self.accepted += len(spans) - int(reply.partial_success.rejected_spans)
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def _demo_home() -> Path:
    raw = os.environ.get("HFAO_DEMO_HOME")
    home = Path(raw) if raw else Path(tempfile.mkdtemp(prefix="hfao-a2a."))
    home.mkdir(parents=True, exist_ok=True)
    return home


def main() -> int:
    home = _demo_home()
    config = HFAOConfig(
        project=PROJECT,
        environment="demo",
        duckdb_path=str(home / "hfao.duckdb"),
        control_plane_dsn=f"sqlite:///{home / 'control.db'}",
        bodies_path=str(home / "bodies"),
    )
    backend = DuckDBBackend(config.duckdb_path)
    backend.init_schema()
    buffer = make_buffer(None)
    writer_thread = IngestWriter(backend, buffer)
    writer_thread.start()
    ingest_app = create_app(
        backend=backend,
        buffer=buffer,
        config=config,
        body_offloader=BodyOffloader(
            LocalBodyStore(config.bodies_path),
            threshold_bytes=config.body_offload_threshold_bytes,
        ),
    )
    try:
        with TestClient(ingest_app) as client:
            exporter = InProcessOTLPExporter(client)
            provider = TracerProvider(
                resource=Resource.create(
                    {
                        "service.name": PROJECT,
                        "hfao.project_id": PROJECT,
                        "deployment.environment": config.environment,
                    }
                )
            )
            ctx = hfao.init(
                config=config,
                tracer_provider=provider,
                span_processor=SimpleSpanProcessor(exporter),
                auto_instrument=False,
                patch_mcp=False,
            )

            # ---- 1. run the failing A2A task, traced ------------------------
            with hfao.session(session_id=A2A_CONTEXT_ID, user_id="analyst-7") as root:
                trace_id = format(root.get_span_context().trace_id, "032x")
                outcome = run_task(ctx.tracer, PLANNER_SYSTEM_PROMPT, USER_REQUEST)
            provider.force_flush()

        observations = _wait_for_trace(backend, trace_id, expected=exporter.accepted)

        print("== HFAO multi-framework A2A causal attribution ==")
        print(f"data home : {home}")
        print(f"request   : {USER_REQUEST}")
        print(f"outcome   : FAILED - {outcome.error}" if outcome.error else "outcome   : ok")
        print(
            f"ingest    : {exporter.accepted} spans accepted over OTLP/HTTP; "
            f"{len(observations)} observations stored in DuckDB"
        )
        print(f"trace_id  : {trace_id}")
        _print_trace(observations)

        # ---- 2. attribute the failure ---------------------------------------
        langgraph_extra.install_replay_driver(
            graph_factory=PlannerGraph, perturb=_drop_stale_context
        )
        openai_agents_extra.install_replay_driver(resume=resume_writer)
        judge = DeterministicJudge()
        result = attribute_failure(
            backend, project_id=PROJECT, trace_id=trace_id, config=config, judge=judge
        )

        stored = backend.get_causal_edges(PROJECT, trace_id)
        print("\n-- Causal pipeline --")
        print(f"stage 1 static edges        : {result.static_edge_count}")
        print(
            f"stage 3 judge hypotheses    : {result.judge_edge_count} "
            f"(judge={judge.model}, offline stand-in for an LLM judge)"
        )
        print(
            f"stage 2 replay candidates   : {result.stage2_evaluated} ranked, "
            f"{result.stage2_flipped} flipped the failure"
        )
        for line in REPLAY_LOG:
            print(f"  replay: {line}")
        if result.stage2_errors:
            print(f"stage 2 driver errors       : {list(result.stage2_errors)}")
        print(f"causal edges persisted      : {len(stored)}")
        _print_hypotheses(stored, observations)
        return 0
    finally:
        writer_thread.stop()
        backend.close()


def _wait_for_trace(
    backend: DuckDBBackend, trace_id: str, *, expected: int, timeout_s: float = 15.0
) -> list[Observation]:
    """Block until the background ``IngestWriter`` has flushed the trace."""
    deadline = time.monotonic() + timeout_s
    while True:
        observations = backend.get_trace(PROJECT, trace_id)
        if expected and len(observations) >= expected:
            return observations
        if time.monotonic() > deadline:
            raise RuntimeError(
                f"ingest did not flush in {timeout_s}s: "
                f"{len(observations)}/{expected} observations stored"
            )
        time.sleep(0.05)


def _label(obs: Observation) -> str:
    framework = (obs.metadata or {}).get("framework", "-")
    return f"{obs.name} [{framework}]"


def _print_trace(observations: list[Observation]) -> None:
    by_id = {o.observation_id: o for o in observations}

    def depth(o: Observation) -> int:
        d = 0
        while o.parent_observation_id and o.parent_observation_id in by_id:
            o = by_id[o.parent_observation_id]
            d += 1
        return d

    print("\n-- Trace as stored --")
    for o in observations:
        mark = "  <-- status=error" if o.status == "error" else ""
        print(f"  {'  ' * depth(o)}{o.type:<10} {_label(o)}{mark}")


_METHOD_LABEL = {
    "COUNTERFACTUAL_REPLAY": "hypothesis, replay-verified",
    "LLM_JUDGE": "hypothesis, judge only, unverified",
    "STATIC": "hypothesis, static dataflow",
    "SPECTRUM": "hypothesis, spectrum",
}


def _print_hypotheses(edges: list[CausalEdge], observations: list[Observation]) -> None:
    by_id = {o.observation_id: o for o in observations}
    structural = [e for e in edges if e.method == "STATIC" and e.confidence < 0.5]
    ranked = sorted(
        (e for e in edges if e not in structural),
        key=lambda e: (-e.confidence, e.method, e.edge_type, by_id[e.target_observation_id].name),
    )
    print("\n-- Ranked hypotheses (decision support, not verdicts) --")
    for rank, e in enumerate(ranked, start=1):
        target = by_id[e.target_observation_id]
        source = by_id[e.source_observation_id]
        where = (
            _label(target)
            if source.observation_id == target.observation_id
            else f"{_label(source)} -> {_label(target)}"
        )
        print(f"{rank}. confidence={e.confidence:.2f}  {e.edge_type}  ({_METHOD_LABEL[e.method]})")
        print(f"     where    : {where}")
        print(f"     evidence : {e.evidence}")
        print(f"     replay_supported={e.replay_supported}")
    print(
        f"\n({len(structural)} low-confidence parent/child span edges omitted from the list; "
        "they are stored too.)"
    )
    top = ranked[0]
    print(
        f"\nTop hypothesis: {_label(by_id[top.target_observation_id])} "
        f"(confidence {top.confidence:.2f}, {_METHOD_LABEL[top.method]})."
    )
    print(
        "Every line above is a hypothesis with a confidence score, not a verdict. "
        "No API keys were used."
    )


if __name__ == "__main__":
    raise SystemExit(main())
