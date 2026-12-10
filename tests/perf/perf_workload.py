"""Deterministic synthetic workloads shared by the §14.3 perf gates.

Everything here is test-side data generation. The gates themselves push
this data through the real HFAO code paths (OTLP parse -> normalize ->
redact -> body offload -> buffer -> writer -> DuckDB; cockpit handlers;
``stage1_static``).

SPEC §14.3 fixes the span *count* of the trace gates (200) and the ingest
rate (5K spans/s) but is silent on span shape and body size. The shapes
below are this harness's choice, documented in ``tests/perf/README.md``.
"""

from __future__ import annotations

import json
import os
import random
from datetime import datetime, timedelta, timezone

from hfao.schema.otlp import Span
from opentelemetry.proto.collector.trace.v1 import trace_service_pb2
from opentelemetry.proto.trace.v1 import trace_pb2

PERF_PROJECT = "perf"
TRACE_SPANS = 200  # §14.3: "a 200-span trace"
DEFAULT_BODY_CHARS = 1024

_WORDS = (
    "agent", "tool", "span", "trace", "model", "prompt", "token", "retrieval",
    "vector", "index", "query", "answer", "context", "window", "latency", "budget",
    "handoff", "planner", "worker", "critic", "summary", "document", "chunk",
    "passage", "ranking", "score", "judge", "replay", "causal", "edge", "invoice",
    "ticket", "order", "customer", "refund", "policy", "shipment", "warehouse",
    "ledger",
)
_BASE_TIME = datetime(2026, 1, 15, 12, 0, 0, tzinfo=timezone.utc)
_SUB_AGENTS = ("planner", "researcher", "writer")


def body_chars() -> int:
    """Body size (chars) of each input/output in the 200-span trace.

    ``HFAO_PERF_BODY_CHARS`` overrides the default; see README.md for why
    this knob exists (SPEC §14.3 does not fix a body size).
    """
    return int(os.environ.get("HFAO_PERF_BODY_CHARS") or DEFAULT_BODY_CHARS)


def _text(rng: random.Random, n_chars: int) -> str:
    """Pseudo-prose of roughly ``n_chars`` characters.

    Each word carries a random numeric suffix so two independently generated
    texts do not share a 32-char substring by accident (which would turn the
    Stage 1 "no match" scans into cheap early exits).
    """
    parts: list[str] = []
    size = 0
    while size < n_chars:
        w = f"{rng.choice(_WORDS)}{rng.randrange(10_000)}"
        parts.append(w)
        size += len(w) + 1
    return " ".join(parts)[:n_chars]


def _messages(role: str, content: str) -> str:
    return json.dumps([{"role": role, "content": content}])


def build_trace_spans(
    *,
    trace_id: str = "f" * 32,
    n_spans: int = TRACE_SPANS,
    body_chars: int = DEFAULT_BODY_CHARS,
    seed: int = 1337,
) -> list[Span]:
    """A multi-agent RAG trace with exactly ``n_spans`` spans.

    Layout: 1 root agent, 3 sub-agents, then repeating 4-span cycles under
    the sub-agents::

        RETRIEVAL   output = documents
        GENERATION  input quotes the retrieval output      (DATAFLOW match)
        TOOL        arguments quote the generation output  (TOOL_DEPENDENCY)
        GENERATION  input is unrelated text                (full no-match scan)

    The final tool call errors, so the trace qualifies for attribution
    (§8.1 trigger). Fully deterministic for a given ``seed``.
    """
    if n_spans < 1 + len(_SUB_AGENTS) + 4:
        raise ValueError("n_spans too small for the trace layout")
    rng = random.Random(seed)
    spans: list[Span] = []

    def _add(
        name: str,
        parent: str | None,
        attributes: dict[str, object],
        *,
        status: str = "ok",
    ) -> str:
        idx = len(spans)
        span_id = f"{idx + 1:016x}"
        start = _BASE_TIME + timedelta(milliseconds=50 * idx)
        attrs: dict[str, object] = {"hfao.project_id": PERF_PROJECT, **attributes}
        spans.append(
            Span(
                trace_id=trace_id,
                span_id=span_id,
                parent_span_id=parent,
                name=name,
                start_time=start,
                end_time=start + timedelta(milliseconds=40),
                status="error" if status == "error" else "ok",
                status_message="tool timeout" if status == "error" else None,
                attributes=dict(attrs),
            )
        )
        return span_id

    root = _add(
        "invoke_agent",
        None,
        {
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.agent.id": "orchestrator",
            "gen_ai.agent.name": "Orchestrator",
        },
    )
    agents = [
        _add(
            "invoke_agent",
            root,
            {
                "gen_ai.operation.name": "invoke_agent",
                "gen_ai.agent.id": a,
                "gen_ai.agent.name": a.title(),
            },
        )
        for a in _SUB_AGENTS
    ]

    cycle = 0
    while len(spans) < n_spans:
        parent = agents[cycle % len(agents)]
        agent_id = _SUB_AGENTS[cycle % len(agents)]
        step = len(spans) % 4  # 4 header spans, so cycles start at step 0
        remaining = n_spans - len(spans)
        if step == 0:
            docs = _text(rng, body_chars)
            _add(
                "retrieve",
                parent,
                {
                    "openinference.span.kind": "RETRIEVER",
                    "input.value": _text(rng, 64),
                    "output.value": docs,
                    "agent.id": agent_id,
                },
            )
            last_docs = docs
        elif step == 1:
            answer = _text(rng, body_chars)
            _add(
                "chat",
                parent,
                {
                    "gen_ai.operation.name": "chat",
                    "gen_ai.request.model": "gpt-4o",
                    "gen_ai.usage.input_tokens": 400,
                    "gen_ai.usage.output_tokens": 200,
                    "gen_ai.agent.id": agent_id,
                    "gen_ai.input.messages": _messages(
                        "user", f"Use this context: {last_docs}"
                    ),
                    "gen_ai.output.messages": _messages("assistant", answer),
                },
            )
            last_answer = answer
        elif step == 2:
            _add(
                "execute_tool",
                parent,
                {
                    "gen_ai.operation.name": "execute_tool",
                    "gen_ai.tool.name": "write_report",
                    "gen_ai.tool.call.id": f"call-{len(spans)}",
                    "gen_ai.tool.call.arguments": json.dumps(
                        {"draft": last_answer[: max(body_chars // 2, 64)]}
                    ),
                    "gen_ai.tool.call.result": "stored",
                    "gen_ai.agent.id": agent_id,
                },
                status="error" if remaining <= 4 else "ok",
            )
        else:
            _add(
                "chat",
                parent,
                {
                    "gen_ai.operation.name": "chat",
                    "gen_ai.request.model": "claude-haiku-4-5",
                    "gen_ai.usage.input_tokens": 300,
                    "gen_ai.usage.output_tokens": 150,
                    "gen_ai.agent.id": agent_id,
                    "gen_ai.input.messages": _messages("user", _text(rng, body_chars)),
                    "gen_ai.output.messages": _messages(
                        "assistant", _text(rng, body_chars)
                    ),
                },
            )
            cycle += 1
    return spans


# --------------------------------------------------------------------------- #
# Ingest load: OTLP/HTTP protobuf export requests
# --------------------------------------------------------------------------- #

SPANS_PER_TRACE = 10
INGEST_BODY_CHARS = 256


class ExportRequestFactory:
    """Mints OTLP ``ExportTraceServiceRequest`` bodies with unique span ids.

    One template request is built once; each :meth:`build` call only rewrites
    the trace/span/parent ids and re-serializes, so the load generator spends
    as little CPU as possible (it shares the box with the server under test).

    Each request carries ``spans_per_request`` spans grouped into traces of
    ``SPANS_PER_TRACE``: one ``invoke_agent`` root, then alternating ``chat``
    (with ``INGEST_BODY_CHARS`` input/output messages and token usage) and
    ``execute_tool`` children.
    """

    def __init__(self, spans_per_request: int, *, seed: int = 7) -> None:
        self.spans_per_request = spans_per_request
        rng = random.Random(seed)
        req = trace_service_pb2.ExportTraceServiceRequest()
        rs = req.resource_spans.add()
        kv = rs.resource.attributes.add()
        kv.key = "hfao.project_id"
        kv.value.string_value = PERF_PROJECT
        kv = rs.resource.attributes.add()
        kv.key = "service.name"
        kv.value.string_value = "perf-loadgen"
        ss = rs.scope_spans.add()
        for i in range(spans_per_request):
            sp = ss.spans.add()
            pos = i % SPANS_PER_TRACE
            sp.start_time_unix_nano = 1_768_000_000_000_000_000 + i * 1_000_000
            sp.end_time_unix_nano = sp.start_time_unix_nano + 80_000_000
            sp.status.code = trace_pb2.Status.STATUS_CODE_OK
            if pos == 0:
                sp.name = "invoke_agent"
                self._attr(sp, "gen_ai.operation.name", "invoke_agent")
                self._attr(sp, "gen_ai.agent.id", "orchestrator")
                self._attr(sp, "gen_ai.agent.name", "Orchestrator")
            elif pos % 2 == 1:
                sp.name = "chat"
                self._attr(sp, "gen_ai.operation.name", "chat")
                self._attr(sp, "gen_ai.request.model", "gpt-4o")
                self._attr(sp, "gen_ai.usage.input_tokens", 400)
                self._attr(sp, "gen_ai.usage.output_tokens", 200)
                self._attr(
                    sp,
                    "gen_ai.input.messages",
                    _messages("user", _text(rng, INGEST_BODY_CHARS)),
                )
                self._attr(
                    sp,
                    "gen_ai.output.messages",
                    _messages("assistant", _text(rng, INGEST_BODY_CHARS)),
                )
            else:
                sp.name = "execute_tool"
                self._attr(sp, "gen_ai.operation.name", "execute_tool")
                self._attr(sp, "gen_ai.tool.name", "search")
                self._attr(sp, "gen_ai.tool.call.id", f"call-{i}")
                self._attr(
                    sp,
                    "gen_ai.tool.call.arguments",
                    json.dumps({"q": _text(rng, 64)}),
                )
                self._attr(sp, "gen_ai.tool.call.result", _text(rng, INGEST_BODY_CHARS))
        self._req = req
        self._spans = ss.spans

    @staticmethod
    def _attr(sp: trace_pb2.Span, key: str, value: str | int) -> None:
        a = sp.attributes.add()
        a.key = key
        if isinstance(value, int):
            a.value.int_value = value
        else:
            a.value.string_value = value

    def build(self, request_seq: int) -> bytes:
        """Serialize a request whose ids are unique for ``request_seq``.

        Not thread-safe: give each sender thread its own factory.
        """
        root_id = b""
        trace_id = b""
        for i, sp in enumerate(self._spans):
            pos = i % SPANS_PER_TRACE
            if pos == 0:
                trace_no = i // SPANS_PER_TRACE
                trace_id = request_seq.to_bytes(8, "big") + (trace_no + 1).to_bytes(
                    8, "big"
                )
            sp.trace_id = trace_id
            sp.span_id = (request_seq + 1).to_bytes(4, "big") + (i + 1).to_bytes(
                4, "big"
            )
            if pos == 0:
                root_id = sp.span_id
                sp.parent_span_id = b""
            else:
                sp.parent_span_id = root_id
        return self._req.SerializeToString()
