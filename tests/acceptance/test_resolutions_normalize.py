"""Accepted §16 resolutions of the normalizer, redaction and SDK extras.

Q-40 (MCP ``_meta``), Q-42 (replay metadata), Q-43 (cost), Q-45 (reranker
flag), Q-46 (redaction profiles) and Q-48 (OpenAI Agents agent id).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from hfao.ingest.normalize import normalize
from hfao.schema.otlp import Span

_NOW = datetime(2026, 4, 20, tzinfo=timezone.utc)


def _span(attributes: dict[str, Any], **over: Any) -> Span:
    fields: dict[str, Any] = {
        "trace_id": "a" * 32,
        "span_id": "b" * 16,
        "name": "op",
        "start_time": _NOW,
        "end_time": _NOW,
        "attributes": attributes,
    }
    return Span(**{**fields, **over})


# ---- Q-45: reranker flag ---------------------------------------------------


def test_reranker_is_told_apart_from_retriever() -> None:
    [rerank] = normalize(_span({"openinference.span.kind": "RERANKER", "metadata": '{"k":"v"}'}))
    [retrieve] = normalize(_span({"openinference.span.kind": "RETRIEVER"}))
    assert rerank.type == retrieve.type == "RETRIEVAL"
    assert rerank.metadata == {"k": "v", "openinference.span.kind": "RERANKER"}
    assert retrieve.metadata == {}
