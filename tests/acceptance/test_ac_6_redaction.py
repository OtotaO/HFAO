"""AC §6.7 — PII redaction acceptance tests (SPEC §6.5).

§6.7 names two redaction tests:

- test_redaction_regex_email
- test_redaction_presidio_optional

They live in their own file to keep the existing DuckDB/ClickHouse split of
the §6 suite; §6.7 names the tests, not the file. The extra cases below pin
every default built-in kind and the ingest wiring (a span posted to
``/v1/traces`` is redacted before it is buffered).
"""

from __future__ import annotations

import logging
import sys
import types
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import msgspec
import pytest
from hfao.config import HFAOConfig
from hfao.ingest import redact as redact_mod
from hfao.ingest.buffer import MemoryBuffer
from hfao.ingest.redact import RedactionConfig, Redactor
from hfao.ingest.server import create_app
from hfao.schema.events import Observation, ToolCall
from hfao.storage.duckdb_backend import DuckDBBackend
from opentelemetry.proto.collector.trace.v1 import trace_service_pb2
from starlette.testclient import TestClient

_ANTHROPIC_KEY = "sk-ant-api03-" + "A" * 95
_OPENAI_KEY = "sk-proj-" + "b" * 32


def test_redaction_regex_email() -> None:
    assert Redactor().redact_text("mail bob@example.com") == "mail [REDACTED:email]"


@pytest.mark.parametrize(
    ("kind", "raw"),
    [
        ("email", "bob@example.com"),
        ("phone", "+14155552671"),
        ("cc", "4111 1111 1111 1111"),
        ("ssn", "123-45-6789"),
        ("aws_key", "AKIAABCDEFGHIJKLMNOP"),
        ("anthropic_key", _ANTHROPIC_KEY),
        ("openai_key", _OPENAI_KEY),
    ],
)
def test_redaction_builtin_kinds_default_on(kind: str, raw: str) -> None:
    """§6.5: every default built-in kind is replaced with [REDACTED:{kind}]."""
    out = Redactor().redact_text(f"value: {raw} end")
    assert raw not in out
    assert out == f"value: [REDACTED:{kind}] end"


def test_redaction_cc_requires_luhn() -> None:
    # Not Luhn-valid: a 16-digit order number is not a card.
    assert Redactor().redact_text("order 1234 5678 9012 3456") == (
        "order 1234 5678 9012 3456"
    )


def test_redaction_disabled_returns_text_unchanged() -> None:
    text = "mail bob@example.com SSN 123-45-6789"
    assert Redactor(RedactionConfig(enabled=False)).redact_text(text) == text


def test_redaction_covers_every_observation_text_field() -> None:
    now = datetime.now(timezone.utc)
    obs = Observation(
        project_id="p1",
        trace_id="t1",
        observation_id="o1",
        name="lookup",
        type="TOOL",
        start_time=now,
        ingested_at=now,
        input="from bob@example.com",
        output="SSN 123-45-6789",
        status_message="failed for bob@example.com",
        tool_calls=[
            ToolCall(
                id="c1",
                name="lookup",
                arguments='{"to":"bob@example.com","ssn":"123-45-6789"}',
                result="sent to bob@example.com",
                error="bounced 123-45-6789",
            )
        ],
        metadata={"email": "bob@example.com"},
    )
    out = Redactor().redact_observation(obs)
    blob = msgspec.json.encode(
        [
            out.input,
            out.output,
            out.status_message,
            out.tool_calls,
            out.metadata,
        ]
    ).decode()
    assert "bob@example.com" not in blob
    assert "123-45-6789" not in blob
    assert out.tool_calls[0].name == "lookup"
    assert out.metadata == {"email": "[REDACTED:email]"}


def test_ingest_redacts_before_buffering(tmp_path: Path) -> None:
    """§6.5 "pre-validation": the ingest path stores only redacted bodies."""
    req = trace_service_pb2.ExportTraceServiceRequest()
    rs = req.resource_spans.add()
    kv = rs.resource.attributes.add()
    kv.key = "hfao.project_id"
    kv.value.string_value = "redact-test"
    sp = rs.scope_spans.add().spans.add()
    sp.trace_id = bytes.fromhex("ab" * 16)
    sp.span_id = bytes.fromhex("cd" * 8)
    sp.name = "chat"
    sp.start_time_unix_nano = 1700000000_000_000_000
    sp.end_time_unix_nano = 1700000000_100_000_000
    for key, val in [
        ("gen_ai.operation.name", "chat"),
        ("gen_ai.request.model", "m"),
        ("gen_ai.input.messages", '[{"role":"user","content":"contact bob@example.com"}]'),
    ]:
        a = sp.attributes.add()
        a.key = key
        a.value.string_value = val

    backend = DuckDBBackend(":memory:")
    backend.init_schema()
    buf = MemoryBuffer()
    cfg = HFAOConfig(project="redact-test", bodies_path=str(tmp_path / "bodies"))
    app = create_app(backend=backend, buffer=buf, config=cfg)
    with TestClient(app) as client:
        r = client.post(
            "/v1/traces",
            content=req.SerializeToString(),
            headers={"content-type": "application/x-protobuf"},
        )
    assert r.status_code == 200
    obs, _ = buf.drain(timeout=0.5)
    assert len(obs) == 1
    assert "bob@example.com" not in msgspec.json.encode(obs[0]).decode()
    assert obs[0].input is not None
    assert "[REDACTED:email]" in obs[0].input


def test_redaction_presidio_optional(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """§6.5: Presidio is optional; without it, regex redaction still applies.

    Presidio's absence is simulated even when the extra is installed, so the
    test never triggers a spaCy model download.
    """
    monkeypatch.setitem(sys.modules, "presidio_analyzer", None)
    monkeypatch.setitem(sys.modules, "presidio_anonymizer", None)
    monkeypatch.setattr(redact_mod, "_presidio_warned", False)
    with caplog.at_level(logging.WARNING, logger=redact_mod.__name__):
        r1 = Redactor(RedactionConfig(use_presidio=True))
        r2 = Redactor(RedactionConfig(use_presidio=True))
    warnings = [rec for rec in caplog.records if "presidio" in rec.getMessage()]
    assert len(warnings) == 1, "missing-presidio warning must be logged once"
    for r in (r1, r2):
        assert r.redact_text("mail bob@example.com") == "mail [REDACTED:email]"


def test_redaction_presidio_runs_after_regex(monkeypatch: pytest.MonkeyPatch) -> None:
    """§6.5: when enabled, Presidio runs after the regex layer.

    Presidio is stubbed so no spaCy model is loaded.
    """
    seen: list[str] = []

    class _Analyzer:
        def analyze(self, *, text: str, entities: list[str], language: str) -> list[Any]:
            seen.append(text)
            assert entities == ["PERSON", "LOCATION"]
            assert language == "en"
            return ["hit"]

    class _Result:
        def __init__(self, text: str) -> None:
            self.text = text

    class _Anonymizer:
        def anonymize(self, *, text: str, analyzer_results: list[Any]) -> _Result:
            assert analyzer_results == ["hit"]
            return _Result(text.replace("Alice", "<PERSON>"))

    analyzer_mod = types.ModuleType("presidio_analyzer")
    analyzer_mod.AnalyzerEngine = _Analyzer  # type: ignore[attr-defined] — stub module
    anonymizer_mod = types.ModuleType("presidio_anonymizer")
    anonymizer_mod.AnonymizerEngine = _Anonymizer  # type: ignore[attr-defined] — stub module
    monkeypatch.setitem(sys.modules, "presidio_analyzer", analyzer_mod)
    monkeypatch.setitem(sys.modules, "presidio_anonymizer", anonymizer_mod)

    r = Redactor(RedactionConfig(use_presidio=True))
    out = r.redact_text("Alice wrote from bob@example.com")
    assert out == "<PERSON> wrote from [REDACTED:email]"
    # Presidio saw the regex-redacted text, never the raw email.
    assert seen == ["Alice wrote from [REDACTED:email]"]

    # Off by default.
    assert Redactor().redact_text("Alice") == "Alice"
