"""PII redaction for ingested observation bodies.

SPEC §6.5. Two layers:

1. Always-on regex sweep over the built-in pattern set (emails, phone
   numbers, credit cards, SSN, AWS keys, Anthropic/OpenAI API keys, IP
   addresses). Matches are replaced with ``[REDACTED:{kind}]`` or, if
   ``hash_only=True``, with ``sha256:{first12}`` — the latter is useful
   for correlating repeated PII occurrences without storing the value.
2. Optional Presidio pass (``pip install hfao[presidio]``). Off by default;
   configurable entity list. Falls back silently if presidio isn't
   installed and ``use_presidio=True`` — a warning is emitted once.

``HFAO_REDACTION_PROFILE`` (§16 Q-46) picks the configuration: ``off``,
``standard`` (the defaults below) or ``strict`` (adds IP addresses and hashes
``user_id``). ``standard`` keeps ``user_id`` as sent, because it is a cost and
filter dimension.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from typing import Any, cast

import msgspec
from msgspec import Struct, field

from hfao.config import RedactionProfile
from hfao.schema.events import Observation
from hfao.schema.scores import Score

log = logging.getLogger(__name__)

_DEFAULT_KINDS: frozenset[str] = frozenset(
    {"email", "phone", "cc", "ssn", "aws_key", "anthropic_key", "openai_key"}
)


def _default_kinds() -> set[str]:
    return set(_DEFAULT_KINDS)


def _default_presidio_entities() -> list[str]:
    return ["PERSON", "LOCATION"]


class RedactionConfig(Struct, kw_only=True):
    enabled: bool = True
    builtin_kinds: set[str] = field(default_factory=_default_kinds)
    use_presidio: bool = False
    presidio_entities: list[str] = field(default_factory=_default_presidio_entities)
    hash_only: bool = False
    hash_user_id: bool = False

    @classmethod
    def for_profile(cls, profile: RedactionProfile) -> RedactionConfig:
        """The configuration ``HFAO_REDACTION_PROFILE`` names (§16 Q-46)."""
        if profile == "off":
            return cls(enabled=False)
        if profile == "strict":
            return cls(builtin_kinds=_default_kinds() | {"ip"}, hash_user_id=True)
        return cls()


# Compiled regex registry. Order matters — specific patterns first so they
# don't get eaten by more general ones (API keys before generic IPs, etc.).
_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("anthropic_key", re.compile(r"sk-ant-api03-[A-Za-z0-9_-]{93,}")),
    ("openai_key", re.compile(r"sk-(?:proj-)?[A-Za-z0-9_-]{20,}")),
    ("aws_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    # The lookbehind (instead of a leading ``\b``) lets a match start only at
    # the beginning of a local-part run, keeping the scan linear on long
    # dotted/punctuated text with no ``@`` (a leading ``\b`` was O(n^2)).
    (
        "email",
        re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    # A whole run of digit groups: a card number may be only part of it.
    ("cc", re.compile(r"\b\d(?:[ -]?\d){12,}\b")),
    ("phone", re.compile(r"\+[1-9]\d{6,14}\b")),
    ("ip", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
]


# A literal every match of the pattern must contain. A substring test costs far
# less than a regex scan, and most bodies hold none of these (§14.3 ingest
# budget). Kinds without such a literal are always scanned.
_REQUIRED_LITERAL: dict[str, str] = {
    "anthropic_key": "sk-ant-api03-",
    "openai_key": "sk-",
    "aws_key": "AKIA",
    "email": "@",
    "ssn": "-",
    "phone": "+",
    "ip": ".",
}


# Metadata a replay driver uses as an identifier (§16 Q-42).
_RESUME_IDS = ("langgraph.thread_id", "claude_agent_sdk.session_id")


_presidio_warned = False


class _Repl:
    """Callable wrapper that binds a kind at construction time.

    Using a class instead of a closure avoids the loop-variable binding
    pitfall (ruff B023) without sacrificing readability.
    """

    __slots__ = ("_handler", "_kind")

    def __init__(self, handler: Any, kind: str) -> None:
        self._handler = handler
        self._kind = kind

    def __call__(self, m: re.Match[str]) -> str:
        result: str = self._handler(m.group(0), self._kind)
        return result


class Redactor:
    def __init__(self, config: RedactionConfig | None = None) -> None:
        self.config = config or RedactionConfig()
        self._presidio: Any | None = None
        if self.config.use_presidio:
            self._presidio = _load_presidio()

    def redact_text(self, text: str) -> str:
        if not self.config.enabled or not text:
            return text
        out = self._sweep(text)
        # Inside JSON, ``\\n4111 …`` hides the word boundary the patterns need
        # and ``\\nbob@…`` would lose half of its escape: sweep decoded strings.
        if ("\\" in text or out != text) and text.lstrip()[:1] in ("{", "[", '"'):
            out = self._sweep_json(text, fallback=out)
        if self._presidio is not None:
            out = self._presidio_redact(out)
        return out

    def _sweep_json(self, text: str, *, fallback: str) -> str:
        """Redact the strings and numbers of a JSON document, keeping it valid.

        Returns ``text`` itself when nothing matched, and ``fallback`` (the
        sweep over the raw text) when it is not parseable JSON.
        """
        duplicate_keys = False

        def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            nonlocal duplicate_keys
            d = dict(pairs)
            duplicate_keys = duplicate_keys or len(d) != len(pairs)
            return d

        try:
            doc: Any = json.loads(text, object_pairs_hook=_object)
            clean = self._sweep_value(doc)
            # A repeated key hides its earlier values from the sweep; writing
            # the document back drops them.
            if clean == doc and not duplicate_keys:
                return text
            out = json.dumps(clean, ensure_ascii=False)
            try:
                out.encode("utf-8")
            except UnicodeEncodeError:  # an escaped lone surrogate
                out = json.dumps(clean)
            return out
        except (ValueError, RecursionError):
            return fallback

    def _sweep_value(self, value: Any) -> Any:
        if isinstance(value, str):
            # Without presidio, which runs once over the whole body.
            out = self._sweep(value)
            if ("\\" in value or out != value) and value.lstrip()[:1] in ("{", "[", '"'):
                return self._sweep_json(value, fallback=out)  # e.g. tool arguments
            return out
        if isinstance(value, dict):
            items = cast("dict[str, Any]", value).items()
            return {self._sweep(k): self._sweep_value(v) for k, v in items}
        if isinstance(value, list):
            return [self._sweep_value(v) for v in cast("list[Any]", value)]
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            raw = str(value)
            out = self._sweep(raw)
            return value if out == raw else out
        return value

    def _sweep(self, text: str) -> str:
        out = text
        for kind, pat in _PATTERNS:
            if kind not in self.config.builtin_kinds:
                continue
            if _REQUIRED_LITERAL.get(kind, "") not in out:
                continue
            handler = self._sub_cc if kind == "cc" else self._replacement
            out = pat.sub(_Repl(handler, kind), out)
        return out

    def redact_observation(self, obs: Observation) -> Observation:
        """Redact every free-text field that can carry user data.

        Bodies, status message, tags, tool-call arguments/results/errors, and
        the values (not keys) of metadata, model parameters and tool
        definitions. ``user_id`` is hashed when the configuration asks for it.
        """
        if not self.config.enabled:
            return obs
        return msgspec.structs.replace(
            obs,
            input=self._opt(obs.input),
            output=self._opt(obs.output),
            status_message=self._opt(obs.status_message),
            user_id=self._user_id(obs.user_id),
            tags=[self.redact_text(t) for t in obs.tags],
            tool_calls=[
                msgspec.structs.replace(
                    tc,
                    arguments=self.redact_text(tc.arguments),
                    result=self._opt(tc.result),
                    error=self._opt(tc.error),
                )
                for tc in obs.tool_calls
            ],
            metadata=self._metadata(obs.metadata),
            model_parameters=self._values(obs.model_parameters),
            tool_definitions=self._values(obs.tool_definitions),
        )

    def redact_score(self, score: Score) -> Score:
        """Redact a score's free-text fields (judge comment, string value)."""
        if not self.config.enabled:
            return score
        return msgspec.structs.replace(
            score,
            comment=self._opt(score.comment),
            string_value=self._opt(score.string_value),
        )

    def _opt(self, text: str | None) -> str | None:
        return self.redact_text(text) if text else text

    def _user_id(self, user_id: str | None) -> str | None:
        """Unsalted, so one user keeps one id across processes and time."""
        if not self.config.hash_user_id or not user_id:
            return user_id
        return f"sha256:{hashlib.sha256(user_id.encode('utf-8')).hexdigest()[:32]}"

    def _values(self, d: dict[str, str]) -> dict[str, str]:
        return {k: self.redact_text(v) for k, v in d.items()}

    def _metadata(self, md: dict[str, str]) -> dict[str, str]:
        out = self._values(md)
        for key in _RESUME_IDS:
            # Resuming "[REDACTED:phone]" would start a new thread, and its
            # success would pass for a verified fix (§8.1 Stage 2).
            if key in out and out[key] != md[key]:
                del out[key]
        return out

    # ---- internals ----

    def _replacement(self, value: str, kind: str) -> str:
        if self.config.hash_only:
            digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]
            return f"sha256:{digest}"
        return f"[REDACTED:{kind}]"

    def _sub_cc(self, candidate: str, kind: str) -> str:
        out: list[str] = []
        pos = 0
        for start, end in _card_spans(candidate):
            out.append(candidate[pos:start])
            out.append(self._replacement(candidate[start:end], kind))
            pos = end
        return "".join(out) + candidate[pos:]

    def _presidio_redact(self, text: str) -> str:
        presidio: Any = self._presidio
        if presidio is None:
            return text
        try:
            results = presidio["analyzer"].analyze(
                text=text, entities=self.config.presidio_entities, language="en"
            )
            anonymized = presidio["anonymizer"].anonymize(text=text, analyzer_results=results)
            return str(anonymized.text)
        except Exception as e:  # noqa: BLE001
            log.warning("presidio redaction failed; returning pre-presidio text: %s", e)
            return text


_MIN_CARD_GROUP = 3


def _card_spans(run: str) -> list[tuple[int, int]]:
    """Where a run of digit groups holds card numbers; overlaps are joined.

    The run can go on past the card, as in ``4111 1111 1111 1111 12/27``, so
    its parts are tried too, from group to group. Only groups as long as cards
    are printed in count there: any 13 digits pass the checksum one time in ten.
    """
    if _luhn_ok(re.sub(r"[ -]", "", run)):
        return [(0, len(run))]
    groups = [m.span() for m in re.finditer(r"\d+", run)]
    spans: list[tuple[int, int]] = []
    for i, (start, _) in enumerate(groups):
        digits = ""
        for a, b in groups[i : i + 19 // _MIN_CARD_GROUP + 1]:
            digits += run[a:b]
            if b - a < _MIN_CARD_GROUP or len(digits) > 19:
                break
            if not _luhn_ok(digits):
                continue
            if spans and start < spans[-1][1]:
                spans[-1] = (spans[-1][0], max(b, spans[-1][1]))
            else:
                spans.append((start, b))
    return spans


def _luhn_ok(digits: str) -> bool:
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch)
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _load_presidio() -> Any | None:
    # presidio has no pyright stubs; widen at the dynamic-import boundary.
    global _presidio_warned
    try:
        presidio_analyzer: Any = __import__("presidio_analyzer")
        presidio_anonymizer: Any = __import__("presidio_anonymizer")
    except ImportError:
        if not _presidio_warned:
            log.warning(
                "use_presidio=True but presidio is not installed; "
                "install `hfao[presidio]` to enable. Falling back to regex-only."
            )
            _presidio_warned = True
        return None
    return {
        "analyzer": presidio_analyzer.AnalyzerEngine(),
        "anonymizer": presidio_anonymizer.AnonymizerEngine(),
    }


__all__ = ["RedactionConfig", "Redactor"]
