"""Merging ``gen_ai`` message log records into their parent observation.

SPEC §5.1, §16 Q-23. ``gen_ai.user.message`` / ``gen_ai.tool.message`` records
become the parent's ``input``, ``gen_ai.assistant.message`` / ``gen_ai.choice``
its ``output``. Records and spans arrive in separate requests, in any order and
possibly in different processes, so :class:`MessageMerger` works on stored rows:
it reads the parent, adds the messages the row lacks and writes it back. A
message is finished only when a later read finds it in the stored row; until
then the merge is repeated, which also repairs a lost race against another
worker or a newer copy of the span.

The merged body is a JSON list of messages. Each one names the log event it came
from (``event_name``, ``timestamp``), which tells a body built here, which may be
extended, from one the span itself carried, which always wins.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Literal, cast

import msgspec

from hfao.ingest.body_offload import BodyOffloader
from hfao.ingest.flush import is_connection_error, store_rows
from hfao.ingest.normalize import rewrite_version
from hfao.schema.events import Observation
from hfao.storage import StorageBackend

if TYPE_CHECKING:
    from hfao.ingest.buffer import IngestBuffer

log = logging.getLogger(__name__)

# Wait before each repeated attempt: about four minutes in all, so that a
# message logged when a long model call starts still finds the span that is
# exported when it ends. Must stay below the buffer's reclaim time (5 min).
_RETRY_DELAYS_S = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0)
_POLL_S = 0.5

_INPUT_EVENTS = {"gen_ai.user.message": "user", "gen_ai.tool.message": "tool"}
_OUTPUT_EVENTS = {"gen_ai.assistant.message": "assistant", "gen_ai.choice": "assistant"}
MESSAGE_EVENTS = frozenset((*_INPUT_EVENTS, *_OUTPUT_EVENTS))

# "stored": the row already holds the message. "written": the row was just
# rewritten with it. "failed": no parent yet, or storage refused.
MergeResult = Literal["stored", "written", "failed"]


class MessageEvent(msgspec.Struct, frozen=True, kw_only=True):
    """One redacted message record waiting for its parent observation."""

    project_id: str
    trace_id: str
    observation_id: str
    name: str
    timestamp: datetime
    message: str  # JSON object


def message_body(name: str, attributes: dict[str, Any]) -> str:
    """The message of a log record as a JSON object with a ``role``.

    The record's body holds it (a map, or plain text); emitters without a body
    put the fields in the record's attributes. A ``gen_ai.choice`` nests the
    message beside ``index`` and ``finish_reason``; it is flattened.
    """
    raw = attributes.get("body")
    fields: dict[str, Any]
    if isinstance(raw, dict):
        fields = dict(cast("dict[str, Any]", raw))
        nested = fields.get("message")
        if name == "gen_ai.choice" and isinstance(nested, dict):
            del fields["message"]
            fields = {**cast("dict[str, Any]", nested), **fields}
    elif raw is not None:
        fields = {"content": raw}
    else:
        fields = {
            k: v
            for k, v in attributes.items()
            if not k.startswith(("gen_ai.", "hfao.", "event."))
        }
    role = (_INPUT_EVENTS | _OUTPUT_EVENTS)[name]
    return json.dumps({"role": role, **fields}, ensure_ascii=False)


def merge_events(
    obs: Observation, events: list[MessageEvent], offloader: BodyOffloader
) -> Observation | None:
    """``obs`` with ``events`` added, or ``None`` when there is nothing to add."""
    new_input = _merge_body(
        obs.input, obs.input_ref, [e for e in events if e.name in _INPUT_EVENTS], offloader
    )
    new_output = _merge_body(
        obs.output, obs.output_ref, [e for e in events if e.name in _OUTPUT_EVENTS], offloader
    )
    if new_input is None and new_output is None:
        return None
    return offloader.offload(
        msgspec.structs.replace(
            obs,
            input=obs.input if new_input is None else new_input,
            input_ref=obs.input_ref if new_input is None else None,
            output=obs.output if new_output is None else new_output,
            output_ref=obs.output_ref if new_output is None else None,
            # Drivers return naive UTC; the start time is part of the
            # ClickHouse sorting key, so it must go back unchanged.
            start_time=_utc(obs.start_time),
            end_time=_utc(obs.end_time) if obs.end_time is not None else None,
            event_version=rewrite_version(obs.event_version),
            ingested_at=datetime.now(timezone.utc),
        )
    )


def store_messages(
    backend: StorageBackend, offloader: BodyOffloader, events: list[MessageEvent]
) -> list[MergeResult]:
    """One merge attempt; the result for each event, in order. Never raises."""
    results: list[MergeResult] = ["failed"] * len(events)
    traces: dict[tuple[str, str], dict[str, list[int]]] = {}
    for i, e in enumerate(events):
        by_parent = traces.setdefault((e.project_id, e.trace_id), {})
        by_parent.setdefault(e.observation_id, []).append(i)

    rewritten: list[Observation] = []
    members: list[list[int]] = []
    for (project_id, trace_id), by_parent in traces.items():
        try:
            stored = {o.observation_id: o for o in backend.get_trace(project_id, trace_id)}
        except Exception as e:  # noqa: BLE001 — drivers raise anything
            log.warning("cannot read trace %s to merge its messages: %s", trace_id, e)
            if is_connection_error(e):
                break
            continue
        for observation_id, idxs in by_parent.items():
            parent = stored.get(observation_id)
            if parent is None:
                continue
            try:
                merged = merge_events(parent, [events[i] for i in idxs], offloader)
            except Exception:  # noqa: BLE001 — one bad body must not stop the rest
                log.exception("cannot merge messages into observation %s", observation_id)
                continue
            if merged is None:
                for i in idxs:
                    results[i] = "stored"
            else:
                rewritten.append(merged)
                members.append(idxs)

    refused = {id(o) for o in store_rows(backend.write_events, rewritten)}
    for obs, idxs in zip(rewritten, members, strict=True):
        if id(obs) not in refused:
            for i in idxs:
                results[i] = "written"
    return results


class _Held:
    """A message taken from the buffer and not acknowledged yet."""

    __slots__ = ("attempts", "due", "event", "token")

    def __init__(self, token: object, event: MessageEvent) -> None:
        self.token = token
        self.event = event
        self.attempts = 0
        self.due = 0.0


class MessageMerger:
    """Background thread that merges buffered messages into stored rows."""

    def __init__(
        self, backend: StorageBackend, buffer: IngestBuffer, offloader: BodyOffloader
    ) -> None:
        self._backend = backend
        self._buffer = buffer
        self._offloader = offloader
        self._held: list[_Held] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="hfao-ingest-messages", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self, timeout: float = 15.0) -> None:
        """Make a last attempt at everything held, then stop.

        Call it after the span writer has stopped, so parents are stored.
        """
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def _run(self) -> None:
        while not self._stop.wait(_POLL_S):
            self._guarded_pass(final=False)
        self._guarded_pass(final=True)

    def _guarded_pass(self, *, final: bool) -> None:
        try:
            self._pass(final=final)
        except Exception:  # noqa: BLE001 — the merger must never die
            log.exception("message merge pass failed; continuing")

    def _pass(self, *, final: bool) -> None:
        self._held.extend(_Held(token, e) for token, e in self._buffer.take_messages())
        now = time.monotonic()
        due = [h for h in self._held if final or h.due <= now]
        if not due:
            return
        results = store_messages(self._backend, self._offloader, [h.event for h in due])
        finished: list[_Held] = []
        dead: list[_Held] = []
        for h, result in zip(due, results, strict=True):
            last = final or h.attempts >= len(_RETRY_DELAYS_S)
            if result == "stored" or (last and result == "written"):
                finished.append(h)
            elif not last:
                h.due = now + _RETRY_DELAYS_S[h.attempts]
                h.attempts += 1
            elif not (final and self._buffer.durable):  # else another worker resumes
                dead.append(h)
        if dead:
            log.error("no parent observation for %d message(s); sending to DLQ", len(dead))
            self._buffer.put_dlq([], [], [h.event for h in dead])
        done = {id(h) for h in (*finished, *dead)}
        self._held = [h for h in self._held if id(h) not in done]
        self._buffer.ack_messages([h.token for h in (*finished, *dead)])


# ---- internals ----


def _utc(ts: datetime) -> datetime:
    return ts if ts.tzinfo is not None else ts.replace(tzinfo=timezone.utc)


def _merge_body(
    text: str | None, ref: str | None, events: list[MessageEvent], offloader: BodyOffloader
) -> str | None:
    """The body with ``events`` added, or ``None`` to leave it as it is."""
    if not events:
        return None
    if not text and ref:
        text = offloader.load(ref)
    messages: list[dict[str, Any]] = []
    if text:
        merged_before = _parse_merged(text)
        if merged_before is None:
            return None  # the span carried this body: it takes precedence (Q-23)
        messages = merged_before
    seen = {_identity(m) for m in messages}
    added = False
    for e in events:
        m = _as_message(e)
        if _identity(m) not in seen:
            seen.add(_identity(m))
            messages.append(m)
            added = True
    if not added:
        return None
    return json.dumps(
        sorted(messages, key=lambda m: str(m["timestamp"])), ensure_ascii=False
    )


def _as_message(e: MessageEvent) -> dict[str, Any]:
    fields: dict[str, Any]
    try:
        fields = json.loads(e.message)
    except ValueError:  # redaction can leave text that is no longer JSON
        fields = {"content": e.message}
    return {
        **fields,
        "event_name": e.name,
        "timestamp": _utc(e.timestamp).isoformat(timespec="microseconds"),
    }


def _parse_merged(text: str) -> list[dict[str, Any]] | None:
    """The messages of a body written by :func:`_merge_body`, else ``None``."""
    try:
        doc: Any = json.loads(text)
    except (ValueError, RecursionError):
        return None
    if not isinstance(doc, list) or not doc:
        return None
    messages: list[dict[str, Any]] = []
    for m in cast("list[Any]", doc):
        if not isinstance(m, dict):
            return None
        message = cast("dict[str, Any]", m)
        if message.get("event_name") not in MESSAGE_EVENTS or "timestamp" not in message:
            return None
        messages.append(message)
    return messages


def _identity(message: dict[str, Any]) -> str:
    return json.dumps(message, sort_keys=True)


__all__ = [
    "MESSAGE_EVENTS",
    "MessageEvent",
    "MessageMerger",
    "merge_events",
    "message_body",
    "store_messages",
]
