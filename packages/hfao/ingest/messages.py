"""Merging ``gen_ai`` message log records into their parent observation.

SPEC §5.1, §16 Q-23 and Q-56. ``gen_ai.system.message``, ``gen_ai.user.message``
and ``gen_ai.tool.message`` records become the parent's ``input``,
``gen_ai.assistant.message`` / ``gen_ai.choice`` its ``output``. Records and
spans arrive in separate requests, in any order and possibly in different
processes, so :class:`MessageMerger` works on stored rows: it reads the parent,
adds the messages the row lacks and writes it back, under a lock that all
workers share. A message is finished only when a later read finds it in the
stored row; until then the merge is repeated. A newer copy of the span that
arrives afterwards takes the merged messages over (:func:`write_observations`).

The merged body is a JSON list of messages, by time but system messages first.
Each one names the log event it came from (``event_name``, ``timestamp``), which
tells a body built here, which may be extended, from one the span itself
carried, which always wins.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Literal, cast

import msgspec
import zstandard

from hfao.ingest.body_offload import BodyOffloader, read_body
from hfao.ingest.flush import store_rows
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

# Messages merged by one read and one write. A group also bounds how long the
# merge lock is held and how much of a backlog a shutdown can interrupt.
MERGE_GROUP = 2_000
_SPLIT_TIME_S = 5.0
# As much as one batch (§7.2). Redis refuses values above 512 MB.
_DEAD_LETTER_MAX_MESSAGES = 10_000
_DEAD_LETTER_MAX_BYTES = 32 * 1024 * 1024

_SYSTEM_EVENT = "gen_ai.system.message"
_INPUT_EVENTS = {
    _SYSTEM_EVENT: "system",
    "gen_ai.user.message": "user",
    "gen_ai.tool.message": "tool",
}
_OUTPUT_EVENTS = {"gen_ai.assistant.message": "assistant", "gen_ai.choice": "assistant"}
MESSAGE_EVENTS = frozenset((*_INPUT_EVENTS, *_OUTPUT_EVENTS))

# "stored": the row already holds the message. "written": the row was just
# rewritten with it. "failed": no parent yet, or storage refused.
MergeResult = Literal["stored", "written", "failed"]


# Raises a ``ConnectionError`` when the lock was lost, which can happen to a
# process that hangs. Called before every write that the lock protects.
StillHeld = Callable[[], None]
MergeLock = Callable[[], AbstractContextManager[StillHeld]]


@contextmanager
def no_lock() -> Iterator[StillHeld]:
    """The :data:`MergeLock` of a process that is the only one to merge."""
    yield lambda: None


class _NewerCopyPendingError(Exception):
    """The body store already holds the body of a span copy not stored yet."""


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
    obs: Observation,
    events: list[MessageEvent],
    offloader: BodyOffloader,
    still_held: StillHeld = lambda: None,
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

    def may_replace(stored: str | None) -> None:
        # Bodies are offloaded when a span is received, under a key that all
        # copies of the span share (§6.6), so a body the span itself carried may
        # belong to a copy still in the buffer. It takes precedence once stored.
        still_held()
        if stored is not None and _parse_merged(stored) is None:
            raise _NewerCopyPendingError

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
        ),
        may_replace=may_replace,
    )


def store_messages(
    backend: StorageBackend,
    offloader: BodyOffloader,
    events: list[MessageEvent],
    merge_lock: MergeLock = no_lock,
) -> list[MergeResult]:
    """One merge attempt; the result for each event, in order. Never raises.

    Pass no more than about :data:`MERGE_GROUP` events at a time.
    """
    results: list[MergeResult] = ["failed"] * len(events)
    by_parent: dict[tuple[str, str, str], list[int]] = {}
    for i, e in enumerate(events):
        by_parent.setdefault(_parent_key(e), []).append(i)
    try:
        with merge_lock() as still_held:
            _merge_group(backend, offloader, events, by_parent, results, still_held)
    except Exception as e:  # noqa: BLE001 — drivers raise anything
        log.warning("cannot merge %d message(s) now: %s", len(events), e)
    return results


def _merge_group(
    backend: StorageBackend,
    offloader: BodyOffloader,
    events: list[MessageEvent],
    by_parent: dict[tuple[str, str, str], list[int]],
    results: list[MergeResult],
    still_held: StillHeld,
) -> None:
    rewritten: list[Observation] = []
    members: list[list[int]] = []
    for parent in backend.get_observations(by_parent.keys()):
        idxs = by_parent[_key(parent)]
        try:
            merged = merge_events(parent, [events[i] for i in idxs], offloader, still_held)
        except _NewerCopyPendingError:
            continue
        except ConnectionError:  # the lock is lost
            raise
        except Exception:  # noqa: BLE001 — one bad body must not stop the rest
            log.exception("cannot merge messages into observation %s", parent.observation_id)
            continue
        if merged is None:
            for i in idxs:
                results[i] = "stored"
        else:
            rewritten.append(merged)
            members.append(idxs)

    def write(rows: list[Observation]) -> None:
        still_held()
        backend.write_events(rows)

    deadline = time.monotonic() + _SPLIT_TIME_S
    refused = {id(o) for o in store_rows(write, rewritten, deadline=lambda: deadline)}
    for obs, idxs in zip(rewritten, members, strict=True):
        if id(obs) not in refused:
            for i in idxs:
                results[i] = "written"


def write_observations(
    backend: StorageBackend, merge_lock: MergeLock, observations: list[Observation]
) -> None:
    """Store span copies as received, keeping the messages merged into older ones.

    A client that sends a span again does not send its messages again, and the
    copy hides the row that has them. Copies of stored spans are written under
    the merge lock, so that no merge gets between the lookup and the write.
    """
    bare = [o for o in observations if not _has(o, "input") or not _has(o, "output")]
    known = {_key(o) for o in _lookup(backend, bare)}
    again = [o for o in observations if _key(o) in known]
    fresh = [o for o in observations if _key(o) not in known] if again else observations
    if fresh:
        backend.write_events(fresh)
    if not again:
        return
    with merge_lock() as still_held:
        stored: dict[tuple[str, str, str], list[Observation]] = {}
        for row in _lookup(backend, again):
            stored.setdefault(_key(row), []).append(row)
        rows = [_with_messages_of(o, stored.get(_key(o), [])) for o in again]
        still_held()
        backend.write_events(rows)


def _lookup(backend: StorageBackend, observations: list[Observation]) -> list[Observation]:
    if not observations:
        return []
    return backend.get_observations(
        {_key(o) for o in observations}, started={_utc(o.start_time) for o in observations}
    )


def _with_messages_of(obs: Observation, stored: list[Observation]) -> Observation:
    # ClickHouse keeps one row per hour in which copies of the span started.
    # An equal version is this copy itself, delivered again after it was stored.
    older = [o for o in stored if o.event_version <= obs.event_version]
    if not older:
        return obs
    latest = max(older, key=lambda o: o.event_version)
    kept: dict[str, Any] = {}
    for field in ("input", "output"):
        if _has(obs, field):
            continue
        text, ref = getattr(latest, field), getattr(latest, f"{field}_ref")
        try:
            body = text or (read_body(ref) if ref else "")
        except (OSError, ValueError, zstandard.ZstdError) as e:
            log.warning("cannot read %s to keep its messages: %s", ref, e)
            continue
        if _parse_merged(body) is not None:
            kept.update({field: text, f"{field}_ref": ref})
    return msgspec.structs.replace(obs, **kept) if kept else obs


def _has(obs: Observation, field: str) -> bool:
    return bool(getattr(obs, field) or getattr(obs, f"{field}_ref"))


def _key(obs: Observation) -> tuple[str, str, str]:
    return obs.project_id, obs.trace_id, obs.observation_id


def _parent_key(e: MessageEvent) -> tuple[str, str, str]:
    return e.project_id, e.trace_id, e.observation_id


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
        self._deadline = math.inf  # of the last attempt, set by stop()
        self._abandoned = False
        self._thread = threading.Thread(target=self._run, name="hfao-ingest-messages", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self, timeout: float = 15.0) -> None:
        """Make a last attempt at everything held, then stop.

        Call it after the span writer has stopped, so parents are stored. What
        two thirds of ``timeout`` do not suffice for is dead-lettered, unless
        the buffer keeps it for another worker. So is everything held when the
        thread is stuck in the backend beyond ``timeout``.
        """
        self._deadline = time.monotonic() + timeout * 2 / 3
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)
        if self._thread.is_alive() and not self._buffer.durable:
            self._abandoned = True
            waiting = [h.event for h in self._held]
            waiting += [e for _, e in self._buffer.take_messages()]
            log.error(
                "the storage backend does not answer; sending %d message(s) to DLQ", len(waiting)
            )
            self._buffer.put_dlq([], [], waiting)

    def _run(self) -> None:
        while not self._stop.wait(_POLL_S):
            self._guarded_pass(final=False)
        self._guarded_pass(final=True)

    def _guarded_pass(self, *, final: bool) -> None:
        try:
            self._pass(final=final)
        except ConnectionError as e:  # Redis; the buffer keeps what is not acknowledged
            log.debug("message merge pass cut short: %s", e)
        except Exception:  # noqa: BLE001 — the merger must never die
            log.exception("message merge pass failed; continuing")

    def _pass(self, *, final: bool) -> None:
        self._held.extend(_Held(token, e) for token, e in self._buffer.take_messages())
        now = time.monotonic()
        due = [h for h in self._held if final or h.due <= now]
        # Messages of one span together, so that they share a rewrite.
        due.sort(key=lambda h: _parent_key(h.event))
        done: set[int] = set()
        try:
            for start in range(0, len(due), MERGE_GROUP):
                if not final and self._stop.is_set():
                    return  # the final pass has a deadline and takes over
                group = due[start : start + MERGE_GROUP]
                if final and time.monotonic() >= self._deadline:
                    self._give_up(due[start:], done)
                    return
                self._merge(group, done, final=final)
        finally:
            self._held = [h for h in self._held if id(h) not in done]

    def _merge(self, group: list[_Held], done: set[int], *, final: bool) -> None:
        results = store_messages(
            self._backend, self._offloader, [h.event for h in group], self._buffer.merge_lock
        )
        now = time.monotonic()
        finished: list[_Held] = []
        dead: list[_Held] = []
        for h, result in zip(group, results, strict=True):
            last = final or h.attempts >= len(_RETRY_DELAYS_S)
            if result == "stored" or (last and result == "written"):
                finished.append(h)
            elif not last:
                h.due = now + _RETRY_DELAYS_S[h.attempts]
                h.attempts += 1
            elif not (final and self._buffer.durable):  # else another worker resumes
                dead.append(h)
        self._finish(finished, done)
        if dead:
            log.error("cannot merge %d message(s) into a stored span; sending to DLQ", len(dead))
            self._dead_letter(dead, done)

    def _give_up(self, rest: list[_Held], done: set[int]) -> None:
        """Out of time while stopping."""
        if self._buffer.durable:
            log.info("leaving %d message(s) to the other workers", len(rest))
            return
        log.error("no time left to merge %d message(s); sending to DLQ", len(rest))
        self._dead_letter(rest, done)

    def _dead_letter(self, dead: list[_Held], done: set[int]) -> None:
        part: list[_Held] = []
        size = 0
        for h in dead:
            n = len(h.event.message.encode())
            if part and (
                len(part) >= _DEAD_LETTER_MAX_MESSAGES or size + n > _DEAD_LETTER_MAX_BYTES
            ):
                self._park(part, done)
                part, size = [], 0
            part.append(h)
            size += n
        self._park(part, done)

    def _park(self, part: list[_Held], done: set[int]) -> None:
        if not self._abandoned:  # else stop() has parked it
            self._buffer.put_dlq([], [], [h.event for h in part])
        self._finish(part, done)

    def _finish(self, held: list[_Held], done: set[int]) -> None:
        done.update(id(h) for h in held)
        self._buffer.ack_messages([h.token for h in held])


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
    messages.sort(key=lambda m: (m["event_name"] != _SYSTEM_EVENT, str(m["timestamp"])))
    return json.dumps(messages, ensure_ascii=False)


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
    "MERGE_GROUP",
    "MESSAGE_EVENTS",
    "MergeLock",
    "MessageEvent",
    "MessageMerger",
    "StillHeld",
    "merge_events",
    "message_body",
    "no_lock",
    "store_messages",
    "write_observations",
]
