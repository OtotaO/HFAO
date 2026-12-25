"""Ingest buffer implementations.

SPEC §7.1–§7.3. The ingest path decouples the HTTP handlers (writers) from
the storage flush loop (readers) with a bounded buffer:

- ``MemoryBuffer`` — a deque of serialized batches, used by the
  single-binary shape. Bounded by queued items (observations + scores);
  ``near_full()`` drives the HTTP 429.
- ``RedisBuffer`` — a Redis Streams backed buffer for the Docker/K8s shape,
  enabling horizontal scaling of ingest workers. Reads use a consumer
  group, with a unique consumer name per process, so multiple writers can
  drain the same stream without duplication.

Message log records (§16 Q-23) wait for their parent observation in a queue of
their own (in Redis: the ``hfao:messages`` stream) with a limit of its own, so
they never hold up spans: refusing the spans they wait for would keep it full.

Both buffers round-trip through msgspec msgpack for compactness. The DLQ
is part of the buffer so a failing writer can persist its batch without
waking a separate service.
"""

from __future__ import annotations

import logging
import os
import socket
import threading
import time
import uuid
import weakref
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager, suppress
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Protocol, cast, runtime_checkable

import msgspec

from hfao.ingest.messages import MessageEvent, StillHeld
from hfao.schema.events import Observation
from hfao.schema.scores import Score

log = logging.getLogger(__name__)

# §7.2: a drained batch holds at most 10,000 observations or 32 MiB
# serialized, whichever comes first.
_BATCH_MAX_SIZE = 10_000
_BATCH_MAX_BYTES = 32 * 1024 * 1024
_BACKPRESSURE_PCT = 0.8

# Redis: a pending entry owned by another consumer is reclaimed only after it
# has been idle this long. A live consumer resets the idle time of what it is
# working on, however long that takes (splitting a refused batch has no limit,
# §16 Q-55), so only a dead process's work ever gets this old.
_CLAIM_MIN_IDLE_MS = 5 * 60 * 1000
_CLAIM_INTERVAL_S = 30.0
_KEEP_INTERVAL_S = 60.0
_KEEP_IDS_PER_COMMAND = 1_000

# Redis may be silent rather than gone (§16 Q-58). Must be longer than any
# blocking read. A client that has seen a failure refuses requests at once until
# a command succeeds; the writer and the merger keep trying, each within the
# hold. After it a request tries for itself, should those two be busy.
_SOCKET_TIMEOUT_S = 5.0
_DOWN_HOLD_S = _SOCKET_TIMEOUT_S + 2.0

_DLQ_STREAM = "hfao:dlq"
# How often dead letters that could not be written to a file are tried again.
_DLQ_RETRY_S = 10.0
_MESSAGES_PER_TAKE = 10_000
# A message can be as large as a request body, so a count alone would not bound
# the memory of the queue, nor of the workers, who hold what they have taken.
# In Redis, the limits hold for all workers together, and there is one for spans
# too: "full" is the memory its stream takes there (§16 Q-61).
_SPANS_MAX_BYTES = 256 * 1024 * 1024
_MESSAGES_MAX_BYTES = 256 * 1024 * 1024
_MEASURE_INTERVAL_S = 1.0
_MESSAGE_OVERHEAD_BYTES = 500

# Workers sharing Redis merge messages into stored rows one group at a time.
# A worker extends the lock while it is at work, however long the storage backend
# takes; the lock outlives a dead worker by its lifetime.
_MESSAGE_STREAM = "hfao:messages"
_MERGE_LOCK_LIFETIME_S = 60.0
_MERGE_LOCK_WAIT_S = 30.0


class BufferUnavailableError(ConnectionError):
    """Redis does not answer. What was being added may or may not be stored."""


def _no_messages() -> list[MessageEvent]:
    return []


class _Batch(msgspec.Struct, frozen=True, kw_only=True):
    observations: list[Observation]
    scores: list[Score]
    # Only in dead letters; payloads written before Q-23 have no such field.
    messages: list[MessageEvent] = msgspec.field(default_factory=_no_messages)


_ENCODER = msgspec.msgpack.Encoder()
_DECODER = msgspec.msgpack.Decoder(_Batch)
_MESSAGE_DECODER = msgspec.msgpack.Decoder(MessageEvent)


def _encode_chunks(
    observations: list[Observation], scores: list[Score]
) -> list[tuple[bytes, int]]:
    """Encode a put() into payloads that each fit one §7.2 batch.

    Returns ``(payload, item_count)`` pairs. Each payload holds at most
    ``_BATCH_MAX_SIZE`` items (observations + scores) and, unless it is a
    single item, at most ``_BATCH_MAX_BYTES`` serialized, so no queued
    payload can exceed a drained batch's caps on its own. Order is kept.
    """
    out: list[tuple[bytes, int]] = []

    def emit(obs: list[Observation], scs: list[Score]) -> None:
        # Called with observations only or scores only.
        payload = _ENCODER.encode(_Batch(observations=obs, scores=scs))
        n = len(obs) + len(scs)
        if len(payload) > _BATCH_MAX_BYTES and n > 1:
            mo, ms = len(obs) // 2, len(scs) // 2
            emit(obs[:mo], scs[:ms])
            emit(obs[mo:], scs[ms:])
            return
        out.append((payload, n))

    for i in range(0, len(observations), _BATCH_MAX_SIZE):
        emit(observations[i : i + _BATCH_MAX_SIZE], [])
    for i in range(0, len(scores), _BATCH_MAX_SIZE):
        emit([], scores[i : i + _BATCH_MAX_SIZE])
    return out


@runtime_checkable
class IngestBuffer(Protocol):
    @property
    def durable(self) -> bool:
        """Whether the buffer is a server of its own, not this process.

        What is not acknowledged then outlives the process, and every call may
        wait for the network or raise :class:`BufferUnavailableError`.
        """
        ...

    def near_full(self) -> bool:
        """Whether the spans and scores waiting to be stored call for a 429."""
        ...

    def messages_near_full(self) -> bool:
        """The same for the messages waiting for their parent."""
        ...

    def merge_lock(self) -> AbstractContextManager[StillHeld]:
        """Held while rows with merged messages are read and rewritten.

        Shared by every process that uses this buffer. Raises an ``OSError``
        when it cannot be had. Yields a check to call before each write.
        """
        ...

    def put(self, observations: list[Observation], scores: list[Score]) -> None: ...

    def drain(self, timeout: float) -> tuple[list[Observation], list[Score]]: ...

    def commit(self) -> None:
        """Acknowledge the last drained batch once it is persisted or
        dead-lettered. Until then a durable buffer keeps it recoverable."""
        ...

    def put_messages(self, messages: list[MessageEvent]) -> None: ...

    def take_messages(self) -> list[tuple[object, MessageEvent]]:
        """Messages not handed out yet, each with its token; never blocks."""
        ...

    def ack_messages(self, tokens: list[object]) -> None:
        """Forget messages that were merged or dead-lettered."""
        ...

    def put_dlq(
        self,
        observations: Iterable[Observation],
        scores: Iterable[Score],
        messages: Iterable[MessageEvent] = (),
    ) -> None: ...

    def close(self) -> None:
        """Last chance to persist anything, after every writer has stopped."""
        ...

    @property
    def dlq_size(self) -> int: ...


class MemoryBuffer:
    """In-process FIFO buffer backed by ``queue.Queue``.

    With ``dlq_dir`` set, dead-lettered batches are written as msgpack files
    under that directory (§7.2 ``dead-letter/``) so they survive a restart. A
    batch that cannot be written is kept in memory and tried again. Without
    ``dlq_dir`` all of them stay in memory (used by tests).
    """

    durable = False

    def __init__(self, capacity: int = 100_000, *, dlq_dir: Path | None = None) -> None:
        # ``capacity`` counts queued items (observations + scores); the
        # 429 gate in ``near_full`` is what bounds memory (§7.3).
        self._capacity = capacity
        self._queue: deque[tuple[bytes, int]] = deque()
        self._queued_items = 0
        self._messages: list[MessageEvent] = []
        self._messages_held = 0  # taken, not acknowledged
        self._messages_bytes = 0  # waiting or held
        self._merge_lock = threading.Lock()
        self._cond = threading.Condition()
        self._dlq_lock = threading.Lock()
        self._dlq_dir = dlq_dir
        # Batches not in a file (yet), each with its number of rows.
        self._dlq_unwritten: deque[tuple[bytes, int]] = deque()
        self._dlq_retry_at = 0.0
        self._dlq_file_rows = 0

    def near_full(self) -> bool:
        with self._cond:
            queued = self._queued_items
        return queued / max(self._capacity, 1) >= _BACKPRESSURE_PCT

    def messages_near_full(self) -> bool:
        with self._cond:
            count = len(self._messages) + self._messages_held
            size = self._messages_bytes
        fill = max(count / max(self._capacity, 1), size / _MESSAGES_MAX_BYTES)
        return fill >= _BACKPRESSURE_PCT

    def merge_lock(self) -> AbstractContextManager[StillHeld]:
        return _held(self._merge_lock)

    def put(self, observations: list[Observation], scores: list[Score]) -> None:
        if not observations and not scores:
            return
        chunks = _encode_chunks(observations, scores)
        with self._cond:
            for payload, n in chunks:
                self._queue.append((payload, n))
                self._queued_items += n
            self._cond.notify_all()

    def drain(self, timeout: float) -> tuple[list[Observation], list[Score]]:
        """Return the next batch: ≤10,000 items and ≤32 MiB serialized (§7.2).

        The caps are checked before a payload is taken, so a payload that
        would overflow the batch stays queued for the next drain. The first
        payload is always taken so drain makes progress.
        """
        taken: list[bytes] = []
        with self._cond:
            if not self._queue and not self._cond.wait_for(
                lambda: bool(self._queue), timeout=timeout
            ):
                return [], []
            count = 0
            size = 0
            while self._queue:
                payload, n = self._queue[0]
                if taken and (
                    count + n > _BATCH_MAX_SIZE or size + len(payload) > _BATCH_MAX_BYTES
                ):
                    break
                self._queue.popleft()
                self._queued_items -= n
                taken.append(payload)
                count += n
                size += len(payload)
        obs: list[Observation] = []
        scs: list[Score] = []
        for payload in taken:
            b = _DECODER.decode(payload)
            obs.extend(b.observations)
            scs.extend(b.scores)
        return obs, scs

    def commit(self) -> None:
        """Try dead letters again that a full disk kept in memory.

        There is nothing to acknowledge: an in-process batch is lost with the
        process either way.
        """
        with self._dlq_lock:
            if self._dlq_unwritten and time.monotonic() >= self._dlq_retry_at:
                self._write_dlq()

    def put_messages(self, messages: list[MessageEvent]) -> None:
        with self._cond:
            self._messages.extend(messages)
            self._messages_bytes += sum(map(_message_size, messages))

    def take_messages(self) -> list[tuple[object, MessageEvent]]:
        with self._cond:
            taken, self._messages = self._messages, []
            self._messages_held += len(taken)
        return [(_message_size(m), m) for m in taken]

    def ack_messages(self, tokens: list[object]) -> None:
        with self._cond:
            self._messages_held -= len(tokens)
            self._messages_bytes -= sum(cast("list[int]", tokens))

    def put_dlq(
        self,
        observations: Iterable[Observation],
        scores: Iterable[Score],
        messages: Iterable[MessageEvent] = (),
    ) -> None:
        batch = _Batch(
            observations=list(observations), scores=list(scores), messages=list(messages)
        )
        rows = len(batch.observations) + len(batch.scores) + len(batch.messages)
        if not rows:
            return
        with self._dlq_lock:
            self._dlq_unwritten.append((_ENCODER.encode(batch), rows))
            self._write_dlq()

    def _write_dlq(self) -> None:
        """Write the dead letters still in memory (caller holds the lock)."""
        if self._dlq_dir is None:
            return
        while self._dlq_unwritten:
            payload, rows = self._dlq_unwritten[0]
            try:
                _write_dlq_file(self._dlq_dir, payload)
            except OSError as e:
                self._dlq_retry_at = time.monotonic() + _DLQ_RETRY_S
                log.error(
                    "cannot write %d dead-lettered row(s) under %s; they are lost if the "
                    "process ends before this succeeds: %s",
                    sum(n for _, n in self._dlq_unwritten),
                    self._dlq_dir,
                    e,
                )
                return
            self._dlq_unwritten.popleft()
            self._dlq_file_rows += rows

    def close(self) -> None:
        with self._dlq_lock:
            self._write_dlq()

    @property
    def dlq_size(self) -> int:
        with self._dlq_lock:
            return self._dlq_file_rows + sum(rows for _, rows in self._dlq_unwritten)


def _message_size(m: MessageEvent) -> int:
    return len(m.message) + _MESSAGE_OVERHEAD_BYTES


@contextmanager
def _held(lock: threading.Lock) -> Iterator[StillHeld]:
    with lock:
        yield lambda: None


def _write_dlq_file(dlq_dir: Path, payload: bytes) -> None:
    """Atomically write one dead-letter batch (same msgpack payload as Redis)."""
    dlq_dir.mkdir(parents=True, exist_ok=True)
    name = f"{time.time_ns()}-{uuid.uuid4().hex}.msgpack"
    tmp = dlq_dir / f".{name}.tmp"
    try:
        tmp.write_bytes(payload)
        os.replace(tmp, dlq_dir / name)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


class RedisBuffer:
    """Redis Streams backed buffer for the Docker/K8s shape.

    Uses ``XADD`` to enqueue msgpack-encoded batches and ``XREADGROUP`` to
    drain them with acknowledgement. A drained batch stays in this
    consumer's pending-entries list until :meth:`commit` (called by the
    writer after the batch is persisted or dead-lettered), so a writer that
    dies mid-flush does not lose it. The DLQ is a second Redis stream
    (``hfao:dlq``).

    Every instance gets a unique consumer name by default, so Granian
    workers and ingest replicas never share a pending-entries list: each
    entry is delivered to one consumer. Entries left pending by a consumer
    that died (including an uncommitted in-flight batch) are reclaimed with
    ``XAUTOCLAIM`` once idle for ``_CLAIM_MIN_IDLE_MS``. Until :meth:`close`, a
    thread keeps what this consumer is working on from getting that old.

    When Redis does not answer, every method raises
    :class:`BufferUnavailableError` (§16 Q-58). A command whose reply was lost
    may have been carried out: an addition is then stored twice once the client
    repeats it, and entries are read or removed again. All of that is harmless
    (§7.4). The merge lock is then free again after its lifetime.
    """

    durable = True

    def __init__(
        self,
        redis_url: str,
        *,
        stream: str = "hfao:ingest",
        dlq_stream: str = _DLQ_STREAM,
        message_stream: str = _MESSAGE_STREAM,
        group: str = "hfao-writers",
        consumer: str | None = None,
    ) -> None:
        self._client = _redis_client(redis_url)
        self._stream = stream
        self._dlq_stream = dlq_stream
        self._message_stream = message_stream
        self._group = group
        self._consumer = consumer or _unique_consumer_name()
        self._next_claim = 0.0
        self._next_message_claim = 0.0
        # Memory of each stream: as last measured, plus own additions since.
        self._stream_bytes: dict[str, int] = {}
        self._next_measure: dict[str, float] = {}
        self._inflight: list[bytes] = []
        self._taken: set[object] = set()
        self._reread_messages = False
        self._down_until = 0.0  # 0: the last command succeeded
        with suppress(BufferUnavailableError):  # else the first read creates them
            self._ensure_group(self._stream)
            self._ensure_group(self._message_stream)
        self._closed = threading.Event()
        # The thread must not keep a buffer alive, and with it the claim on its
        # entries, that was dropped without close().
        weakref.finalize(self, self._closed.set)
        threading.Thread(
            target=_keep_until_closed,
            args=(weakref.ref(self), self._closed),
            name="hfao-ingest-keep",
            daemon=True,
        ).start()

    def keep_taken(self) -> None:
        """Keep other workers from reclaiming what this one is working on."""
        try:
            self._keep(self._stream, self._inflight)
            self._keep(self._message_stream, list(self._taken))
        except BufferUnavailableError:
            pass  # reported already
        except Exception:  # noqa: BLE001 — must go on with the next round
            log.exception("cannot keep the entries being worked on; continuing")

    def _keep(self, stream: str, ids: Sequence[object]) -> None:
        """Reset the idle time of entries; skips those acknowledged meanwhile."""
        for start in range(0, len(ids), _KEEP_IDS_PER_COMMAND):
            part = ids[start : start + _KEEP_IDS_PER_COMMAND]
            with self._reaching_redis():
                self._client.xclaim(
                    stream, self._group, self._consumer, 0, part, justid=True
                )

    @contextmanager
    def _reaching_redis(self) -> Iterator[None]:
        import redis  # noqa: PLC0415

        unavailable: Any = (redis.ConnectionError, redis.TimeoutError)
        try:
            yield
        except unavailable as e:
            if not self._down_until:
                log.error("Redis does not answer; requests get 503 until it does: %s", e)
            self._down_until = time.monotonic() + _DOWN_HOLD_S
            raise BufferUnavailableError(f"Redis does not answer: {e}") from e
        if self._down_until:
            log.warning("Redis answers again")
            self._down_until = 0.0

    @contextmanager
    def _serving_request(self) -> Iterator[None]:
        """Like :meth:`_reaching_redis`, but fails at once while Redis is down."""
        if time.monotonic() < self._down_until:
            raise BufferUnavailableError("Redis does not answer")
        with self._reaching_redis():
            yield

    def _ensure_group(self, stream: str) -> None:
        # From the start: whatever a stream without a group holds was accepted
        # and never read (what was read and stored is deleted).
        with self._reaching_redis():
            try:
                self._client.xgroup_create(stream, self._group, id="0", mkstream=True)
            except Exception as e:  # noqa: BLE001
                if "BUSYGROUP" not in str(e):
                    raise

    def _group_command(self, stream: str, command: Callable[[], Any]) -> Any:
        """Run a command that needs the group, which a Redis restarted without
        its data no longer has (a later XADD recreates only the stream)."""
        with self._reaching_redis():
            try:
                return command()
            except Exception as e:  # noqa: BLE001
                if "NOGROUP" not in str(e):
                    raise
            log.warning("Redis has no consumer group for %s; creating it", stream)
            self._ensure_group(stream)
            return command()

    def near_full(self) -> bool:
        return self._near_limit(self._stream, _SPANS_MAX_BYTES)

    def messages_near_full(self) -> bool:
        return self._near_limit(self._message_stream, _MESSAGES_MAX_BYTES)

    def _near_limit(self, stream: str, max_bytes: int) -> bool:
        """Whether 80% of the limit is in use, by entries of any worker.

        That includes entries read but not acknowledged; acknowledged ones are
        deleted. Redis walks the whole stream to measure it (4 ms at the limit),
        so not for every request; what this process adds in between is counted.
        """
        with self._serving_request():
            now = time.monotonic()
            if now >= self._next_measure.get(stream, 0.0):
                size: Any = self._client.memory_usage(stream, samples=0)
                self._stream_bytes[stream] = int(size or 0)
                self._next_measure[stream] = now + _MEASURE_INTERVAL_S
        return self._stream_bytes.get(stream, 0) / max_bytes >= _BACKPRESSURE_PCT

    def _count_added(self, stream: str, payload: bytes) -> None:
        self._stream_bytes[stream] = self._stream_bytes.get(stream, 0) + len(payload)

    def merge_lock(self) -> AbstractContextManager[StillHeld]:
        return _redis_merge_lock(self._client, self._message_stream)

    def put(self, observations: list[Observation], scores: list[Score]) -> None:
        if not observations and not scores:
            return
        # No MAXLEN trim: trimming would silently evict unconsumed batches.
        # The 429 gate in near_full() bounds the stream.
        chunks = _encode_chunks(observations, scores)
        with self._serving_request():
            for payload, _n in chunks:
                self._count_added(self._stream, payload)
                self._client.xadd(self._stream, {"payload": payload})

    def _read_group(
        self, stream: str, start_id: bytes | str, *, count: int, block: int | None = None
    ) -> Any:
        return self._group_command(
            stream,
            lambda: self._client.xreadgroup(
                self._group, self._consumer, {stream: start_id}, count=count, block=block
            ),
        )

    def _read_one(
        self, start_id: bytes | str, block_ms: int | None
    ) -> tuple[bytes, Any] | None:
        resp = self._read_group(self._stream, start_id, count=1, block=block_ms)
        streams: list[Any] = list(resp or [])
        for stream_entry in streams:
            entries: list[Any] = list(stream_entry[1])
            for entry in entries:
                entry_id: bytes = entry[0]
                fields: Any = entry[1]
                return entry_id, fields
        return None

    def drain(self, timeout: float) -> tuple[list[Observation], list[Score]]:
        """Read one §7.2 batch (≤10,000 items, ≤32 MiB); :meth:`commit` acks it.

        Entries are read one at a time. An entry that would overflow the
        batch is left un-acked in this consumer's own pending list (the
        consumer name is unique per instance); every drain
        re-reads its own pending entries (id ``0``) before new ones (id
        ``>``), so nothing is skipped; a batch drained but never committed
        is therefore delivered again (at-least-once; re-writes are
        idempotent by ``event_version``, §7.4). Committed entries are
        XDEL'd so that the stream (and thus ``near_full``) holds the backlog.
        An entry that fails to decode is moved to the DLQ stream and acked.
        """
        self._maybe_reclaim()
        obs: list[Observation] = []
        scs: list[Score] = []
        ack_ids: list[bytes] = []
        count = 0
        size = 0
        pending_cursor: bytes | str | None = "0"
        while True:
            got: tuple[bytes, Any] | None
            if pending_cursor is not None:
                got = self._read_one(pending_cursor, None)
                if got is None:
                    pending_cursor = None
                    continue
                pending_cursor = got[0]
            else:
                # Far from the socket timeout, which would look like a failure.
                wait_s = min(timeout, _SOCKET_TIMEOUT_S / 2)
                block_ms = None if ack_ids else max(int(wait_s * 1000), 1)
                got = self._read_one(">", block_ms)
                if got is None:
                    break
            entry_id, fields = got
            field_map: Any = fields or {}
            raw: Any = field_map.get(b"payload") or field_map.get("payload")
            if not raw:
                ack_ids.append(entry_id)
                continue
            try:
                b = _DECODER.decode(raw)
            except (msgspec.DecodeError, msgspec.ValidationError) as e:
                # Undecodable (corrupt, or schema drift across a rolling
                # upgrade): park the raw payload in the DLQ and ack it so it
                # cannot block every later drain (§7.2).
                self._dead_letter_raw(self._stream, entry_id, raw, e)
                continue
            n = len(b.observations) + len(b.scores)
            if count and (
                count + n > _BATCH_MAX_SIZE or size + len(raw) > _BATCH_MAX_BYTES
            ):
                break  # stays pending for the next drain
            ack_ids.append(entry_id)
            obs.extend(b.observations)
            scs.extend(b.scores)
            count += n
            size += len(raw)
        self._inflight = ack_ids
        return obs, scs

    def commit(self) -> None:
        """Ack and delete the entries of the last drained batch."""
        ids, self._inflight = self._inflight, []
        # If this fails, the next drain delivers the entries again.
        self._remove(self._stream, ids)

    def _remove(self, stream: str, ids: Sequence[object]) -> None:
        """Acknowledge and delete entries: both or, if Redis fails, neither.

        Nothing would ever delete an entry that is acknowledged only.
        """
        if not ids:
            return
        pipe: Any = self._client.pipeline(transaction=True)
        pipe.xack(stream, self._group, *ids)
        pipe.xdel(stream, *ids)
        with self._reaching_redis():
            pipe.execute()

    def put_messages(self, messages: list[MessageEvent]) -> None:
        if not messages:
            return
        pipe: Any = self._client.pipeline(transaction=False)
        for m in messages:
            payload = _ENCODER.encode(m)
            self._count_added(self._message_stream, payload)
            pipe.xadd(self._message_stream, {"payload": payload})
        with self._serving_request():
            pipe.execute()

    def take_messages(self) -> list[tuple[object, MessageEvent]]:
        """New messages, plus those a dead consumer left pending.

        A taken message stays pending in the stream until it is acknowledged.
        """
        try:
            return self._take_messages()
        except BufferUnavailableError:
            # Redis may have handed out messages that never got here.
            self._reread_messages = True
            raise

    def _take_messages(self) -> list[tuple[object, MessageEvent]]:
        entries: dict[bytes, Any] = {}
        if self._reread_messages:
            last: bytes | str = "0"
            while page := self._read_messages(last):
                entries.update(page)
                last = page[-1][0]
        now = time.monotonic()
        if now >= self._next_message_claim:
            self._next_message_claim = now + _CLAIM_INTERVAL_S
            entries.update(self._reclaim(self._message_stream))
        entries.update(self._read_messages(">"))
        out: list[tuple[object, MessageEvent]] = []
        for entry_id, fields in entries.items():
            if entry_id in self._taken:
                continue
            field_map: Any = fields or {}
            raw: Any = field_map.get(b"payload") or b""
            try:
                out.append((entry_id, _MESSAGE_DECODER.decode(raw)))
            except (msgspec.DecodeError, msgspec.ValidationError) as e:
                self._dead_letter_raw(self._message_stream, entry_id, raw, e)
        self._taken.update(entry_id for entry_id, _ in out)
        self._reread_messages = False
        return out

    def _read_messages(self, start_id: bytes | str) -> list[tuple[bytes, Any]]:
        resp = self._read_group(self._message_stream, start_id, count=_MESSAGES_PER_TAKE)
        return [
            (entry[0], entry[1])
            for stream_entry in list(resp or [])
            for entry in stream_entry[1]
        ]

    def ack_messages(self, tokens: list[object]) -> None:
        self._taken.difference_update(tokens)
        try:
            self._remove(self._message_stream, tokens)
        except BufferUnavailableError:
            self._reread_messages = True  # they are merged already: acknowledge again
            raise

    def _dead_letter_raw(self, stream: str, entry_id: bytes, raw: Any, err: Exception) -> None:
        log.error(
            "undecodable ingest entry %r moved to %s: %s",
            entry_id,
            self._dlq_stream,
            err,
        )
        with self._reaching_redis():
            self._client.xadd(
                self._dlq_stream,
                {"payload": raw, "error": str(err)[:1024], "source_id": entry_id},
            )
        self._remove(stream, [entry_id])

    def _maybe_reclaim(self) -> None:
        """Claim entries a dead consumer left pending.

        Runs at most every ``_CLAIM_INTERVAL_S``. Claimed entries join this
        consumer's pending list, which drain() reads first. Dead consumer
        names are left in the group: deleting one could race a live
        consumer's read and drop its pending entries.
        """
        now = time.monotonic()
        if now < self._next_claim:
            return
        self._next_claim = now + _CLAIM_INTERVAL_S
        self._reclaim(self._stream)

    def _reclaim(self, stream: str) -> list[tuple[bytes, Any]]:
        """Take over ``stream`` entries idle for too long, and return them."""
        claimed: list[tuple[bytes, Any]] = []
        start_cursor: Any = "0-0"
        cursor: Any = start_cursor

        def claim() -> Any:
            return self._client.xautoclaim(
                stream,
                self._group,
                self._consumer,
                _CLAIM_MIN_IDLE_MS,
                start_id=cursor,
                count=100,
                justid=False,
            )

        while True:
            resp = self._group_command(stream, claim)
            # [next_cursor, claimed_entries, deleted_ids]
            parts: list[Any] = list(resp or [])
            if not parts:
                break
            cursor = parts[0]
            claimed.extend((entry[0], entry[1]) for entry in parts[1])
            if cursor in (b"0-0", "0-0") or cursor == start_cursor:
                break
        return claimed

    def put_dlq(
        self,
        observations: Iterable[Observation],
        scores: Iterable[Score],
        messages: Iterable[MessageEvent] = (),
    ) -> None:
        obs_list = list(observations)
        scs_list = list(scores)
        msg_list = list(messages)
        if not obs_list and not scs_list and not msg_list:
            return
        payload = _ENCODER.encode(
            _Batch(observations=obs_list, scores=scs_list, messages=msg_list)
        )
        with self._reaching_redis():
            self._client.xadd(self._dlq_stream, {"payload": payload})

    def close(self) -> None:
        """Leave what is not acknowledged to the other workers."""
        self._closed.set()

    @property
    def dlq_size(self) -> int:
        depth: Any = self._client.xlen(self._dlq_stream)
        try:
            return int(depth)
        except (TypeError, ValueError):
            return 0


def _keep_until_closed(
    buffer: weakref.ReferenceType[RedisBuffer], closed: threading.Event
) -> None:
    while not closed.wait(_KEEP_INTERVAL_S):
        if (b := buffer()) is None:
            return
        b.keep_taken()
        del b  # else it stays alive during the wait


def _redis_client(redis_url: str) -> Any:
    """A client that gives up on a Redis that does not answer (§16 Q-58).

    It repeats a command once, at once, when the connection is gone: Redis may
    have restarted since the last one. It does not wait a second time.
    """
    import redis  # noqa: PLC0415
    from redis.backoff import NoBackoff  # noqa: PLC0415
    from redis.retry import Retry  # noqa: PLC0415

    redis_any: Any = redis
    lost: Any = redis.ConnectionError
    return redis_any.Redis.from_url(
        redis_url,
        decode_responses=False,
        socket_timeout=_SOCKET_TIMEOUT_S,
        socket_connect_timeout=_SOCKET_TIMEOUT_S,
        retry=Retry(NoBackoff(), 1, (lost,)),
        retry_on_error=[lost],
    )


@contextmanager
def _redis_merge_lock(client: Any, stream: str) -> Iterator[StillHeld]:
    import redis  # noqa: PLC0415

    errors: Any = redis.RedisError
    lock: Any = client.lock(
        f"{stream}:lock",
        timeout=_MERGE_LOCK_LIFETIME_S,
        blocking_timeout=_MERGE_LOCK_WAIT_S,
        sleep=0.01,
        thread_local=False,  # it is extended from a thread of its own
    )
    try:
        acquired = lock.acquire()
    except errors as e:
        raise BufferUnavailableError(f"cannot take the message merge lock: {e}") from e
    if not acquired:
        raise TimeoutError("the message merge lock is taken")

    def still_held() -> None:
        try:
            lock.reacquire()
        except errors as e:
            raise ConnectionError(f"message merge lock lost: {e}") from e

    done = threading.Event()

    def extend() -> None:
        while not done.wait(_MERGE_LOCK_LIFETIME_S / 4):
            with suppress(ConnectionError):  # the check before the write reports it
                still_held()

    threading.Thread(target=extend, name="hfao-merge-lock", daemon=True).start()
    try:
        yield still_held
    finally:
        done.set()
        try:
            lock.release()
        except errors as e:
            log.warning("message merge lock lost before its release: %s", e)


@contextmanager
def redis_merge_lock(redis_url: str, *, stream: str = _MESSAGE_STREAM) -> Iterator[StillHeld]:
    """:meth:`IngestBuffer.merge_lock` of the workers behind ``redis_url``."""
    client = _redis_client(redis_url)
    try:
        with _redis_merge_lock(client, stream) as still_held:
            yield still_held
    finally:
        client.close()


# ---- dead-letter replay (§16 Q-44) ----


@dataclass(frozen=True)
class DeadLetter:
    """One dead-lettered batch, in a file or in the Redis stream."""

    name: str
    payload: bytes
    remove: Callable[[], object]
    add: Callable[[bytes], object]
    """Park another batch in the same place."""


def file_dead_letters(dlq_dir: Path) -> Iterator[DeadLetter]:
    """The batches in the ``dead-letter/`` directory, oldest first.

    Another replay may be at work too; a batch it has removed is skipped.
    """
    for path in sorted(dlq_dir.glob("*.msgpack")):
        try:
            payload = path.read_bytes()
        except FileNotFoundError:
            continue
        yield DeadLetter(
            name=str(path),
            payload=payload,
            remove=partial(path.unlink, missing_ok=True),
            add=lambda payload: _write_dlq_file(dlq_dir, payload),
        )


def redis_dead_letters(redis_url: str, *, stream: str = _DLQ_STREAM) -> Iterator[DeadLetter]:
    """The batches now in the Redis dead-letter stream, oldest first."""
    client = _redis_client(redis_url)
    try:
        # Up to the newest entry only: replay adds entries of its own.
        newest: list[Any] = client.xrevrange(stream, count=1)
        cursor = "-"
        while newest:
            # One at a time: an entry can hold a whole 32 MiB batch.
            entries: list[Any] = client.xrange(stream, min=cursor, max=newest[0][0], count=1)
            if not entries:
                return
            entry_id: bytes = entries[0][0]
            yield DeadLetter(
                name=f"{stream} {entry_id.decode()}",
                payload=entries[0][1].get(b"payload") or b"",
                remove=lambda entry_id=entry_id: client.xdel(stream, entry_id),
                add=lambda payload: client.xadd(stream, {"payload": payload}),
            )
            cursor = f"({entry_id.decode()}"
    finally:
        client.close()


Rows = tuple[list[Observation], list[Score], list[MessageEvent]]


def replay_dead_letter(letter: DeadLetter, store: Callable[[Rows], Rows]) -> tuple[int, int]:
    """Store a dead letter again; returns the rows ``(stored, still failing)``.

    ``store`` returns the rows it could not store. The batch is removed only
    once every other row is stored and those are parked in a batch of their
    own: a crash in between repeats rows, which is harmless (§7.4), and loses
    none. Raises ``ValueError`` when the payload cannot be decoded.
    """
    try:
        batch = _DECODER.decode(letter.payload)
    except (msgspec.DecodeError, msgspec.ValidationError) as decode_err:
        try:
            message = _MESSAGE_DECODER.decode(letter.payload)
        except (msgspec.DecodeError, msgspec.ValidationError):
            raise ValueError(f"undecodable dead letter {letter.name}: {decode_err}") from None
        batch = _Batch(observations=[], scores=[], messages=[message])
    total = len(batch.observations) + len(batch.scores) + len(batch.messages)
    observations, scores, messages = store((batch.observations, batch.scores, batch.messages))
    left = len(observations) + len(scores) + len(messages)
    if left and left == total:
        return 0, left
    if left:
        letter.add(
            _ENCODER.encode(_Batch(observations=observations, scores=scores, messages=messages))
        )
    letter.remove()
    return total - left, left


def _unique_consumer_name() -> str:
    """Per-process consumer name: no two workers/replicas share a PEL."""
    return f"writer-{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:8]}"


def make_buffer(
    redis_url: str | None,
    *,
    capacity: int = 100_000,
    dlq_dir: Path | None = None,
) -> IngestBuffer:
    """Factory: prefer Redis when a URL is configured, else in-process memory.

    ``dlq_dir`` is the single-binary ``dead-letter/`` directory (§7.2); the
    Redis buffer dead-letters to the ``hfao:dlq`` stream instead.
    """
    if redis_url:
        return RedisBuffer(redis_url)
    return MemoryBuffer(capacity=capacity, dlq_dir=dlq_dir)


__all__ = [
    "BufferUnavailableError",
    "DeadLetter",
    "IngestBuffer",
    "MemoryBuffer",
    "RedisBuffer",
    "Rows",
    "file_dead_letters",
    "make_buffer",
    "redis_dead_letters",
    "redis_merge_lock",
    "replay_dead_letter",
]
