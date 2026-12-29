"""HFAO ingest server.

SPEC §7. ASGI app fronted by Granian in production exposing:

- ``POST /v1/traces`` — OTLP/HTTP protobuf or JSON (§5.1)
- ``POST /v1/logs`` — OTLP logs; ``gen_ai.*`` events merge into parent spans
- ``GET /health`` — liveness
- ``GET /metrics`` — Prometheus counters (§7.3)

Both OTLP endpoints require an API key once one has been issued (§16 Q-22,
:mod:`hfao.ingest.auth`).

A background ``IngestWriter`` drains the configured ``IngestBuffer`` in
batches and writes to the storage backend. Backpressure on 80% buffer
fill returns 429 with ``Retry-After: 1`` (§7.3), a Redis that does not
answer 503 with the same header (§16 Q-58). The buffer is selected
via ``hfao.ingest.buffer.make_buffer`` (memory or Redis) from the
configured ``HFAO_REDIS_URL``.
"""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import gc
import logging
import math
import os
import threading
import time
import zlib
from collections.abc import AsyncIterator, Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, TypeVar

from google.protobuf.json_format import MessageToJson
from google.protobuf.message import Message
from opentelemetry.proto.collector.logs.v1 import logs_service_pb2
from opentelemetry.proto.collector.trace.v1 import trace_service_pb2
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from hfao.config import HFAOConfig
from hfao.ingest.auth import IngestAuth, IngestDenied
from hfao.ingest.body_offload import BodyOffloader, LocalBodyStore
from hfao.ingest.buffer import BufferUnavailableError, IngestBuffer, Rows, make_buffer
from hfao.ingest.flush import bisect_rows, is_connection_error, store_rows
from hfao.ingest.messages import (
    MERGE_GROUP,
    MESSAGE_EVENTS,
    MergeLock,
    MessageEvent,
    MessageMerger,
    message_body,
    no_lock,
    store_messages,
    write_observations,
)
from hfao.ingest.normalize import normalize, normalize_scores
from hfao.ingest.otlp_http import parse_log_spans, parse_traces
from hfao.ingest.prices import PriceTable, load_prices
from hfao.ingest.redact import RedactionConfig, Redactor
from hfao.mcp_server.auth import Identity
from hfao.schema.events import Observation
from hfao.schema.otlp import Span
from hfao.schema.scores import Score
from hfao.storage import StorageBackend

log = logging.getLogger(__name__)

T = TypeVar("T")

_BATCH_MAX_AGE_S = 2.0
_UNAVAILABLE_WAIT_S = 1.0
_RETRY_DELAYS_S = (0.1, 0.5, 2.0)
_STOP_DRAIN_DEADLINE_S = 10.0
# How long a request waits for its turn at Redis: as long as for an answer.
_REQUEST_TURN_S = 5.0
_GC_THRESHOLD = (50_000, 20, 20)


class IngestWriter:
    """Background thread that drains the buffer into the storage backend."""

    def __init__(self, backend: StorageBackend, buffer: IngestBuffer) -> None:
        self._backend = backend
        self._buffer = buffer
        self._write_events = partial(write_observations, backend, buffer.merge_lock)
        self._stop = threading.Event()
        # Set by stop(): from then on batches are dead-lettered as they are, not
        # split or stored, so that the thread is not abandoned mid-write.
        self._deadline = math.inf
        # The batch taken from the buffer and not finished yet.
        self._batch: tuple[list[Observation], list[Score]] = ([], [])
        self._abandoned = False
        self._thread = threading.Thread(target=self._run, name="hfao-ingest-writer", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self, timeout: float = _STOP_DRAIN_DEADLINE_S + 5.0) -> None:
        """Signal stop and wait for the final drain to finish.

        The default timeout covers the final-drain deadline plus one
        worst-case flush (retry back-off included). A thread that is stuck
        in the backend beyond that is abandoned, and what it had left to
        write is dead-lettered from here.
        """
        if self._abandoned:
            return
        self._deadline = time.monotonic() + _STOP_DRAIN_DEADLINE_S
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)
        if self._thread.is_alive():
            log.error("the storage backend does not answer; giving up on the ingest writer")
            self._abandoned = True
            if not self._buffer.durable:
                # Its write may still succeed: replaying a stored row is harmless.
                self._buffer.put_dlq(*self._batch)
            self._park_queued()

    def _drain(self, timeout: float) -> tuple[list[Observation], list[Score]]:
        self._batch = self._buffer.drain(timeout=timeout)
        return self._batch

    def _commit(self) -> None:
        self._buffer.commit()
        self._batch = ([], [])

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                obs, scs = self._drain(_BATCH_MAX_AGE_S)
                if obs or scs:
                    self._flush(obs, scs)
                # Only after the batch is persisted or dead-lettered: a crash
                # before this point leaves it recoverable (§7.2).
                self._commit()
            except BufferUnavailableError:
                # Reported by the buffer, which delivers the batch again.
                self._stop.wait(_UNAVAILABLE_WAIT_S)
            except Exception:  # noqa: BLE001 — the writer must never die
                log.exception("ingest writer loop error; continuing")
                self._stop.wait(0.1)
        self._final_drain()

    def _final_drain(self) -> None:
        """Flush batches already accepted (HTTP 200) before exiting."""
        while time.monotonic() < self._deadline:
            try:
                obs, scs = self._drain(0.05)
                if not obs and not scs:
                    self._commit()
                    return
                self._flush(obs, scs)
                self._commit()
            except Exception:  # noqa: BLE001
                log.exception("ingest writer final drain failed")
                return
        log.error("ingest writer stop deadline reached with batches still queued")
        self._park_queued()

    def _park_queued(self) -> None:
        """Dead-letter what an in-process buffer would lose with the process."""
        if self._buffer.durable:
            return
        while True:
            obs, scs = self._buffer.drain(timeout=0)
            if not obs and not scs:
                return
            self._buffer.put_dlq(obs, scs)

    def _flush(self, observations: list[Observation], scores: list[Score]) -> None:
        last_err: Exception | None = None
        for delay in (0.0, *_RETRY_DELAYS_S):
            if delay:
                time.sleep(delay)
            try:
                if observations:
                    self._write_events(observations)
                    observations = []
                if scores:
                    self._backend.write_scores(scores)
                return
            except BufferUnavailableError:
                raise  # no merge lock: the batch is fine and stays in the buffer
            except Exception as e:  # noqa: BLE001
                last_err = e
                log.warning("ingest flush failed (will retry): %s", e)
        if last_err is not None and not is_connection_error(last_err):
            observations, scores = self._store_good_rows(observations, scores)
        if self._abandoned or not (observations or scores):
            return
        log.error(
            "ingest flush exhausted retries; sending %d row(s) to DLQ: %s",
            len(observations) + len(scores),
            last_err,
        )
        self._buffer.put_dlq(observations, scores)

    def _store_good_rows(
        self, observations: list[Observation], scores: list[Score]
    ) -> tuple[list[Observation], list[Score]]:
        """Store all rows but those the backend refuses, and return these (Q-44)."""

        def deadline() -> float:
            return self._deadline

        write_scores = self._backend.write_scores
        if not observations:
            return [], bisect_rows(write_scores, scores, deadline=deadline)
        # The events failed the batch; the scores were never tried.
        refused = bisect_rows(self._write_events, observations, deadline=deadline)
        return refused, store_rows(write_scores, scores)


class _Metrics:
    """The §7.3 backpressure counter in Prometheus text format (§16 Q-24)."""

    content_type = "text/plain; version=0.0.4; charset=utf-8"

    def __init__(self, project: str) -> None:
        self._project = project
        self._rejected = 0

    def count_rejected(self) -> None:
        self._rejected += 1

    def render(self) -> str:
        label = self._project.replace("\\", r"\\").replace('"', r"\"").replace("\n", r"\n")
        name = "hfao_ingest_backpressure_total"
        return (
            f"# HELP {name} Requests refused with 429 because the ingest buffer was near full.\n"
            f"# TYPE {name} counter\n"
            f'{name}{{project_id="{label}"}} {self._rejected}\n'
        )


class _RequestBuffer:
    """The buffer as request handlers use it.

    Calls to a buffer server may wait, so they run in a thread. There is one
    thread: nothing gets between the check and the put, and requests that
    queued up while Redis was silent are refused right after the first one.
    Behind a Redis that is merely slow, a request whose turn comes too late is
    refused as well (§16 Q-58), before anything of it is stored.
    """

    def __init__(self, buffer: IngestBuffer) -> None:
        self._buffer = buffer
        self._thread = ThreadPoolExecutor(1, "hfao-ingest-buffer") if buffer.durable else None

    async def full(self, *, messages: bool = False) -> bool:
        return await self._call(partial(self._full, messages))

    async def put(
        self,
        observations: list[Observation],
        scores: list[Score],
        messages: list[MessageEvent] | None = None,
    ) -> bool:
        """Accept the rows, unless the buffer is full; ``messages`` is for logs."""
        return await self._call(partial(self._put, observations, scores, messages))

    def close(self) -> None:
        if self._thread is not None:
            self._thread.shutdown(wait=False)

    async def _call(self, call: Callable[[], T]) -> T:
        if self._thread is None:
            return call()
        turn_ends = time.monotonic() + _REQUEST_TURN_S

        def in_turn() -> T:
            if time.monotonic() > turn_ends:
                raise BufferUnavailableError("Redis answers too slowly")
            return call()

        return await asyncio.get_running_loop().run_in_executor(self._thread, in_turn)

    def _full(self, messages: bool) -> bool:
        return self._buffer.near_full() or (messages and self._buffer.messages_near_full())

    def _put(
        self,
        observations: list[Observation],
        scores: list[Score],
        messages: list[MessageEvent] | None,
    ) -> bool:
        if self._full(messages is not None):
            return False
        self._buffer.put(observations, scores)
        if messages:
            self._buffer.put_messages(messages)
        return True


def create_app(
    *,
    backend: StorageBackend,
    buffer: IngestBuffer,
    config: HFAOConfig,
    redactor: Redactor | None = None,
    body_offloader: BodyOffloader | None = None,
    on_shutdown: Callable[[], None] | None = None,
) -> Starlette:
    redactor = redactor or Redactor(RedactionConfig.for_profile(config.redaction_profile))
    prices = load_prices(config.prices_path)
    body_offloader = body_offloader or BodyOffloader(
        LocalBodyStore(config.bodies_path),
        threshold_bytes=config.body_offload_threshold_bytes,
    )
    auth = IngestAuth(config.control_plane_dsn)
    metrics = _Metrics(config.project)
    requests = _RequestBuffer(buffer)

    async def health(_: Request) -> Response:
        return JSONResponse({"status": "ok"})

    async def metrics_text(_: Request) -> Response:
        return Response(metrics.render(), media_type=metrics.content_type)

    async def guarded(handle: Awaitable[Response]) -> Response:
        try:
            response = await handle
        except IngestDenied as e:
            return _denied(e)
        except BufferUnavailableError as e:
            return _unavailable(str(e))
        if response.status_code == 429:
            metrics.count_rejected()
        return response

    async def v1_traces(request: Request) -> Response:
        return await guarded(
            _handle_traces(
                request,
                auth=auth,
                buffer=requests,
                config=config,
                redactor=redactor,
                body_offloader=body_offloader,
                prices=prices,
            )
        )

    async def v1_logs(request: Request) -> Response:
        return await guarded(
            _handle_logs(request, auth=auth, buffer=requests, config=config, redactor=redactor)
        )

    @contextlib.asynccontextmanager
    async def lifespan(_: Starlette) -> AsyncIterator[None]:
        merger = MessageMerger(backend, buffer, body_offloader)
        merger.start()
        try:
            yield
        finally:
            try:
                if on_shutdown is not None:
                    on_shutdown()
            finally:
                # After the span writer: the last merge attempt needs its rows.
                merger.stop()
                requests.close()
                buffer.close()
                auth.close()

    return Starlette(
        debug=False,
        lifespan=lifespan,
        routes=[
            Route("/health", health, methods=["GET"]),
            Route("/metrics", metrics_text, methods=["GET"]),
            Route("/v1/traces", v1_traces, methods=["POST"]),
            Route("/v1/logs", v1_logs, methods=["POST"]),
        ],
    )


def _denied(e: IngestDenied) -> Response:
    headers: dict[str, str] = {}
    if e.status == 401:
        headers["WWW-Authenticate"] = "Bearer"
    elif e.status == 503:
        return _unavailable(str(e))
    return JSONResponse({"error": str(e)}, status_code=e.status, headers=headers)


def _unavailable(reason: str) -> Response:
    return JSONResponse({"error": reason}, status_code=503, headers={"Retry-After": "1"})


def _foreign(projects: set[str], identity: Identity | None) -> str:
    """Why spans of ``projects`` are refused; says the same of unknown projects."""
    slug = identity.workspace_slug if identity is not None else ""
    return f"project(s) {', '.join(sorted(projects)[:5])} not in workspace {slug}"


def _too_busy() -> Response:
    return JSONResponse(
        {"error": "buffer near full"},
        status_code=429,
        headers={"Retry-After": "1"},
    )


async def _read_body(request: Request, limit: int) -> bytes | Response:
    """Read the request body, enforcing ``limit`` while streaming.

    - A declared ``Content-Length`` over the limit is rejected before any
      byte is read; otherwise the stream is counted and cut off as soon as
      it exceeds the limit (chunked uploads, lying Content-Length).
    - ``Content-Encoding: gzip`` (standard OTLP/HTTP compression) is
      inflated incrementally; the inflated size is held to the same limit
      (zip-bomb guard). Corrupt gzip → 400; any other coding → 415.
    """
    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            if int(declared) > limit:
                return JSONResponse({"error": "body too large"}, status_code=413)
        except ValueError:
            pass
    encoding = (request.headers.get("content-encoding") or "identity").strip().lower()
    if encoding not in ("identity", "gzip"):
        return JSONResponse(
            {"error": f"unsupported Content-Encoding: {encoding!r}"}, status_code=415
        )
    gzip_wbits = zlib.MAX_WBITS | 16
    inflater = zlib.decompressobj(wbits=gzip_wbits) if encoding == "gzip" else None
    received = 0
    chunks: list[bytes] = []
    produced = 0
    try:
        async for chunk in request.stream():
            if not chunk:
                continue
            received += len(chunk)
            if received > limit:
                return JSONResponse({"error": "body too large"}, status_code=413)
            if inflater is None:
                chunks.append(chunk)
                continue
            data = chunk
            while data:
                if inflater.eof:  # a gzip body may hold several members (RFC 1952)
                    inflater = zlib.decompressobj(wbits=gzip_wbits)
                out = inflater.decompress(data, limit + 1 - produced)
                produced += len(out)
                if produced > limit or inflater.unconsumed_tail:
                    return JSONResponse({"error": "body too large"}, status_code=413)
                chunks.append(out)
                data = inflater.unused_data
        if inflater is not None:
            out = inflater.flush()
            produced += len(out)
            if produced > limit:
                return JSONResponse({"error": "body too large"}, status_code=413)
            chunks.append(out)
            if not inflater.eof:
                raise zlib.error("truncated gzip stream")
    except zlib.error as e:
        return JSONResponse({"error": f"malformed gzip body: {e}"}, status_code=400)
    return b"".join(chunks)


def _is_json(content_type: str) -> bool:
    return (content_type or "").split(";", 1)[0].strip().lower() == "application/json"


def _otlp_response(msg: Message, content_type: str) -> Response:
    """Encode an Export*ServiceResponse in the request's encoding (OTLP/HTTP)."""
    if _is_json(content_type):
        return Response(MessageToJson(msg), media_type="application/json")
    return Response(msg.SerializeToString(), media_type="application/x-protobuf")


async def _handle_traces(
    request: Request,
    *,
    auth: IngestAuth,
    buffer: _RequestBuffer,
    config: HFAOConfig,
    redactor: Redactor,
    body_offloader: BodyOffloader,
    prices: PriceTable,
) -> Response:
    identity = await auth.identify(request.headers.get("authorization"))
    if await buffer.full():
        return _too_busy()
    body = await _read_body(request, config.ingest_max_body_bytes)
    if isinstance(body, Response):
        return body
    content_type = request.headers.get("content-type", "")
    try:
        spans = parse_traces(body, content_type)
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    except Exception as e:  # noqa: BLE001
        log.exception("failed to parse OTLP traces")
        return JSONResponse({"error": f"malformed OTLP body: {e}"}, status_code=400)

    observations: list[Observation] = []
    scores: list[Score] = []
    failed = 0
    # One poison span must not fail (500) and drop the whole export batch:
    # process each span fully, and buffer it only on success.
    normalized: list[tuple[Span, list[Observation]]] = []
    for sp in spans:
        try:
            group = normalize(sp, default_project_id=config.project, prices=prices)
            normalized.append((sp, group))
        except Exception:  # noqa: BLE001
            failed += _dropped(sp)
    # Decided before a body is offloaded: refused spans must leave no trace.
    denied = await auth.denied_projects(
        identity, {obs.project_id for _, group in normalized for obs in group}
    )
    foreign = 0
    for sp, group in normalized:
        if denied and any(obs.project_id in denied for obs in group):
            foreign += 1
            continue
        try:
            span_obs = [
                body_offloader.offload(redactor.redact_observation(obs)) for obs in group
            ]
            span_scores = [
                redactor.redact_score(s)
                for s in normalize_scores(sp, default_project_id=config.project)
            ]
        except Exception:  # noqa: BLE001
            failed += _dropped(sp)
            continue
        observations.extend(span_obs)
        scores.extend(span_scores)
    if foreign and not observations:
        raise IngestDenied(403, _foreign(denied, identity))
    # Checks again: concurrent uploads may have filled the buffer meanwhile.
    if not await buffer.put(observations, scores):
        return _too_busy()
    resp = trace_service_pb2.ExportTraceServiceResponse()
    if failed or foreign:
        # OTLP/HTTP: a partially accepted request MUST report the rejected
        # count and an error message so the client knows data was dropped.
        reasons: list[str] = []
        if failed:
            reasons.append(f"{failed} span(s) rejected: failed ingest processing (see server log)")
        if foreign:
            reasons.append(f"{foreign} span(s) rejected: {_foreign(denied, identity)}")
        resp.partial_success.rejected_spans = failed + foreign
        resp.partial_success.error_message = "; ".join(reasons)
    return _otlp_response(resp, content_type)


def _dropped(sp: Span) -> int:
    """Log the exception being handled for ``sp``; the number of spans lost."""
    log.exception(
        "dropping span that failed ingest processing (trace_id=%s span_id=%s)",
        sp.trace_id,
        sp.span_id,
    )
    return 1


async def _handle_logs(
    request: Request,
    *,
    auth: IngestAuth,
    buffer: _RequestBuffer,
    config: HFAOConfig,
    redactor: Redactor,
) -> Response:
    identity = await auth.identify(request.headers.get("authorization"))
    if await buffer.full(messages=True):
        return _too_busy()
    body = await _read_body(request, config.ingest_max_body_bytes)
    if isinstance(body, Response):
        return body
    content_type = request.headers.get("content-type", "")
    try:
        records = parse_log_spans(body, content_type)
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"error": f"malformed OTLP body: {e}"}, status_code=400)

    # Each gen_ai.* record arrives as a synthetic span carrying the record's
    # own trace/span ids and resource attributes, so project resolution
    # matches /v1/traces (resource → record → server default).
    accepted: list[tuple[str, list[Score], list[MessageEvent]]] = []
    invalid = 0
    unmerged = 0
    for synthetic in records:
        is_message = synthetic.name in MESSAGE_EVENTS
        if not is_message and synthetic.name != "gen_ai.evaluation.result":
            unmerged += 1
            continue
        if not synthetic.trace_id.strip("0") or not synthetic.span_id.strip("0"):
            # Nothing can find a score without a trace id, and a message
            # without ids has no parent; do not store them.
            invalid += 1
            continue
        try:
            [obs] = normalize(synthetic, default_project_id=config.project)
            scs: list[Score] = []
            msgs: list[MessageEvent] = []
            if is_message:
                body_json = message_body(synthetic.name, synthetic.attributes)
                msgs.append(
                    MessageEvent(
                        project_id=obs.project_id,
                        trace_id=obs.trace_id,
                        observation_id=obs.observation_id,
                        name=synthetic.name,
                        timestamp=synthetic.start_time,
                        message=redactor.redact_text(body_json),
                    )
                )
            else:
                scs.extend(
                    redactor.redact_score(s)
                    for s in normalize_scores(synthetic, default_project_id=config.project)
                )
            accepted.append((obs.project_id, scs, msgs))
        except Exception:  # noqa: BLE001
            log.exception("dropping log record that failed ingest processing")
            invalid += 1
    if unmerged:
        log.warning(
            "/v1/logs: %d gen_ai record(s) acknowledged but not merged into their "
            "parent observation: SPEC §16 Q-23 and Q-56 cover system, user, tool "
            "and assistant messages and choices only",
            unmerged,
        )
    denied = await auth.denied_projects(identity, {project for project, _, _ in accepted})
    allowed = [a for a in accepted if a[0] not in denied]
    foreign = len(accepted) - len(allowed)
    if foreign and not allowed:
        raise IngestDenied(403, _foreign(denied, identity))
    scores = [s for _, scs, _ in allowed for s in scs]
    messages = [m for _, _, msgs in allowed for m in msgs]
    if not await buffer.put([], scores, messages):
        return _too_busy()
    resp = logs_service_pb2.ExportLogsServiceResponse()
    if invalid or foreign:
        reasons: list[str] = []
        if invalid:
            reasons.append(
                f"{invalid} log record(s) rejected: gen_ai records need a trace_id and "
                "span_id (or failed processing; see server log)"
            )
        if foreign:
            reasons.append(f"{foreign} log record(s) rejected: {_foreign(denied, identity)}")
        resp.partial_success.rejected_log_records = invalid + foreign
        resp.partial_success.error_message = "; ".join(reasons)
    return _otlp_response(resp, content_type)


def open_backend(config: HFAOConfig) -> StorageBackend:
    """The configured backend, with its schema in place."""
    from hfao.storage.clickhouse_backend import ClickHouseBackend  # noqa: PLC0415
    from hfao.storage.duckdb_backend import DuckDBBackend  # noqa: PLC0415

    if config.backend == "duckdb":
        d = DuckDBBackend(config.duckdb_path)
        d.init_schema()
        return d
    if config.backend == "clickhouse":
        if not config.clickhouse_dsn:
            raise ValueError("HFAO_CLICKHOUSE_DSN must be set for clickhouse backend")
        c = ClickHouseBackend(config.clickhouse_dsn)
        c.init_schema()
        return c
    raise ValueError(f"Unknown backend: {config.backend}")


def store_batch(
    backend: StorageBackend,
    offloader: BodyOffloader,
    rows: Rows,
    merge_lock: MergeLock = no_lock,
) -> Rows:
    """Store a dead-lettered batch; returns the rows that still cannot be stored.

    Messages go last: their parent observation may be in the same batch.
    """
    observations, scores, messages = rows
    refused_obs = store_rows(partial(write_observations, backend, merge_lock), observations)
    refused_scores = store_rows(backend.write_scores, scores)
    unmerged: list[MessageEvent] = []
    for start in range(0, len(messages), MERGE_GROUP):
        group = messages[start : start + MERGE_GROUP]
        results = store_messages(backend, offloader, group, merge_lock)
        unmerged += [m for m, r in zip(group, results, strict=True) if r == "failed"]
    return refused_obs, refused_scores, unmerged


def serve(config: HFAOConfig) -> None:
    """Boot Granian with the ingest app. Production entry point (§7.1).

    The parent process only supervises: Granian workers are separate
    processes, so each one builds its own backend, buffer and
    ``IngestWriter`` in :func:`granian_app` (a factory). The parent must not
    open the DuckDB file itself, because the worker needs its write lock.
    """
    load_prices(config.prices_path)  # refuse to start, rather than fail each worker
    _SERVE_CONFIG[0] = config
    _run_granian(config)


# Config handed from ``serve()`` to the worker factory. Inherited when
# Granian forks its workers; a spawned worker re-reads the environment.
_SERVE_CONFIG: list[HFAOConfig | None] = [None]


def build_app(config: HFAOConfig, backend: StorageBackend) -> Starlette:
    """The ingest app with its buffer and running writer.

    Shutting down its ASGI lifespan writes every span accepted so far.
    """
    # §7.2: batches that exhaust retries go to ``dead-letter/`` next to
    # the single-binary data file (Redis shapes use ``hfao:dlq``).
    buffer = make_buffer(
        config.redis_url, dlq_dir=Path(config.duckdb_path).parent / "dead-letter"
    )
    writer = IngestWriter(backend=backend, buffer=buffer)
    writer.start()
    # Drain and stop the writer when the worker shuts down: the ASGI
    # lifespan shutdown is the normal path, atexit the fallback.
    atexit.register(writer.stop)
    return create_app(
        backend=backend,
        buffer=buffer,
        config=config,
        on_shutdown=writer.stop,
    )


def granian_app() -> Starlette:
    """Granian worker factory: build the full ingest stack in this process."""
    config = _SERVE_CONFIG[0] or HFAOConfig.from_env()
    app = build_app(config, open_backend(config))
    # Collector pauses land on requests (§14.3 p99). Everything built so far
    # lives as long as the worker, so keep it out of later collections; spans
    # are acyclic and freed by reference count, so collect far less often.
    gc.collect()
    gc.freeze()
    gc.set_threshold(*_GC_THRESHOLD)
    return app


def _worker_count(config: HFAOConfig) -> int:
    """§7.1 ``cpu_count()``, but one where a second process cannot share the
    state: an in-memory buffer, or the single-owner DuckDB file (§16 Q-24)."""
    if not config.redis_url or config.backend == "duckdb":
        return 1
    return os.cpu_count() or 1


def _run_granian(config: HFAOConfig) -> None:
    import granian  # noqa: PLC0415

    granian_cls: Any = granian.Granian
    granian_server = granian_cls(
        "hfao.ingest.server:granian_app",
        address=config.ingest_host,
        port=config.ingest_port,
        interface="asgi",
        factory=True,
        workers=_worker_count(config),
    )
    granian_server.serve()


__all__ = [
    "IngestWriter",
    "build_app",
    "create_app",
    "open_backend",
    "serve",
    "store_batch",
]


def _main() -> None:  # pragma: no cover — container entrypoint
    """``python -m hfao.ingest.server`` boots the Granian OTLP server.

    Reads :class:`HFAOConfig` from the environment (Appendix A) and
    delegates to :func:`serve`. Used by ``docker/ingest.Dockerfile`` and
    the Helm chart's ingest Deployment.
    """
    # Call through the canonical module, not ``__main__``: Granian imports
    # ``hfao.ingest.server`` afresh to find the factory, and the config
    # stash must live on that module object.
    from hfao.ingest import server as _server  # noqa: PLC0415

    _server.serve(HFAOConfig.from_env())


if __name__ == "__main__":  # pragma: no cover
    _main()
