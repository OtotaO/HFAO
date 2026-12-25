"""SPEC §14.3 gate — ingest: sustain 5K spans/s for 60s with p99 < 100ms.

The gate boots the ingest server as a real subprocess (Granian, DuckDB,
in-memory buffer — the single-binary shape of §7.1), then drives OTLP/HTTP
protobuf ``POST /v1/traces`` at a fixed 5,000 spans/s from an open-loop
load generator and checks three things, all of which "sustain" needs:

1. **Accepted** — every request answers 200 (no 429 backpressure, no 5xx).
2. **Fast** — p99 request latency < 100 ms, measured from each request's
   *scheduled* send time, so a stalled server cannot hide behind a load
   generator that politely waits for it (coordinated omission).
3. **Persisted** — every accepted span is in storage once the load stops
   and the writer has had ``DRAIN_GRACE_S`` to flush. Without this a server
   that only parks spans in its buffer would pass.

Env knobs (thresholds are not configurable):

``HFAO_PERF_DURATION_S``        load duration, default 60 (the spec's value)
``HFAO_PERF_INGEST_BATCH``      spans per export request, default 500
``HFAO_PERF_INGEST_LAUNCHER``   ``production`` (default) boots
                                ``python -m hfao.ingest.server``; ``harness``
                                boots ``ingest_harness_app.py`` under Granian
                                (diagnostic only — see README.md)
"""

from __future__ import annotations

import contextlib
import math
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import pytest
from hfao.storage.duckdb_backend import DuckDBBackend
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceResponse,
)
from perf_workload import PERF_PROJECT, ExportRequestFactory

TARGET_SPANS_PER_S = 5_000  # §14.3
P99_BUDGET_S = 0.100  # §14.3
SPEC_DURATION_S = 60.0  # §14.3
DRAIN_GRACE_S = 10.0  # 5x the §7.2 max batch age (2s)

_SENDERS = 8
_PERF_DIR = Path(__file__).resolve().parent
_OTLP_HEADERS = {"content-type": "application/x-protobuf"}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _tail(path: Path, lines: int = 15) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])
    except OSError:
        return "(no server log)"


@dataclass
class _Server:
    base_url: str
    duckdb_path: Path
    log_path: Path
    proc: subprocess.Popen[bytes]
    launcher: str

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)


@pytest.fixture
def ingest_server(tmp_path: Path) -> Iterator[_Server]:
    launcher = os.environ.get("HFAO_PERF_INGEST_LAUNCHER", "production")
    port = _free_port()
    env = dict(os.environ)
    env.update(
        HFAO_BACKEND="duckdb",
        HFAO_DUCKDB_PATH=str(tmp_path / "hfao.duckdb"),
        HFAO_BODIES_PATH=str(tmp_path / "bodies"),
        HFAO_CONTROL_PLANE_DSN=f"sqlite:///{tmp_path / 'control.db'}",
        HFAO_PROJECT=PERF_PROJECT,
        HFAO_INGEST_HOST="127.0.0.1",
        HFAO_INGEST_PORT=str(port),
    )
    env.pop("HFAO_REDIS_URL", None)  # single-binary shape: in-memory buffer
    if launcher == "production":
        cmd = [sys.executable, "-m", "hfao.ingest.server"]
    elif launcher == "harness":
        env["PYTHONPATH"] = os.pathsep.join(
            p for p in (str(_PERF_DIR), env.get("PYTHONPATH", "")) if p
        )
        cmd = [
            sys.executable, "-m", "granian",
            "--interface", "asgi", "--factory",
            "--host", "127.0.0.1", "--port", str(port),
            "ingest_harness_app:build",
        ]  # fmt: skip
    else:
        raise pytest.UsageError(
            f"HFAO_PERF_INGEST_LAUNCHER must be production|harness, got {launcher!r}"
        )
    log_path = tmp_path / "ingest-server.log"
    with log_path.open("wb") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    server = _Server(
        base_url=f"http://127.0.0.1:{port}",
        duckdb_path=tmp_path / "hfao.duckdb",
        log_path=log_path,
        proc=proc,
        launcher=launcher,
    )
    try:
        yield server
    finally:
        server.stop()


def _wait_healthy(server: _Server, timeout_s: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if server.proc.poll() is not None:
            pytest.fail(
                f"ingest server ({server.launcher}) exited with "
                f"{server.proc.returncode} during start-up:\n{_tail(server.log_path)}"
            )
        with contextlib.suppress(httpx.HTTPError):
            # /health answering at all (even 5xx) means the socket is up; the
            # preflight below is what checks that requests are really served.
            httpx.get(f"{server.base_url}/health", timeout=1.0)
            return
        time.sleep(0.1)
    pytest.fail(f"ingest server not reachable after {timeout_s}s:\n{_tail(server.log_path)}")


@dataclass
class _Tally:
    lock: threading.Lock = field(default_factory=threading.Lock)
    corrected_s: list[float] = field(default_factory=list)  # from scheduled time
    service_s: list[float] = field(default_factory=list)  # from actual send
    status_counts: dict[str, int] = field(default_factory=dict)
    accepted_spans: int = 0
    last_done: float = 0.0

    def record(
        self, *, status: str, accepted: int, corrected: float, service: float, done: float
    ) -> None:
        with self.lock:
            self.status_counts[status] = self.status_counts.get(status, 0) + 1
            self.accepted_spans += accepted
            self.corrected_s.append(corrected)
            self.service_s.append(service)
            self.last_done = max(self.last_done, done)


def _sender(
    *,
    idx: int,
    base_url: str,
    batch: int,
    total_requests: int,
    interval_s: float,
    t0: float,
    seq_offset: int,
    tally: _Tally,
) -> None:
    factory = ExportRequestFactory(batch)
    with httpx.Client(timeout=30.0) as client:
        for i in range(idx, total_requests, _SENDERS):
            scheduled = t0 + i * interval_s
            body = factory.build(seq_offset + i)
            delay = scheduled - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            sent = time.perf_counter()
            accepted = 0
            try:
                resp = client.post(f"{base_url}/v1/traces", content=body, headers=_OTLP_HEADERS)
                status = str(resp.status_code)
                if resp.status_code == 200:
                    # §5.1: ExportTraceServiceResponse in the request's
                    # encoding; spans not reported as rejected were accepted.
                    reply = ExportTraceServiceResponse()
                    reply.ParseFromString(resp.content)
                    accepted = batch - int(reply.partial_success.rejected_spans)
            except httpx.HTTPError as e:
                status = type(e).__name__
            done = time.perf_counter()
            tally.record(
                status=status,
                accepted=accepted,
                corrected=done - scheduled,
                service=done - sent,
                done=done,
            )


def _p(values: list[float], q: float) -> float:
    """Nearest-rank percentile."""
    ordered = sorted(values)
    return ordered[max(math.ceil(q * len(ordered)) - 1, 0)]


@pytest.mark.perf
def test_ingest_sustains_5k_spans_per_s_p99_under_100ms(
    ingest_server: _Server, perf_report: Callable[[str], None]
) -> None:
    duration_s = float(os.environ.get("HFAO_PERF_DURATION_S") or SPEC_DURATION_S)
    batch = int(os.environ.get("HFAO_PERF_INGEST_BATCH") or 500)
    total_requests = math.ceil(TARGET_SPANS_PER_S * duration_s / batch)
    interval_s = batch / TARGET_SPANS_PER_S
    header = (
        f"ingest [{ingest_server.launcher} launcher, {os.cpu_count()} CPUs, "
        f"{duration_s:g}s"
        + ("" if duration_s >= SPEC_DURATION_S else f" — SHORT RUN, spec is {SPEC_DURATION_S:g}s")
        + f", {batch} spans/request]"
    )

    _wait_healthy(ingest_server)

    # Preflight: one real export must be accepted before load means anything.
    preflight = ExportRequestFactory(10).build(0)
    try:
        r = httpx.post(
            f"{ingest_server.base_url}/v1/traces",
            content=preflight,
            headers=_OTLP_HEADERS,
            timeout=10.0,
        )
        preflight_result = f"HTTP {r.status_code}: {r.text[:200]}"
        preflight_ok = r.status_code == 200
    except httpx.HTTPError as e:
        preflight_result, preflight_ok = repr(e), False
    if not preflight_ok:
        perf_report(
            f"{header}: NOT MEASURED — server rejected a single 10-span export "
            f"({preflight_result}); sustained rate is 0 spans/s"
        )
        pytest.fail(
            f"ingest server ({ingest_server.launcher} launcher) cannot accept a "
            f"single OTLP export: {preflight_result}\n"
            f"--- server log tail ---\n{_tail(ingest_server.log_path)}"
        )
    preflight_spans = 10

    tally = _Tally()
    t0 = time.perf_counter() + 0.5
    threads = [
        threading.Thread(
            target=_sender,
            kwargs={
                "idx": idx,
                "base_url": ingest_server.base_url,
                "batch": batch,
                "total_requests": total_requests,
                "interval_s": interval_s,
                "t0": t0,
                "seq_offset": 1,
                "tally": tally,
            },
            daemon=True,
        )
        for idx in range(_SENDERS)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    sent_spans = total_requests * batch
    elapsed_s = max(total_requests * interval_s, tally.last_done - t0)
    achieved_rate = tally.accepted_spans / elapsed_s
    non_200 = {k: v for k, v in tally.status_counts.items() if k != "200"}
    p50, p99 = _p(tally.corrected_s, 0.50), _p(tally.corrected_s, 0.99)
    service_p99 = _p(tally.service_s, 0.99)

    # Give the writer its grace period, then stop the server and count rows.
    time.sleep(DRAIN_GRACE_S)
    ingest_server.stop()
    backend = DuckDBBackend(str(ingest_server.duckdb_path))
    try:
        rows = backend.execute_readonly_sql(
            PERF_PROJECT, "SELECT count(*) AS n FROM events_current"
        )
    finally:
        backend.close()
    persisted = int(rows[0]["n"]) - preflight_spans
    writer_rate = max(persisted, 0) / (elapsed_s + DRAIN_GRACE_S)

    perf_report(
        f"{header}: offered {TARGET_SPANS_PER_S} spans/s "
        f"({total_requests} requests, {sent_spans} spans); "
        f"accepted {tally.accepted_spans} spans = {achieved_rate:.0f} spans/s; "
        f"responses {dict(sorted(tally.status_counts.items()))}"
    )
    perf_report(
        f"  latency from scheduled send: p50 {p50 * 1000:.1f}ms, "
        f"p99 {p99 * 1000:.1f}ms, max {max(tally.corrected_s) * 1000:.1f}ms "
        f"(budget p99 < {P99_BUDGET_S * 1000:.0f}ms); "
        f"from actual send: p99 {service_p99 * 1000:.1f}ms"
    )
    perf_report(
        f"  persisted {persisted}/{tally.accepted_spans} accepted spans "
        f"{DRAIN_GRACE_S:g}s after load ended "
        f"(writer throughput ~{writer_rate:.0f} spans/s)"
    )

    failures: list[str] = []
    if non_200:
        failures.append(f"non-200 responses: {non_200}")
    if achieved_rate < TARGET_SPANS_PER_S:
        failures.append(
            f"accepted rate {achieved_rate:.0f} spans/s < {TARGET_SPANS_PER_S} spans/s"
        )
    if p99 >= P99_BUDGET_S:
        failures.append(f"p99 latency {p99 * 1000:.1f}ms >= {P99_BUDGET_S * 1000:.0f}ms")
    if persisted < tally.accepted_spans:
        failures.append(
            f"only {persisted} of {tally.accepted_spans} accepted spans were in "
            f"storage {DRAIN_GRACE_S:g}s after the load ended (writer throughput "
            f"~{writer_rate:.0f} spans/s; the rest were still in the buffer)"
        )
    assert not failures, "ingest gate (SPEC §14.3) failed:\n- " + "\n- ".join(failures)
