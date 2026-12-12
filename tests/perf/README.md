# Performance gates (SPEC §14.3)

Three gates, one test each, all marked `perf`:

| Gate (SPEC §14.3) | Test | Threshold asserted |
| :--- | :--- | :--- |
| Ingest: sustain 5K spans/s for 60s with p99 latency < 100ms | `test_perf_ingest.py` | 5,000 spans/s accepted, p99 < 100 ms, every accepted span persisted |
| Trace render: cockpit Trace detail loads a 200-span trace in < 500ms | `test_perf_trace_detail.py` | worst of 5 calls < 500 ms |
| Causal attribution Stage 1: < 2s on a 200-span trace | `test_perf_causal_stage1.py` | worst of 3 runs < 2 s |

## Running

```bash
make perf                              # = uv run pytest tests/perf -m perf -v
HFAO_PERF_DURATION_S=10 make perf      # short ingest load for a local check
```

The perf tests run only when asked for: an invocation that names
`tests/perf` (or a file in it) or selects the marker with `-m perf`.
`conftest.py` deselects them everywhere else, so `uv run pytest` and
`uv run pytest tests` do not start a load test, and
`uv run pytest tests/acceptance` (`make test`, CI) never collects this
directory at all.

Measured numbers are printed in a "HFAO perf gates — measured" block at the
end of the run, whether the gates pass or fail.

| Env var | Default | Meaning |
| :--- | :--- | :--- |
| `HFAO_PERF_DURATION_S` | `60` (the spec's value) | Ingest load duration. A shorter run is labelled `SHORT RUN` in the output. |
| `HFAO_PERF_INGEST_BATCH` | `500` | Spans per OTLP export request. |
| `HFAO_PERF_INGEST_LAUNCHER` | `production` | `production` boots `python -m hfao.ingest.server`. `harness` boots `ingest_harness_app.py` under Granian instead (diagnostic, see below). |
| `HFAO_PERF_BODY_CHARS` | `1024` | Size of each input/output body in the 200-span trace. |

The thresholds (5,000 spans/s, 100 ms, 500 ms, 2 s) are constants in the
test files and have no env override.

## What each gate drives

**Ingest.** Starts the ingest server as a subprocess on a free local port
with a fresh DuckDB file and the in-memory buffer (single-binary shape,
§7.1). Eight sender threads post OTLP/HTTP protobuf to `/v1/traces` on a
fixed open-loop schedule that adds up to exactly 5,000 spans/s. Latency is
measured from each request's *scheduled* send time. After the load the test
waits 10 s (5x the §7.2 max batch age), stops the server, opens the DuckDB
file and counts rows. It fails if any response is not 200, if the accepted
rate is below 5,000 spans/s, if p99 is 100 ms or more, or if any accepted
span is missing from storage.

**Trace detail.** Seeds a DuckDB file with the 200-span trace (pushed
through `normalize` -> `Redactor` -> `BodyOffloader` -> `write_events`),
its Stage 1 causal edges and one score per generation, then times
`apps.cockpit.cockpit.cockpit_trace_detail` — the handler behind the Trace
detail tab. Each call opens the backend, reads observations, scores and
edges, and renders the span tree, chat view and tables. Not measured:
Gradio's HTTP hop and browser paint; importing the cockpit module.

**Causal Stage 1.** Reads the same trace back with `get_trace` and times
`hfao.compute.causal.static.stage1_static` only.

The 200-span trace (`perf_workload.build_trace_spans`) is one root agent,
three sub-agents and 49 cycles of retrieval -> generation quoting the
retrieval -> tool call quoting the generation -> unrelated generation. It
is deterministic.

## Results measured on the development machine

Machine: 4 vCPUs (Intel Xeon @ 2.10GHz), 15 GiB RAM, Linux, Python 3.13,
Granian 2.8.9. The load generator ran on the same 4 cores as the server.
Not run on a CI runner.

### Ingest — FAILS

1. **Default (`production`) launcher: not measurable.** The server started
   by `python -m hfao.ingest.server` answers every request with HTTP 500
   (`TypeError: granian_app() takes 0 positional arguments but 3 were
   given`). The gate fails at its one-request preflight.
2. **`harness` launcher, full 60 s run:** 600 requests / 300,000 spans
   offered at 5,000 spans/s; all 600 answered 200; p50 30.6 ms, p99 97.1 ms,
   max 142.5 ms. **6,008 of 300,000 accepted spans were in storage** 10 s
   after the load ended (about 86 spans/s). The gate fails on persistence.
   Two 10 s runs: p99 89.6 ms with 2,071 of 50,000 spans persisted, and
   p99 133.2 ms (over budget) with 2,302 of 50,000 persisted.

The persistence shortfall is in the code, not the machine:
`DuckDBBackend.write_events` took 4.9 s for 500 rows to a file and 4.4 s for
500 rows to `:memory:` in a standalone measurement (about 100-115 rows/s
either way, so disk speed is not the limit). The HTTP side accepted
5,000 spans/s on this machine in every run, but p99 latency is borderline:
under budget in two of three runs, over it in the third. Whether that
margin is the code or this 4-vCPU box sharing its cores with the load
generator was not determined.

`ingest_harness_app.py` exists only to get numbers past failure 1. It wires
the same `create_app`, buffer, `IngestWriter` and `DuckDBBackend` that
`serve()` wires, built inside the Granian worker. A pass with
`HFAO_PERF_INGEST_LAUNCHER=harness` is not a pass of the gate.

### Trace detail — passes

Six runs of the test at the default body size: worst call 144-297 ms,
best call 33-54 ms, against the 500 ms budget. In each run one of the five
calls was several times slower than the rest; the cause was not
investigated.
With 256, 2048 and 4096-char bodies the worst call was 166-199 ms.

### Causal Stage 1 — passes at the default body size, fails above it

| `HFAO_PERF_BODY_CHARS` | Worst of 3 runs | Gate (< 2 s) |
| ---: | ---: | :--- |
| 256 | 0.089 s | pass |
| 1024 (default) | 0.72-0.79 s (6 runs of the test) | pass |
| 2048 | 2.546 s | fail |
| 4096 | 9.571 s | fail |

Stage 1 time grows roughly with the square of the body size. SPEC §14.3
does not say how large the bodies in "a 200-span trace" are, so a pass at
the default says only that Stage 1 fits the budget for ~1 KiB bodies. The
1024 default was chosen before measuring.

## Choices this harness makes that the spec does not

- Spans per export request (500), span shape and body sizes of the ingest
  load (10-span traces, 256-char messages).
- "p99 latency" is read as HTTP request latency of `POST /v1/traces`.
- "Sustain" is read as including persistence, with a 10 s drain allowance.
- Body size and shape of the 200-span trace.
- "Loads" for Trace detail is read as the server-side handler.

Not built here: the `test_otlp_http_under_load_500_rps` / "sustained 5min"
test that SPEC §7.5 lists and that `tests/acceptance/test_ac_7_ingest.py`
points to `tests/perf/` for.
