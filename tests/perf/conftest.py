"""Perf-suite plumbing (SPEC §14.3).

Two jobs:

1. Keep the perf gates out of invocations that did not ask for them.
   ``pyproject.toml`` lists ``tests`` in ``testpaths``, so a bare
   ``uv run pytest`` would otherwise collect this directory and spend
   minutes on a load test. Perf tests run only when the invocation targets
   ``tests/perf`` explicitly or selects the marker (``-m perf``).
2. Collect measured numbers and print them in the terminal summary, pass
   or fail, so a red gate always comes with its measurements.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from hfao.ingest.body_offload import BodyOffloader, LocalBodyStore
from hfao.ingest.normalize import normalize
from hfao.ingest.redact import Redactor
from hfao.schema.events import Observation
from hfao.storage.duckdb_backend import DuckDBBackend
from perf_workload import PERF_PROJECT, TRACE_SPANS, body_chars, build_trace_spans

_PERF_DIR = Path(__file__).resolve().parent
_REPORT_LINES: list[str] = []


def _explicitly_requested(config: pytest.Config) -> bool:
    if "perf" in (config.option.markexpr or ""):
        return True
    invocation_dir = Path(str(config.invocation_params.dir))
    for arg in config.invocation_params.args:
        if arg.startswith("-"):
            continue
        candidate = (invocation_dir / arg.split("::", 1)[0]).resolve()
        if candidate == _PERF_DIR or _PERF_DIR in candidate.parents:
            return True
    return False


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    if _explicitly_requested(config):
        return
    keep: list[pytest.Item] = []
    dropped: list[pytest.Item] = []
    for item in items:
        in_perf_dir = _PERF_DIR in Path(str(item.path)).resolve().parents
        if in_perf_dir and item.get_closest_marker("perf") is not None:
            dropped.append(item)
        else:
            keep.append(item)
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = keep


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    if not _REPORT_LINES:
        return
    terminalreporter.section("HFAO perf gates (SPEC §14.3) — measured")
    for line in _REPORT_LINES:
        terminalreporter.write_line(line)


@pytest.fixture
def perf_report() -> Callable[[str], None]:
    """Append a line to the measured-numbers block of the terminal summary."""
    return _REPORT_LINES.append


@pytest.fixture(scope="session")
def trace_observations(tmp_path_factory: pytest.TempPathFactory) -> list[Observation]:
    """The 200-span trace, pushed through the real ingest transforms
    (normalize -> redact -> body offload) exactly as ``/v1/traces`` does."""
    bodies = tmp_path_factory.mktemp("perf-bodies")
    redactor = Redactor()
    offloader = BodyOffloader(LocalBodyStore(str(bodies)), threshold_bytes=64 * 1024)
    trace_id = f"{random.Random(body_chars()).getrandbits(128):032x}"
    observations: list[Observation] = []
    for span in build_trace_spans(trace_id=trace_id, body_chars=body_chars()):
        for obs in normalize(span, default_project_id=PERF_PROJECT):
            observations.append(offloader.offload(redactor.redact_observation(obs)))
    assert len(observations) == TRACE_SPANS
    return observations


@pytest.fixture
def seeded_duckdb(
    tmp_path: Path, trace_observations: list[Observation]
) -> Iterator[Path]:
    """A DuckDB file holding the 200-span trace. Yields the file path; the
    seeding connection is closed so the code under test can open it."""
    path = tmp_path / "hfao.duckdb"
    backend = DuckDBBackend(str(path))
    backend.init_schema()
    assert backend.write_events(trace_observations) == TRACE_SPANS
    backend.close()
    yield path
