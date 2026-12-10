"""Regression tests for confirmed anomaly-engine defects (SPEC §16 Q-18).

Each test here failed before its fix and passes after:

  - KS statistic on tied / discrete data (``_ks_two_sided``)
  - DEFAULT_PROBES use a dialect that runs on the default DuckDB backend
  - CalibrationDrift only runs on judge-minus-human residual probes
  - ReplayVerifiedScanner does not re-emit an edge after UTC midnight
  - same-day dedup lets a severity escalation through; naive ``now`` is UTC
"""

from __future__ import annotations

import random
from collections.abc import Iterator, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from hfao.compute.anomaly import (
    DEFAULT_PROBES,
    AnomalyEngine,
    Detection,
    KSDistance,
    ReplayVerifiedScanner,
    SignalProbe,
    _ks_two_sided,
    default_detectors,
)
from hfao.schema.causal import CausalEdge
from hfao.schema.events import CostBreakdown, Observation, TokenUsage
from hfao.schema.insights import InsightSeverity
from hfao.storage.control_plane import ControlPlane
from hfao.storage.duckdb_backend import DuckDBBackend


@pytest.fixture
def backend(tmp_path: Path) -> Iterator[DuckDBBackend]:
    b = DuckDBBackend(str(tmp_path / "hfao.duckdb"))
    b.init_schema()
    yield b
    b.close()


@pytest.fixture
def control(tmp_path: Path) -> Iterator[ControlPlane]:
    c = ControlPlane(f"sqlite:///{tmp_path / 'cp.db'}")
    c.init_schema()
    yield c
    c.close()


@pytest.fixture
def project(control: ControlPlane) -> str:
    ws = control.create_workspace(slug="acme", name="Acme")
    control.create_project_with_id(
        project_id="p1", workspace_id=ws["id"], slug="p1", name="p1"
    )
    return "p1"


class RecordingRouter:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def route_insight(self, **kwargs: Any) -> None:
        self.calls.append(kwargs)


class SeriesBackend:
    """Minimal backend stub: returns a fixed series for every probe SQL."""

    def __init__(self, series: Sequence[float]) -> None:
        self._rows = [{"value": v} for v in series]

    def execute_readonly_sql(self, project_id: str, sql: str) -> list[dict[str, Any]]:
        return list(self._rows)


# --------------------------------------------------------------------------- #
# KS ties
# --------------------------------------------------------------------------- #


def test_ks_identical_tied_samples_have_zero_distance() -> None:
    assert _ks_two_sided([0.0] * 50, [0.0] * 100) == (0.0, 1.0)


def test_ks_distance_quiet_on_all_zero_signal() -> None:
    assert KSDistance()(signal_name="error_rate_per_hour", series=[0.0] * 150) == []


def test_ks_quiet_on_same_discrete_distribution() -> None:
    rng = random.Random(1)
    s = [rng.choice([0.0, 0.0, 0.0, 0.5]) for _ in range(250)]
    d, p = _ks_two_sided(s[-50:], s[:-50])
    assert d < 0.3
    assert p > 0.05
    assert KSDistance()(signal_name="x", series=s) == []


def test_ks_still_fires_on_real_shift_in_discrete_data() -> None:
    out = KSDistance()(signal_name="x", series=[0.0] * 100 + [1.0] * 50)
    assert len(out) == 1
    assert out[0].kind == "distribution_drift"


# --------------------------------------------------------------------------- #
# DEFAULT_PROBES dialect
# --------------------------------------------------------------------------- #


def test_default_probes_run_on_duckdb(backend: DuckDBBackend) -> None:
    # Seed complete past hours relative to the real clock, because the probes
    # use the backend's ``now()``.
    top_of_hour = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    obs: list[Observation] = []
    for h in range(1, 6):
        start = top_of_hour - timedelta(hours=h) + timedelta(minutes=30)
        obs.append(
            Observation(
                project_id="p1",
                trace_id=f"t-{h}",
                observation_id=f"o-{h}",
                name="gen",
                type="GENERATION",
                start_time=start,
                end_time=start + timedelta(milliseconds=50),
                duration_ms=50,
                ingested_at=start,
                status="error" if h == 1 else "ok",
                usage=TokenUsage(total_tokens=10),
                cost=CostBreakdown(total_cost_usd=0.25),
                event_version=1,
            )
        )
    backend.write_events(obs)
    for probe in DEFAULT_PROBES:
        rows = backend.execute_readonly_sql("p1", probe.sql)
        assert len(rows) == 5, probe.name
        for row in rows:
            assert isinstance(row["value"], (int, float)), probe.name


# --------------------------------------------------------------------------- #
# CalibrationDrift applicability
# --------------------------------------------------------------------------- #


def test_engine_does_not_emit_calibration_drift_on_metric_probe(
    control: ControlPlane, project: str
) -> None:
    engine = AnomalyEngine(
        backend=SeriesBackend([1.0] * 30 + [2.0] * 20),  # type: ignore[arg-type]
        control=control,
        detectors=default_detectors(),
        probes=[SignalProbe(name="cost_per_hour", sql="SELECT 1 AS value")],
    )
    engine.evaluate(project_id=project, now=datetime(2026, 6, 4, 12, tzinfo=timezone.utc))
    kinds = {r["kind"] for r in control.list_insights(project_id=project)}
    assert "calibration_drift" not in kinds


def test_engine_emits_calibration_drift_on_residual_probe(
    control: ControlPlane, project: str
) -> None:
    residuals = [0.1, -0.1] * 15 + [0.5, -0.5] * 10
    engine = AnomalyEngine(
        backend=SeriesBackend(residuals),  # type: ignore[arg-type]
        control=control,
        detectors=default_detectors(),
        probes=[
            SignalProbe(
                name="judge_residual",
                sql="SELECT 1 AS value",
                kind="calibration_residual",
            )
        ],
    )
    engine.evaluate(project_id=project, now=datetime(2026, 6, 4, 12, tzinfo=timezone.utc))
    rows = [
        r
        for r in control.list_insights(project_id=project)
        if r["kind"] == "calibration_drift"
    ]
    assert len(rows) == 1
    assert rows[0]["signal_name"] == "judge_residual"


# --------------------------------------------------------------------------- #
# ReplayVerifiedScanner across UTC midnight
# --------------------------------------------------------------------------- #


def _replay_edge(project: str, computed_at: datetime, trace_id: str) -> CausalEdge:
    return CausalEdge(
        project_id=project,
        trace_id=trace_id,
        source_observation_id="o-bad",
        target_observation_id="o-bad",
        edge_type="DECISIVE_ERROR",
        confidence=0.97,
        method="COUNTERFACTUAL_REPLAY",
        evidence="replay flipped failure to ok",
        replay_supported=True,
        computed_at=computed_at,
    )


@pytest.mark.parametrize(
    ("computed_at", "ticks"),
    [
        (
            datetime(2026, 6, 4, 23, 45, tzinfo=timezone.utc),
            [
                datetime(2026, 6, 4, 23, 50, tzinfo=timezone.utc),
                datetime(2026, 6, 4, 23, 55, tzinfo=timezone.utc),
                datetime(2026, 6, 5, 0, 5, tzinfo=timezone.utc),
                datetime(2026, 6, 5, 1, 0, tzinfo=timezone.utc),
            ],
        ),
        (
            datetime(2026, 6, 4, 10, 0, tzinfo=timezone.utc),
            [
                datetime(2026, 6, 4, 10, 5, tzinfo=timezone.utc),
                datetime(2026, 6, 5, 0, 30, tzinfo=timezone.utc),
            ],
        ),
    ],
)
def test_replay_verified_scanner_dedups_across_utc_midnight(
    backend: DuckDBBackend,
    control: ControlPlane,
    project: str,
    computed_at: datetime,
    ticks: list[datetime],
) -> None:
    backend.write_causal_edges([_replay_edge(project, computed_at, "t-mid")])
    router = RecordingRouter()
    engine = AnomalyEngine(
        backend=backend,
        control=control,
        replay_scanner=ReplayVerifiedScanner(),
        router=router,
    )
    for tick in ticks:
        engine.evaluate(project_id=project, now=tick)
    assert len(control.list_insights(project_id=project)) == 1
    assert len(router.calls) == 1


# --------------------------------------------------------------------------- #
# Severity escalation + naive now
# --------------------------------------------------------------------------- #


class ScriptedDetector:
    name = "scripted"

    def __init__(self) -> None:
        self.severity: InsightSeverity = "notice"

    def __call__(
        self,
        *,
        signal_name: str,
        series: Sequence[float],
        baseline: Sequence[float] | None = None,
    ) -> list[Detection]:
        return [
            Detection(
                kind="trend_shift",
                severity=self.severity,
                signal_name=signal_name,
                baseline_value=0.0,
                current_value=1.0,
                confidence=0.9,
                summary=self.severity,
            )
        ]


def test_engine_persists_and_routes_severity_escalation_same_day(
    backend: DuckDBBackend, control: ControlPlane, project: str
) -> None:
    det = ScriptedDetector()
    router = RecordingRouter()
    engine = AnomalyEngine(
        backend=backend,
        control=control,
        detectors=[det],
        probes=[SignalProbe(name="sig", sql="SELECT 1.0 AS value")],
        router=router,
    )
    day = datetime(2026, 6, 5, tzinfo=timezone.utc)
    assert len(engine.evaluate(project_id=project, now=day + timedelta(hours=1))) == 1
    det.severity = "critical"
    assert len(engine.evaluate(project_id=project, now=day + timedelta(hours=4))) == 1
    sevs = sorted(r["severity"] for r in control.list_insights(project_id=project))
    assert sevs == ["critical", "notice"]
    assert [c["severity"] for c in router.calls] == ["notice", "critical"]
    # No de-escalation or repeat spam later the same day.
    later: tuple[InsightSeverity, ...] = ("warning", "critical")
    for sev in later:
        det.severity = sev
        assert engine.evaluate(project_id=project, now=day + timedelta(hours=6)) == []
    assert len(router.calls) == 2
    assert len(control.list_insights(project_id=project)) == 2


def test_engine_normalises_naive_now_to_utc(
    backend: DuckDBBackend, control: ControlPlane, project: str
) -> None:
    det = ScriptedDetector()
    engine = AnomalyEngine(
        backend=backend,
        control=control,
        detectors=[det],
        probes=[SignalProbe(name="sig", sql="SELECT 1.0 AS value")],
    )
    rows = engine.evaluate(project_id=project, now=datetime(2026, 6, 5, 1, 0))
    assert len(rows) == 1
    assert str(rows[0]["observed_at"]).endswith("+00:00")
