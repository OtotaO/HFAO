"""Accepted SPEC §16 resolutions in storage, cost and causal attribution.

Q-27 (scores key, cost rollup, history), Q-29 (judge fallback), Q-30 (one
STATIC edge per pair), Q-31 (re-runs replace), Q-41 (whole-trace summaries)
and Q-47 (Parquet partition encoding).

The ``backend`` fixture runs a test on DuckDB and, when
``HFAO_TEST_CLICKHOUSE_DSN`` is set, on a live ClickHouse.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from datetime import date, datetime, timedelta, timezone
from typing import Any
from urllib.parse import urlparse

import pytest
from hfao.compute.causal import attribute_failure
from hfao.compute.causal.judge import HFJudge, select_usable_judge
from hfao.config import HFAOConfig
from hfao.schema.events import CostBreakdown, Observation, TokenUsage
from hfao.schema.scores import Score
from hfao.storage import StorageBackend
from hfao.storage.clickhouse_backend import ClickHouseBackend
from hfao.storage.duckdb_backend import DuckDBBackend

_CH_DSN = os.environ.get("HFAO_TEST_CLICKHOUSE_DSN")
_DAY = datetime(2026, 4, 10, tzinfo=timezone.utc)


def _clickhouse() -> ClickHouseBackend:
    """A backend on a new database of its own."""
    if not _CH_DSN:
        pytest.skip("HFAO_TEST_CLICKHOUSE_DSN not set")
    admin = ClickHouseBackend(_CH_DSN)
    _command(admin, "DROP DATABASE IF EXISTS hfao_resolutions SYNC")
    _command(admin, "CREATE DATABASE hfao_resolutions")
    admin.close()
    b = ClickHouseBackend(urlparse(_CH_DSN)._replace(path="/hfao_resolutions").geturl())
    b.init_schema()
    return b


def _command(b: ClickHouseBackend, sql: str) -> None:
    client: Any = b._client  # pyright: ignore[reportPrivateUsage]
    client.command(sql, settings={"mutations_sync": 1})


@pytest.fixture
def ch() -> Iterator[ClickHouseBackend]:
    b = _clickhouse()
    yield b
    b.close()


@pytest.fixture(params=["duckdb", "clickhouse"])
def backend(request: pytest.FixtureRequest) -> Iterator[StorageBackend]:
    b: StorageBackend
    if request.param == "clickhouse":
        b = _clickhouse()
    else:
        b = DuckDBBackend(":memory:")
        b.init_schema()
    yield b
    b.close()


def _obs(
    oid: str,
    trace: str = "t1",
    *,
    at: datetime = _DAY + timedelta(hours=12),
    project: str = "p1",
    cost: float = 1.0,
    **kw: Any,
) -> Observation:
    return Observation(
        **{
            "project_id": project,
            "trace_id": trace,
            "observation_id": oid,
            "name": "step",
            "type": "GENERATION",
            "start_time": at,
            "end_time": at + timedelta(seconds=1),
            "ingested_at": at,
            "model": "m1",
            "usage": TokenUsage(total_tokens=10),
            "cost": CostBreakdown(total_cost_usd=cost),
            "event_version": 1,
            **kw,
        }
    )


# --------------------------------------------------------------------------- #
# Q-27: scores key, cost rollup, history
# --------------------------------------------------------------------------- #


def _costs(
    b: StorageBackend, project: str = "p1", by: str = "date"
) -> dict[Any, tuple[float, int, int]]:
    """``{key: (cost, tokens, calls)}`` after a refresh."""
    b.refresh_cost_rollup()
    rows = b.cost_rollup(
        project,
        date_from=_DAY - timedelta(days=30),
        date_to=_DAY + timedelta(days=30),
        group_by=[by],
    )
    return {
        r[by]: (r["total_cost_usd"], int(r["total_tokens"]), int(r["call_count"]))
        for r in rows
    }


def _purge(b: StorageBackend, before: datetime, project: str = "p1") -> dict[str, int]:
    """``purge_old`` and, on ClickHouse, wait for its background mutations."""
    counts = b.purge_old(project, before=before)
    if isinstance(b, ClickHouseBackend):
        _command(b, "ALTER TABLE events DELETE WHERE 0")
    return counts


def test_same_named_scores_within_an_hour_are_both_kept(backend: StorageBackend) -> None:
    def score(value: float, minute: int) -> Score:
        return Score(
            project_id="p1", trace_id="t1", observation_id="o1", name="quality",
            value=value, source="API", timestamp=_DAY + timedelta(minutes=minute),
        )

    backend.write_scores([score(0.1, 1)])
    backend.write_scores([score(0.9, 2)])
    backend.write_scores([score(0.9, 2)])  # an exact re-send is still one score
    assert sorted(s.value or 0 for s in backend.get_scores("p1", "t1")) == [0.1, 0.9]


# The migration published for installs whose table predates the new key.
_SCORES_MIGRATION = (
    "CREATE TABLE scores_new AS scores ENGINE = ReplacingMergeTree(event_version) "
    "PARTITION BY toYYYYMM(timestamp) ORDER BY (project_id, "
    "toStartOfHour(timestamp), trace_id, observation_id, name, timestamp)",
    "INSERT INTO scores_new SELECT * FROM scores",
    "EXCHANGE TABLES scores AND scores_new",
    "DROP TABLE scores_new",
)


def _scores_key(b: ClickHouseBackend) -> str:
    client: Any = b._client  # pyright: ignore[reportPrivateUsage]
    return str(
        client.query(
            "SELECT sorting_key FROM system.tables "
            "WHERE database = currentDatabase() AND name = 'scores'"
        ).result_rows[0][0]
    )


def test_old_clickhouse_scores_table_keeps_working_and_migrates(
    ch: ClickHouseBackend,
) -> None:
    new_key = _scores_key(ch)
    assert new_key.endswith("name, timestamp")
    old_key = new_key.removesuffix(", timestamp")
    _command(ch, _SCORES_MIGRATION[0].replace("name, timestamp)", "name)"))
    _command(ch, "EXCHANGE TABLES scores AND scores_new")
    _command(ch, "DROP TABLE scores_new")
    assert _scores_key(ch) == old_key

    ch.init_schema()  # an upgraded server starts against the old table
    assert _scores_key(ch) == old_key
    kept = Score(
        project_id="p1", trace_id="t1", name="quality", value=0.5, source="API",
        timestamp=_DAY,
    )
    ch.write_scores([kept])
    for stmt in _SCORES_MIGRATION:
        _command(ch, stmt)
    assert _scores_key(ch) == new_key
    assert [s.value for s in ch.get_scores("p1", "t1")] == [0.5]


def test_cost_counts_only_the_latest_event_version(backend: StorageBackend) -> None:
    backend.write_events([_obs("o1", cost=1.0), _obs("o2", cost=5.0, model="m2")])
    assert set(_costs(backend, by="model")) == {"m1", "m2"}
    # The new version moves o2 to m1: the m2 row must disappear.
    backend.write_events([_obs("o2", cost=2.0, event_version=2)])
    assert _costs(backend, by="model") == {"m1": (3.0, 20, 2)}
    assert _costs(backend) == {_DAY.date(): (3.0, 20, 2)}


def test_cost_history_survives_retention(backend: StorageBackend) -> None:
    old, kept = _DAY - timedelta(days=5), _DAY
    backend.write_events([_obs("a", at=old), _obs("b", at=old), _obs("c", at=kept)])
    backend.write_events([_obs("a", at=old, cost=4.0, event_version=2)])
    backend.write_events([_obs("x", at=old, project="p2", cost=9.0)])
    # No refresh before the purge: it must not lose what was never rolled up.
    assert _purge(backend, _DAY - timedelta(days=1))["events"] >= 2
    assert backend.get_trace("p1", "t1")[0].observation_id == "c"

    want = {old.date(): (5.0, 20, 2), kept.date(): (1.0, 10, 1)}
    assert _costs(backend) == want
    # Dates still hot stay exact, and other projects are untouched.
    backend.write_events([_obs("c", at=kept, cost=0.5, event_version=2)])
    assert _costs(backend) == {**want, kept.date(): (0.5, 10, 1)}
    assert _costs(backend, "p2") == {old.date(): (9.0, 10, 1)}


def test_half_purged_date_keeps_its_complete_cost(backend: StorageBackend) -> None:
    day: date = _DAY.date()
    backend.write_events(
        [
            _obs("am", at=_DAY + timedelta(hours=3), model="m1"),
            _obs("pm", at=_DAY + timedelta(hours=20), cost=2.0, model="m2"),
        ]
    )
    want = {day: (3.0, 20, 2)}
    assert _costs(backend) == want
    assert _purge(backend, _DAY + timedelta(hours=12))["events"] == 1
    assert [o.observation_id for o in backend.get_trace("p1", "t1")] == ["pm"]
    assert _costs(backend) == want
    # The next pass takes the rest of the day; nothing is added or lost.
    assert _purge(backend, _DAY + timedelta(hours=36))["events"] == 1
    assert _purge(backend, _DAY + timedelta(hours=36))["events"] == 0
    assert _costs(backend) == want
    assert _costs(backend, by="model") == {"m1": (1.0, 10, 1), "m2": (2.0, 10, 1)}


def test_late_event_does_not_replace_purged_history(backend: StorageBackend) -> None:
    backend.write_events([_obs("a"), _obs("b")])
    _purge(backend, _DAY + timedelta(days=1))
    backend.write_events([_obs("late")])
    assert _costs(backend) == {_DAY.date(): (2.0, 20, 2)}


def test_saved_history_is_not_visible_as_another_project(ch: ClickHouseBackend) -> None:
    ch.write_events([_obs("a")])
    _purge(ch, _DAY + timedelta(days=1))
    rows = ch.execute_readonly_sql(
        "p1", "SELECT project_id, sum(call_count) AS n FROM cost_daily_mv GROUP BY 1"
    )
    assert rows == [{"project_id": "p1", "n": 1}]


def test_history_purged_before_the_upgrade_comes_from_the_view(
    ch: ClickHouseBackend,
) -> None:
    """Dates an older release purged were never saved; the view has them."""
    ch.write_events([_obs("a"), _obs("b", at=_DAY + timedelta(days=2))])
    _command(ch, "ALTER TABLE events DELETE WHERE observation_id = 'a'")
    assert set(_costs(ch)) == {_DAY.date(), (_DAY + timedelta(days=2)).date()}


# --------------------------------------------------------------------------- #
# Q-29: judge fallback when providers are missing
# --------------------------------------------------------------------------- #


@pytest.fixture
def hf_only(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """No Anthropic or OpenAI key; a Hugging Face token is present."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    return monkeypatch


@pytest.mark.parametrize("model_env", [None, "claude-haiku-4-5"])
def test_hf_rung_needs_an_explicit_model(
    hf_only: pytest.MonkeyPatch, model_env: str | None
) -> None:
    """The compose files always export the default model; it is not a choice."""
    if model_env is None:
        hf_only.delenv("HFAO_JUDGE_MODEL", raising=False)
    else:
        hf_only.setenv("HFAO_JUDGE_MODEL", model_env)
    for provider in ("anthropic", "openai", "hf"):
        hf_only.setenv("HFAO_JUDGE_PROVIDER", provider)
        assert select_usable_judge(HFAOConfig.from_env()) is None


def test_hf_rung_is_the_last_fallback_with_the_explicit_model(
    hf_only: pytest.MonkeyPatch,
) -> None:
    hf_only.setenv("HFAO_JUDGE_MODEL", "Qwen/Qwen3-8B")
    judge = select_usable_judge(HFAOConfig.from_env())
    assert isinstance(judge, HFJudge)
    assert judge.model == "Qwen/Qwen3-8B"


def test_no_provider_skips_stage3_without_stub_edges(
    hf_only: pytest.MonkeyPatch, backend: StorageBackend, caplog: pytest.LogCaptureFixture
) -> None:
    hf_only.delenv("HFAO_JUDGE_MODEL", raising=False)
    backend.write_events([_obs("root"), _obs("o1", parent_observation_id="root", status="error")])
    with caplog.at_level(logging.WARNING):
        result = attribute_failure(
            backend, project_id="p1", trace_id="t1", config=HFAOConfig.from_env()
        )
    assert result.skipped_judge is True
    assert "no judge provider is available" in caplog.text
    assert {e.method for e in backend.get_causal_edges("p1", "t1")} == {"STATIC"}
