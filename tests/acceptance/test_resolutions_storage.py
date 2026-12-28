"""Accepted SPEC §16 resolutions in storage, cost and causal attribution.

Q-27 (scores key, cost rollup, history), Q-29 (judge fallback), Q-30 (one
STATIC edge per pair), Q-31 (re-runs replace), Q-41 (whole-trace summaries)
and Q-47 (Parquet partition encoding).

The ``backend`` fixture runs a test on DuckDB and, when
``HFAO_TEST_CLICKHOUSE_DSN`` is set, on a live ClickHouse.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterator, Sequence
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlparse

import duckdb
import pytest
from hfao.cli import _export_duckdb_parquet  # pyright: ignore[reportPrivateUsage]
from hfao.compute.causal import AttributionResult, attribute_failure, counterfactual
from hfao.compute.causal.counterfactual import DeterministicReplayDriver
from hfao.compute.causal.judge import (
    HFJudge,
    Judge,
    JudgeHypothesis,
    OpenAIJudge,
    select_usable_judge,
)
from hfao.config import HFAOConfig
from hfao.schema.causal import CausalEdge, Method
from hfao.schema.events import CostBreakdown, Observation, TokenUsage
from hfao.schema.scores import Score
from hfao.storage import StorageBackend
from hfao.storage.clickhouse_backend import ClickHouseBackend, parse_dsn
from hfao.storage.duckdb_backend import DuckDBBackend

_CH_DSN = os.environ.get("HFAO_TEST_CLICKHOUSE_DSN")
_DAY = datetime(2026, 4, 10, tzinfo=timezone.utc)


def _clickhouse() -> ClickHouseBackend:
    """A backend on a new database, named after the one in the DSN so that
    test runs given different databases of one server do not collide."""
    if not _CH_DSN:
        pytest.skip("HFAO_TEST_CLICKHOUSE_DSN not set")
    name = f"{parse_dsn(_CH_DSN)['database']}_resolutions"
    admin = ClickHouseBackend(_CH_DSN)
    _command(admin, f"DROP DATABASE IF EXISTS `{name}` SYNC")
    _command(admin, f"CREATE DATABASE `{name}`")
    admin.close()
    b = ClickHouseBackend(urlparse(_CH_DSN)._replace(path=f"/{name}").geturl())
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


def test_late_event_adds_to_purged_history(backend: StorageBackend) -> None:
    backend.write_events([_obs("a"), _obs("b")])
    _purge(backend, _DAY + timedelta(days=1))
    backend.write_events([_obs("late")])
    assert _costs(backend) == {_DAY.date(): (3.0, 30, 3)}  # Q-53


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


# --------------------------------------------------------------------------- #
# Q-30: one STATIC edge per (source, target)
# --------------------------------------------------------------------------- #

_LONG = "the customer balance is 4711 euros as of today"


def _multi_edge_trace() -> list[Observation]:
    """``root`` is o1's parent, hands off to it, and is quoted by its input."""
    return [
        _obs("root", type="AGENT", agent_id="a", handoff_target_agent_id="b", output=_LONG),
        _obs(
            "o1", at=_DAY + timedelta(hours=13), type="TOOL", agent_id="b",
            parent_observation_id="root", input=_LONG, status="error",
        ),
    ]


def test_stage1_returns_exactly_what_is_stored(backend: StorageBackend) -> None:
    backend.write_events(_multi_edge_trace())
    result = attribute_failure(
        backend, project_id="p1", trace_id="t1", config=HFAOConfig(),
        judge=_Judge("o1"),
    )
    [static] = [e for e in result.edges if e.method == "STATIC"]
    assert result.static_edge_count == 1
    # The strongest class wins and the evidence of all three is kept.
    assert (static.edge_type, static.confidence) == ("HANDOFF", 0.95)
    for part in ("handoff_target_agent_id", "arguments quote", "parent/child"):
        assert part in static.evidence
    assert sorted(
        (e.method, e.edge_type, e.evidence) for e in backend.get_causal_edges("p1", "t1")
    ) == sorted((e.method, e.edge_type, e.evidence) for e in result.edges)


# --------------------------------------------------------------------------- #
# Q-31: a re-run replaces, per method, what its stages produce
# --------------------------------------------------------------------------- #


class _Judge:
    """Blames the given observations; no arguments means it fails."""

    model = "scripted"

    def __init__(self, *blamed: str) -> None:
        self._blamed = blamed

    def attribute(
        self, observations: Sequence[Observation], candidates: Sequence[Observation]
    ) -> list[JudgeHypothesis]:
        if not self._blamed:
            raise RuntimeError("judge unreachable")
        return [JudgeHypothesis(o, 0.5, "because") for o in self._blamed]


def _attribute(b: StorageBackend, judge: Judge) -> AttributionResult:
    return attribute_failure(
        b, project_id="p1", trace_id="t1", config=HFAOConfig(), judge=judge
    )


def _stored(b: StorageBackend, method: str) -> set[str]:
    return {
        e.target_observation_id
        for e in b.get_causal_edges("p1", "t1")
        if e.method == method
    }


def test_rerun_replaces_hypotheses_but_a_skipped_judge_keeps_them(
    backend: StorageBackend,
) -> None:
    backend.write_events(_multi_edge_trace())
    _attribute(backend, _Judge("root"))
    _attribute(backend, _Judge("o1"))
    assert _stored(backend, "LLM_JUDGE") == {"o1"}

    # Stage 1 runs again and no longer finds an edge; the judge is down.
    backend.write_events(
        [_obs("root", event_version=2), _obs("o1", event_version=2, status="error",
                                             at=_DAY + timedelta(hours=13))]
    )
    assert _attribute(backend, _Judge()).skipped_judge is True
    assert _stored(backend, "STATIC") == set()
    assert _stored(backend, "LLM_JUDGE") == {"o1"}

    # Nor is an answer about nothing that exists one (Q-64).
    assert _attribute(backend, _Judge("no-such-span")).skipped_judge is True
    assert _stored(backend, "LLM_JUDGE") == {"o1"}


def _model(reply: Any) -> OpenAIJudge:
    """The real judge, with a client that answers ``reply``."""
    choice = SimpleNamespace(
        finish_reason="stop", message=SimpleNamespace(content=json.dumps(reply))
    )
    create = lambda **_: SimpleNamespace(choices=[choice])  # noqa: E731
    judge = OpenAIJudge(model="m")
    judge._client = SimpleNamespace(  # pyright: ignore[reportPrivateUsage]
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    return judge


def test_only_an_answer_about_what_the_judge_saw_replaces_hypotheses(
    backend: StorageBackend,
) -> None:
    """Q-64, on both databases."""
    backend.write_events(
        [
            _obs("root"),
            _obs("bad", parent_observation_id="root", status="error"),
            _obs("apart"),
        ]
    )

    def blame(*ids: str) -> dict[str, Any]:
        top = len(ids)
        return {
            "hypotheses": [
                {"observation_id": i, "confidence": 0.9 - n / top / 10, "reason": "r"}
                for n, i in enumerate(ids)
            ]
        }

    ghosts = [f"ghost{i}" for i in range(6)]
    for reply, skipped, stored in (
        (blame("bad"), False, {"bad"}),
        ({}, True, {"bad"}),
        ({"hypotheses": None}, True, {"bad"}),
        (blame(*ghosts), True, {"bad"}),
        (blame("apart"), True, {"bad"}),  # real, but not in the prompt
        (blame("root"), False, {"root"}),  # an ancestor in the prompt
        (blame(*ghosts, "bad"), False, {"bad"}),  # not pushed out
        (blame("apart", "root"), False, {"root"}),
        ({"hypotheses": []}, False, set[str]()),
    ):
        result = _attribute(backend, _model(reply))
        assert (result.skipped_judge, _stored(backend, "LLM_JUDGE")) == (skipped, stored), reply
    # A judge that the caller wrote may look at the whole trace.
    assert _attribute(backend, _Judge("apart")).skipped_judge is False
    assert _stored(backend, "LLM_JUDGE") == {"apart"}


def test_rerun_without_a_replay_keeps_verified_edges(
    backend: StorageBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(counterfactual, "_DRIVERS", {})
    meta = {"framework": "langgraph", "langgraph.thread_id": "th"}
    backend.write_events(
        [_obs("root"), _obs("o1", parent_observation_id="root", status="error", metadata=meta)]
    )
    counterfactual.register_driver(DeterministicReplayDriver(flips={"o1": True}))
    _attribute(backend, _Judge("o1"))
    assert _stored(backend, "COUNTERFACTUAL_REPLAY") == {"o1"}

    counterfactual.clear_drivers()  # e.g. a process without the framework
    _attribute(backend, _Judge("o1"))
    assert _stored(backend, "COUNTERFACTUAL_REPLAY") == {"o1"}
    counterfactual.register_driver(DeterministicReplayDriver(raises_for={"o1"}))
    _attribute(backend, _Judge("o1"))
    assert _stored(backend, "COUNTERFACTUAL_REPLAY") == {"o1"}

    counterfactual.register_driver(DeterministicReplayDriver())  # replayed, no flip
    _attribute(backend, _Judge("o1"))
    assert _stored(backend, "COUNTERFACTUAL_REPLAY") == set()


def _edge(target: str, method: Method = "STATIC", **kw: Any) -> CausalEdge:
    return CausalEdge(
        **{
            "project_id": "p1",
            "trace_id": "t1",
            "source_observation_id": "s",
            "target_observation_id": target,
            "edge_type": "DATAFLOW",
            "confidence": 0.5,
            "method": method,
            "evidence": "",
            "replay_supported": False,
            "computed_at": _DAY,
            **kw,
        }
    )


def test_replace_causal_edges_scope(backend: StorageBackend) -> None:
    backend.write_causal_edges(
        [
            _edge("a"), _edge("b"), _edge("a", "LLM_JUDGE"),
            _edge("a", trace_id="t2"), _edge("a", project_id="p2"),
        ]
    )
    # An older computed_at must still win over the rows it replaces.
    new = _edge("a", confidence=0.9, computed_at=_DAY - timedelta(days=40))
    assert backend.replace_causal_edges("p1", "t1", [new], ["STATIC"]) == 1
    got = {(e.target_observation_id, e.method): e for e in backend.get_causal_edges("p1", "t1")}
    assert set(got) == {("a", "STATIC"), ("a", "LLM_JUDGE")}
    assert got["a", "STATIC"].confidence == pytest.approx(0.9)
    assert len(backend.get_causal_edges("p1", "t2")) == 1
    assert len(backend.get_causal_edges("p2", "t1")) == 1

    assert backend.replace_causal_edges("p1", "t1", [], []) == 0  # nothing ran
    assert len(backend.get_causal_edges("p1", "t1")) == 2
    assert backend.replace_causal_edges("p1", "t1", [], ["STATIC", "LLM_JUDGE"]) == 0
    assert backend.get_causal_edges("p1", "t1") == []


@pytest.mark.parametrize(
    "stray",
    [_edge("a", project_id="p2"), _edge("a", trace_id="t2"), _edge("a", "LLM_JUDGE")],
)
def test_replace_causal_edges_rejects_edges_outside_its_scope(
    backend: StorageBackend, stray: CausalEdge
) -> None:
    backend.write_causal_edges([_edge("kept")])
    with pytest.raises(ValueError, match="outside"):
        backend.replace_causal_edges("p1", "t1", [stray], ["STATIC"])
    assert len(backend.get_causal_edges("p1", "t1")) == 1


def test_duckdb_replace_is_atomic() -> None:
    b = DuckDBBackend(":memory:")
    b.init_schema()
    b.write_causal_edges([_edge("kept")])
    bad = _edge("new", confidence="not a number")
    with pytest.raises(duckdb.Error):
        b.replace_causal_edges("p1", "t1", [bad], ["STATIC"])
    assert _stored(b, "STATIC") == {"kept"}


# --------------------------------------------------------------------------- #
# Q-41: the filter selects traces, the summary covers the whole trace
# --------------------------------------------------------------------------- #


@pytest.fixture
def traces(backend: StorageBackend) -> StorageBackend:
    """t0 (ok), t1 and t2 (one failing span of three), newest last."""
    for i in range(3):
        at = _DAY + timedelta(hours=i)
        fail = "error" if i else "ok"
        backend.write_events(
            [
                _obs(f"a{i}", f"t{i}", at=at, status="ok"),
                _obs(f"b{i}", f"t{i}", at=at + timedelta(minutes=1), status=fail, cost=2.0),
                _obs(f"c{i}", f"t{i}", at=at + timedelta(minutes=9), status="ok",
                     user_id="alice" if i == 1 else None),
            ]
        )
    backend.write_events([_obs("x", "t1", project="p2", status="error")])
    return backend


def _summary(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row["trace_id"], int(row["span_count"]), int(row["total_tokens"]),
        row["total_cost_usd"], row["has_error"],
        (row["last_end"] - row["first_start"]).total_seconds(),
    )


def test_where_selects_traces_and_summary_is_complete(traces: StorageBackend) -> None:
    unfiltered = {r["trace_id"]: r for r in traces.list_traces("p1")}
    assert _summary(unfiltered["t1"]) == ("t1", 3, 30, 4.0, True, 541.0)
    for where, want in (
        ("status = 'error'", ["t2", "t1"]),
        ("status = 'ok'", ["t2", "t1", "t0"]),
        ("user_id = 'alice'", ["t1"]),
        ("total_cost_usd > 1.5 AND total_tokens = 10", ["t2", "t1", "t0"]),
        ("status = 'nope'", []),
        ("end_time > NULL", []),
    ):
        rows = traces.list_traces("p1", where_sql=where)
        assert [r["trace_id"] for r in rows] == want, where
        assert [_summary(r) for r in rows] == [_summary(unfiltered[t]) for t in want]


def test_where_limit_and_offset_page_over_matching_traces(traces: StorageBackend) -> None:
    pages = [
        [r["trace_id"] for r in traces.list_traces(
            "p1", where_sql="status = 'error'", limit=1, offset=i)]
        for i in range(3)
    ]
    assert pages == [["t2"], ["t1"], []]


def test_where_sees_only_the_latest_version(traces: StorageBackend) -> None:
    traces.write_events(
        [_obs("b1", "t1", at=_DAY + timedelta(hours=1, minutes=1), status="ok",
              cost=7.0, event_version=2)]
    )
    rows = traces.list_traces("p1", where_sql="status = 'error'")
    assert [r["trace_id"] for r in rows] == ["t2"]
    [row] = traces.list_traces("p1", where_sql="user_id = 'alice'")
    assert _summary(row) == ("t1", 3, 30, 9.0, False, 541.0)


# --------------------------------------------------------------------------- #
# Q-47: Parquet partition of a project id with special characters
# --------------------------------------------------------------------------- #

_IDS = [
    "org/app", "org/a", "org%2Fapp", "..", "../../up", "a=b", "a b+c", "50%", "größe/日本",
    "it's", "a\\b", "plain-id_1.2~x",
]


def test_parquet_partition_round_trips_any_project_id(tmp_path: Path) -> None:
    b = DuckDBBackend(":memory:")
    b.init_schema()
    b.write_events([_obs(f"o{i}", project=pid) for i, pid in enumerate(_IDS)])
    for pid in _IDS:
        [shard] = _export_duckdb_parquet(
            b, pid, _DAY, _DAY + timedelta(days=1), tmp_path, now=_DAY + timedelta(days=2)
        )
        # One directory level, inside the output directory.
        assert shard.resolve().parents[5] == tmp_path.resolve(), pid
    # ``hive_partitioning`` overrides the column with the decoded path value.
    con = duckdb.connect()
    con.execute("CREATE TABLE ids AS SELECT unnest(?::VARCHAR[]) AS project_id", [_IDS])
    got = con.execute(
        f"SELECT project_id, observation_id FROM read_parquet("
        f"'{tmp_path}/*/*/*/*/*/*.parquet', hive_partitioning = true)"
    ).fetchall()
    assert sorted(got) == sorted((pid, f"o{i}") for i, pid in enumerate(_IDS))
    # DuckDB's own partitioned writer picks the same directory names.
    con.execute(f"COPY (SELECT project_id, 1 AS x FROM ids) TO '{tmp_path}/duck' "
                "(FORMAT PARQUET, PARTITION_BY (project_id))")
    ours = {p.name for p in tmp_path.glob("project_id=*")}
    assert ours == {p.name for p in (tmp_path / "duck").iterdir()}
    assert {"project_id=org%2Fapp", "project_id=plain-id_1.2~x"} <= ours
