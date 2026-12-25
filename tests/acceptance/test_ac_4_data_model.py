"""AC §4 — canonical data model acceptance tests (SPEC §4.6).

§4.6 names eight tests; ``test_body_offload_at_64kb`` lives in
``test_ac_6_body_offload.py``. The ClickHouse tests need a live server
(``HFAO_TEST_CLICKHOUSE_DSN``) and skip without one, like the rest of the
ClickHouse suite.
"""

import os
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import duckdb
import msgspec
import pytest
from hfao.cli import _export_duckdb_parquet  # pyright: ignore[reportPrivateUsage]
from hfao.schema.causal import CausalEdge
from hfao.schema.events import CostBreakdown, Observation, TokenUsage, ToolCall
from hfao.schema.scores import Score
from hfao.storage.duckdb_backend import DuckDBBackend

_DDL_DIR = Path(__file__).resolve().parents[2] / "packages" / "hfao" / "storage" / "ddl"
_CH_DSN = os.environ.get("HFAO_TEST_CLICKHOUSE_DSN")
_T0 = datetime(2026, 4, 1, 12, 0, 0, tzinfo=timezone.utc)


def _full_obs(*, event_version: int = 1, status: str = "ok") -> Observation:
    return Observation(
        project_id="p1",
        trace_id="t1",
        observation_id="o1",
        parent_observation_id="o0",
        session_id="s1",
        user_id="u1",
        release="1.2.3",
        name="chat",
        type="GENERATION",
        start_time=_T0,
        end_time=_T0 + timedelta(milliseconds=250),
        duration_ms=250,
        status=status,  # type: ignore[arg-type] — literal passed through
        status_message="boom" if status == "error" else None,
        input='[{"role":"user","content":"hi"}]',
        output='[{"role":"assistant","content":"hello"}]',
        model="gpt-4o",
        model_parameters={"temperature": "0.2"},
        usage=TokenUsage(
            prompt_tokens=10,
            completion_tokens=5,
            cache_read_tokens=2,
            cache_creation_tokens=1,
            total_tokens=15,
        ),
        cost=CostBreakdown(input_cost_usd=0.01, output_cost_usd=0.02, total_cost_usd=0.03),
        tool_definitions={"search": '{"type":"function"}'},
        tool_calls=[
            ToolCall(id="c1", name="search", arguments='{"q":"x"}', result="r", error=None)
        ],
        tool_call_names=["search"],
        agent_id="a1",
        agent_role="planner",
        handoff_target_agent_id="a2",
        prompt_name="summarise",
        prompt_version=3,
        prompt_label="production",
        metadata={"k": "v"},
        tags=["t"],
        event_version=event_version,
        ingested_at=_T0,
    )


def test_msgspec_struct_roundtrip() -> None:
    obs = _full_obs()
    decoded = msgspec.json.decode(msgspec.json.encode(obs), type=Observation)
    assert decoded == obs
    assert decoded.usage.cache_read_tokens == 2
    assert decoded.cost.total_cost_usd == pytest.approx(0.03)
    assert decoded.tool_calls[0] == ToolCall(
        id="c1", name="search", arguments='{"q":"x"}', result="r"
    )
    # msgpack is the buffer/DLQ wire format (§7.2): it must round-trip too.
    assert msgspec.msgpack.decode(msgspec.msgpack.encode(obs), type=Observation) == obs

    score = Score(
        project_id="p1",
        trace_id="t1",
        observation_id=None,
        name="quality",
        value=0.8,
        source="LLM_JUDGE",
        judge_model="m",
        calibration_bias=-0.05,
        timestamp=_T0,
        eval_run_id="er_1",
    )
    assert msgspec.json.decode(msgspec.json.encode(score), type=Score) == score

    edge = CausalEdge(
        project_id="p1",
        trace_id="t1",
        source_observation_id="o1",
        target_observation_id="o2",
        edge_type="HANDOFF",
        confidence=0.75,
        method="STATIC",
        evidence="handoff",
        replay_supported=True,
        judge_model=None,
        computed_at=_T0,
    )
    assert msgspec.json.decode(msgspec.json.encode(edge), type=CausalEdge) == edge


def test_duckdb_ddl_applies_clean(tmp_path: Path) -> None:
    db_path = str(tmp_path / "test.duckdb")
    con = duckdb.connect(db_path)
    ddl = (_DDL_DIR / "duckdb.sql").read_text()
    con.execute(ddl)
    # Applying twice is idempotent (init_schema runs on every start).
    con.execute(ddl)
    tables = con.execute("SHOW TABLES").fetchall()
    table_names = [t[0] for t in tables]
    assert "events" in table_names
    assert "scores" in table_names
    assert "causal_edges" in table_names
    assert "cost_daily" in table_names
    con.close()


def test_clickhouse_ddl_syntax() -> None:
    """Offline guard; the live check is test_clickhouse_ddl_applies_clean."""
    content = (_DDL_DIR / "clickhouse.sql").read_text()
    assert "CREATE TABLE IF NOT EXISTS events" in content


@pytest.fixture
def ch() -> Iterator[Any]:  # noqa: ANN401 — ClickHouseBackend, imported lazily
    if not _CH_DSN:
        pytest.skip("HFAO_TEST_CLICKHOUSE_DSN not set")
    from hfao.storage.clickhouse_backend import ClickHouseBackend  # noqa: PLC0415

    b = ClickHouseBackend(_CH_DSN)
    b.init_schema()
    client: Any = b._client  # pyright: ignore[reportPrivateUsage]
    for t in ("events", "scores", "causal_edges", "cost_daily_mv"):
        client.command(f"TRUNCATE TABLE IF EXISTS {t}")
    try:
        yield b
    finally:
        b.close()


def test_clickhouse_ddl_applies_clean(ch: Any) -> None:  # noqa: ANN401
    """§4.6: clickhouse.sql applies against a live server (twice)."""
    ch.init_schema()  # second apply must be idempotent
    client: Any = ch._client  # pyright: ignore[reportPrivateUsage]
    names = {
        r[0]
        for r in client.query(
            "SELECT name FROM system.tables WHERE database = currentDatabase()"
        ).result_rows
    }
    assert {"events", "scores", "causal_edges", "cost_daily_mv"} <= names


def test_parquet_schema_matches_struct(tmp_path: Path) -> None:
    """§4.4 / §4.6: exported shards carry exactly the ``events`` columns.

    Goes through the CLI partition path (closed hours only) and checks the
    shard's (name, type) list equals ``DESCRIBE events`` — no helper
    columns such as the ``events_current`` ``rn`` leak in — and that the
    stored row decodes back to the struct that was written.
    """
    b = DuckDBBackend(":memory:")
    b.init_schema()
    obs = _full_obs()
    b.write_events([obs])
    shards = _export_duckdb_parquet(
        b,
        "p1",
        _T0 - timedelta(hours=1),
        _T0 + timedelta(hours=2),
        tmp_path,
        now=_T0 + timedelta(days=1),
    )
    assert [s.relative_to(tmp_path).as_posix() for s in shards] == [
        "project_id=p1/year=2026/month=04/day=01/hour=12/part-0.parquet"
    ]
    con: Any = b._con  # pyright: ignore[reportPrivateUsage]
    events_cols = [(r[0], r[1]) for r in con.execute("DESCRIBE events").fetchall()]

    check = duckdb.connect(":memory:")
    shard_cols = [
        (r[0], r[1])
        for r in check.execute(
            f"DESCRIBE SELECT * FROM read_parquet('{shards[0].as_posix()}', "
            "hive_partitioning = false)"
        ).fetchall()
    ]
    assert shard_cols == events_cols
    assert "rn" not in {n for n, _ in shard_cols}

    # Every canonical Observation field is represented (usage / cost are
    # flattened into their §4.5 columns).
    flattened = (
        (set(Observation.__struct_fields__) - {"usage", "cost"})
        | set(TokenUsage.__struct_fields__)
        | set(CostBreakdown.__struct_fields__)
    )
    assert {n for n, _ in shard_cols} == flattened

    # Round-trip: re-import the shard and read the struct back. The backend
    # runs with external access disabled (§13.5), so the shard is loaded
    # into a DuckDB file on a plain connection and the backend reopens it.
    db = tmp_path / "reimport.duckdb"
    loader = duckdb.connect(str(db))
    loader.execute((_DDL_DIR / "duckdb.sql").read_text())
    loader.execute(
        f"INSERT INTO events SELECT * FROM read_parquet('{shards[0].as_posix()}', "
        "hive_partitioning = false)"
    )
    loader.close()
    b2 = DuckDBBackend(str(db))
    b2.init_schema()
    [back] = b2.get_trace("p1", "t1")
    b2.close()
    # Same struct as the live backend returns for the row it exported.
    assert back == b.get_trace("p1", "t1")[0]
    assert back.tool_calls == obs.tool_calls
    assert back.usage == obs.usage and back.cost == obs.cost

    # The still-open hour is never exported.
    assert (
        _export_duckdb_parquet(
            b,
            "p1",
            _T0,
            _T0 + timedelta(hours=2),
            tmp_path / "open",
            now=_T0 + timedelta(minutes=30),
        )
        == []
    )


def test_event_version_dedup_duckdb() -> None:
    b = DuckDBBackend(":memory:")
    b.init_schema()
    b.write_events([_full_obs(event_version=2, status="error")])
    b.write_events([_full_obs(event_version=1, status="ok")])  # late, older
    [got] = b.get_trace("p1", "t1")
    assert got.event_version == 2
    assert got.status == "error"


def test_event_version_dedup_clickhouse(ch: Any) -> None:  # noqa: ANN401
    ch.write_events([_full_obs(event_version=2, status="error")])
    ch.write_events([_full_obs(event_version=1, status="ok")])
    [got] = ch.get_trace("p1", "t1")
    assert got.event_version == 2
    assert got.status == "error"


def test_no_null_in_pk() -> None:
    """§4.5: no primary-key column ever stores NULL; optional ids use ''."""
    content = (_DDL_DIR / "duckdb.sql").read_text()
    assert "project_id              VARCHAR NOT NULL" in content
    assert "trace_id                VARCHAR NOT NULL" in content
    assert "observation_id          VARCHAR NOT NULL" in content
    assert "event_version           BIGINT NOT NULL" in content

    b = DuckDBBackend(":memory:")
    b.init_schema()
    b.write_events(
        [
            Observation(
                project_id="p1",
                trace_id="t1",
                observation_id="o1",
                name="x",
                type="SPAN",
                start_time=_T0,
                ingested_at=_T0,
            )
        ]
    )
    b.write_scores(
        [
            Score(
                project_id="p1",
                trace_id="t1",
                observation_id=None,
                name="trace-level",
                value=1.0,
                source="EXTERNAL",
                timestamp=_T0,
            )
        ]
    )
    con: Any = b._con  # pyright: ignore[reportPrivateUsage]
    pk_cols: dict[str, list[str]] = {}
    for table in ("events", "scores", "causal_edges", "cost_daily"):
        rows = con.execute(
            "SELECT constraint_column_names FROM duckdb_constraints() "
            "WHERE table_name = ? AND constraint_type = 'PRIMARY KEY'",
            [table],
        ).fetchall()
        assert rows, f"{table} has no primary key"
        pk_cols[table] = list(rows[0][0])
        nullable = con.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name = ? AND is_nullable = 'YES'",
            [table],
        ).fetchall()
        assert not set(pk_cols[table]) & {r[0] for r in nullable}, table
    for col in pk_cols["scores"]:
        [(n,)] = con.execute(f"SELECT count(*) FROM scores WHERE {col} IS NULL").fetchall()
        assert n == 0, col
    [(stored,)] = con.execute("SELECT observation_id FROM scores").fetchall()
    assert stored == ""
