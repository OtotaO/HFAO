import os
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest


@pytest.fixture
def tmp_hfao_dir(tmp_path: Path) -> Path:
    d = tmp_path / "hfao"
    d.mkdir()
    return d


@pytest.fixture
def postgres_dsn() -> Iterator[str]:
    """A DSN whose search_path is a fresh schema of the live test Postgres."""
    base = os.environ.get("HFAO_TEST_POSTGRES_DSN")
    if not base:
        pytest.skip("HFAO_TEST_POSTGRES_DSN is not set")
    psycopg = pytest.importorskip("psycopg")
    schema = f"t_{uuid.uuid4().hex}"
    with psycopg.connect(base, autocommit=True) as con:
        con.execute(f"CREATE SCHEMA {schema}")
        sep = "&" if "?" in base else "?"
        yield f"{base}{sep}options=-csearch_path%3D{schema}"
        con.execute(f"DROP SCHEMA {schema} CASCADE")


@pytest.fixture(params=["sqlite", "postgres"])
def control_dsn(request: pytest.FixtureRequest, tmp_path: Path) -> str:
    """An empty control plane on each backend §6.1 names (§16 Q-26)."""
    if request.param == "postgres":
        return request.getfixturevalue("postgres_dsn")
    return f"sqlite:///{tmp_path / 'cp.db'}"
