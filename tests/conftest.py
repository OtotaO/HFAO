import os
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml


def _override(loader: yaml.SafeLoader, node: yaml.Node) -> object:
    """Compose's ``!override`` tag, which PyYAML does not know."""
    plain = yaml.SequenceNode("tag:yaml.org,2002:seq", node.value)
    return loader.construct_object(plain, deep=True)


yaml.SafeLoader.add_constructor("!override", _override)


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


@pytest.fixture
def redis_url() -> Iterator[str]:
    """The live test Redis, with the ingest streams empty."""
    url = os.environ.get("HFAO_TEST_REDIS_URL")
    if not url:
        pytest.skip("HFAO_TEST_REDIS_URL not set")
    redis = pytest.importorskip("redis")
    client: Any = redis.Redis.from_url(url)
    streams = ("hfao:ingest", "hfao:messages", "hfao:dlq")
    client.delete(*streams)
    yield url
    client.delete(*streams)
    client.close()
