"""The cockpit reads offloaded bodies back (SPEC §6.6)."""

from __future__ import annotations

import importlib
import shutil
import sys
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from hfao.ingest.body_offload import BodyOffloader, LocalBodyStore, read_body_start
from hfao.schema.events import Observation

START = datetime(2026, 12, 1, tzinfo=timezone.utc)


@pytest.fixture
def cockpit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    monkeypatch.setenv("HFAO_DUCKDB_PATH", str(tmp_path / "hfao.duckdb"))
    monkeypatch.setenv("HFAO_BODIES_PATH", str(tmp_path / "bodies"))
    monkeypatch.setenv("HFAO_PROJECT", "bodies")
    monkeypatch.setenv("HFAO_BACKEND", "duckdb")
    monkeypatch.setenv("HFAO_CONTROL_PLANE_DSN", f"sqlite:///{tmp_path / 'control.db'}")
    sys.modules.pop("apps.cockpit.cockpit", None)
    yield importlib.import_module("apps.cockpit.cockpit")
    sys.modules.pop("apps.cockpit.cockpit", None)


def _store(tmp_path: Path, *, input_text: str, output_text: str) -> Observation:
    from hfao.cli import _open_backend
    from hfao.config import HFAOConfig

    obs = BodyOffloader(LocalBodyStore(tmp_path / "bodies"), threshold_bytes=64 * 1024).offload(
        Observation(
            project_id="bodies",
            trace_id="t1",
            observation_id="o1",
            type="GENERATION",
            name="chat",
            start_time=START,
            end_time=START,
            ingested_at=START,
            event_version=1,
            input=input_text,
            output=output_text,
        )
    )
    with _open_backend(HFAOConfig.from_env()) as backend:
        backend.write_events([obs])
    return obs


def _chat(cockpit: Any) -> str:
    return "\n".join(str(m) for m in cockpit.cockpit_trace_detail("bodies", "t1")["chat_messages"])


def test_trace_detail_shows_offloaded_bodies(cockpit: Any, tmp_path: Path) -> None:
    obs = _store(tmp_path, input_text="a" * 70_000 + "ENDIN", output_text="b" * 70_000 + "ENDOUT")
    assert obs.input_ref and obs.output_ref and not obs.output
    chat = _chat(cockpit)
    assert "ENDIN" in chat
    assert "ENDOUT" in chat
    assert "no output" not in chat


def test_trace_detail_caps_what_it_loads(cockpit: Any, tmp_path: Path) -> None:
    _store(tmp_path, input_text="hi", output_text="b" * (3 * 1024 * 1024) + "ENDOUT")
    chat = _chat(cockpit)
    assert "ENDOUT" not in chat
    assert "Download the whole output" in chat
    assert "file:" not in chat
    assert len(chat) < 1024 * 1024 + 10_000


def test_trace_detail_says_when_a_body_is_gone(cockpit: Any, tmp_path: Path) -> None:
    _store(tmp_path, input_text="hi", output_text="b" * 70_000)
    shutil.rmtree(tmp_path / "bodies")
    assert "cannot be read here" in _chat(cockpit)


def test_dataset_item_gets_the_whole_offloaded_body(cockpit: Any, tmp_path: Path) -> None:
    big = "c" * (2 * 1024 * 1024)
    _store(tmp_path, input_text=big, output_text="ok")
    dataset = cockpit.cockpit_create_dataset("bodies", "big")
    item = cockpit.cockpit_add_dataset_item_from_trace("bodies", dataset["id"], "t1")
    assert item["input"] == big

    shutil.rmtree(tmp_path / "bodies")
    with pytest.raises(ValueError, match="cannot be read here"):
        cockpit.cockpit_add_dataset_item_from_trace("bodies", dataset["id"], "t1")


def test_read_body_start_does_not_split_a_character(tmp_path: Path) -> None:
    ref = LocalBodyStore(tmp_path).put(
        project_id="p", trace_id="t", observation_id="o", field="input", body="aé"
    )
    assert read_body_start(ref, 2) == ("a", False)
    assert read_body_start(ref, 3) == ("aé", True)
