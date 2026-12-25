"""Body offload for large observation payloads.

SPEC §6.6. Any ``input`` / ``output`` longer than
``HFAO_BODY_OFFLOAD_THRESHOLD_BYTES`` (default 64 KiB) is written to a
configurable ``BodyStore`` and the Observation's inline column is replaced
with an empty string; the URI goes to ``input_ref`` / ``output_ref``.

§16 Q-6: default store is the local filesystem (``LocalBodyStore``);
the Docker/K8s shapes will plug in S3/R2/HF Bucket stores later.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import msgspec
import zstandard

from hfao.schema.events import Observation

_KEY_SEP = "/"


@runtime_checkable
class BodyStore(Protocol):
    def put(
        self,
        *,
        project_id: str,
        trace_id: str,
        observation_id: str,
        field: str,
        body: str,
    ) -> str: ...

    def get(self, uri: str) -> str: ...

    def find(
        self, *, project_id: str, trace_id: str, observation_id: str, field: str
    ) -> str | None:
        """The body stored under this key, or ``None``."""
        ...


class LocalBodyStore:
    """Filesystem-backed ``BodyStore`` writing zstd-compressed JSON payloads.

    Keys follow SPEC §6.6:
    ``/{root}/{project_id}/{trace_id}/{observation_id}.{io}.json.zst``
    and round-trip through the ``file://`` URI scheme.
    """

    def __init__(self, root: str | Path, *, compression_level: int = 3) -> None:
        self._root = Path(root)
        self._root.mkdir(parents=True, exist_ok=True)
        self._level = compression_level

    def put(
        self,
        *,
        project_id: str,
        trace_id: str,
        observation_id: str,
        field: str,
        body: str,
    ) -> str:
        path = self._path(project_id, trace_id, observation_id, field)
        path.parent.mkdir(parents=True, exist_ok=True)
        # A codec per call: zstandard objects crash the process when two threads
        # share one, and the event loop and the message merger share this store.
        data = zstandard.ZstdCompressor(level=self._level).compress(body.encode("utf-8"))
        # Renamed into place: a merge rewrites a body others may be reading (Q-23).
        tmp = path.with_name(f".{uuid.uuid4().hex}.tmp")
        try:
            tmp.write_bytes(data)
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return f"file://{path.resolve().as_posix()}"

    def _path(self, project_id: str, trace_id: str, observation_id: str, field: str) -> Path:
        return (
            self._root
            / safe_component(project_id)
            / safe_component(trace_id)
            / f"{safe_component(observation_id)}.{field}.json.zst"
        )

    def find(
        self, *, project_id: str, trace_id: str, observation_id: str, field: str
    ) -> str | None:
        try:
            return _read(self._path(project_id, trace_id, observation_id, field))
        except FileNotFoundError:
            return None

    def get(self, uri: str) -> str:
        return read_body(uri)


def read_body(uri: str) -> str:
    """The body at a ``file://`` URI that :class:`LocalBodyStore` returned."""
    if not uri.startswith("file://"):
        raise ValueError(f"LocalBodyStore cannot read non-file URI: {uri}")
    return _read(Path(uri.removeprefix("file://")))


def _read(path: Path) -> str:
    return zstandard.ZstdDecompressor().decompress(path.read_bytes()).decode("utf-8")


def safe_component(component: str) -> str:
    """Collapse any path-traversal characters to safe tokens."""
    if not component:
        return "_"
    return component.replace("/", "_").replace("\\", "_").replace("..", "_")


class BodyOffloader:
    """Offload oversized inline bodies into the configured ``BodyStore``.

    ``threshold_bytes`` is measured on the UTF-8 encoded string. If a body
    exceeds the threshold, it's written to the store, the canonical
    column is emptied, and the URI is set on ``*_ref``.
    """

    def __init__(self, store: BodyStore, *, threshold_bytes: int) -> None:
        self._store = store
        self._threshold = threshold_bytes

    def load(self, ref: str) -> str:
        """Read back a body that :meth:`offload` stored."""
        return self._store.get(ref)

    def stored_body(self, obs: Observation, field: str) -> str | None:
        """What the store holds where :meth:`offload` would put this body."""
        return self._store.find(
            project_id=obs.project_id,
            trace_id=obs.trace_id,
            observation_id=obs.observation_id,
            field=field,
        )

    def exceeds(self, body: str) -> bool:
        return len(body.encode("utf-8")) > self._threshold

    def offload(self, obs: Observation) -> Observation:
        input_val = obs.input
        output_val = obs.output
        input_ref = obs.input_ref
        output_ref = obs.output_ref

        if input_val and self.exceeds(input_val):
            input_ref = self._store.put(
                project_id=obs.project_id,
                trace_id=obs.trace_id,
                observation_id=obs.observation_id,
                field="input",
                body=input_val,
            )
            input_val = ""

        if output_val and self.exceeds(output_val):
            output_ref = self._store.put(
                project_id=obs.project_id,
                trace_id=obs.trace_id,
                observation_id=obs.observation_id,
                field="output",
                body=output_val,
            )
            output_val = ""

        return msgspec.structs.replace(
            obs,
            input=input_val,
            output=output_val,
            input_ref=input_ref,
            output_ref=output_ref,
        )


_ = Any  # retained for plugin-store subclasses that may widen types
_ = _KEY_SEP  # reserved for S3-style stores


__all__ = ["BodyStore", "LocalBodyStore", "BodyOffloader", "read_body", "safe_component"]
