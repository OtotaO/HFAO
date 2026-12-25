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
import sys
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import IO, Any, Protocol, runtime_checkable

import msgspec
import zstandard

from hfao.schema.events import Observation

if sys.platform != "win32":
    import fcntl

_KEY_SEP = "/"

# Offloaded bodies read back for one trace, in all (§6.6, §16 Q-60).
MAX_READ_BACK_BYTES = 1024 * 1024
BODY_CUT = (
    f"Cut by HFAO, which reads back {MAX_READ_BACK_BYTES // 1024} KiB of large bodies per trace."
)
BODY_UNREADABLE = "Not shown by HFAO: this body is not in the database and cannot be read here."
# What reading a missing or damaged body raises.
BODY_READ_ERRORS = (OSError, ValueError, zstandard.ZstdError)

_FRAME_HEADER_BYTES = 18  # the longest zstd frame header
_CHUNK_BYTES = 256 * 1024

# Called with the stored body, or ``None`` if there is none.
MayReplace = Callable[[str | None], None]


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
        may_replace: MayReplace | None = None,
    ) -> str:
        """Store ``body`` and return its URI.

        ``may_replace`` is called with the body now under this key and raises
        to keep it. No other ``put`` gets between the call and the write.
        """
        ...

    def get(self, uri: str) -> str: ...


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
        may_replace: MayReplace | None = None,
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
            with _locked(path.parent):
                if may_replace is not None:
                    may_replace(_read(path) if path.exists() else None)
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

    def get(self, uri: str) -> str:
        return read_body(uri)


@contextmanager
def _locked(directory: Path) -> Iterator[None]:
    """Shut out other threads and processes that replace a body in ``directory``."""
    if sys.platform == "win32":
        yield
        return
    fd = os.open(directory, os.O_RDONLY)
    try:
        # Some network file systems have no locks; bodies must be stored all the same.
        with suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def read_body(uri: str) -> str:
    """The body at a ``file://`` URI that :class:`LocalBodyStore` returned."""
    return _read(_local_path(uri))


def read_body_start(uri: str, max_bytes: int) -> tuple[str, bool]:
    """The first ``max_bytes`` of a stored body, and whether that is all of it.

    Decompresses no more than that, whatever the size of the body.
    """
    path = _local_path(uri)
    with path.open("rb") as f, zstandard.ZstdDecompressor().stream_reader(f) as reader:
        data = bytearray()
        while len(data) <= max_bytes:
            chunk = reader.read(max_bytes + 1 - len(data))
            if not chunk:
                # The decompressor takes a truncated file for a short body.
                if (size := _body_size(f)) is not None and size != len(data):
                    raise ValueError(f"stored body is truncated: {uri}")
                return data.decode("utf-8"), True
            data += chunk
    # The cut can fall inside a character.
    return data[:max_bytes].decode("utf-8", errors="ignore"), False


def stream_body(uri: str) -> tuple[int | None, Iterator[bytes]]:
    """The size of a stored body, if known, and its UTF-8 bytes in chunks.

    Raises one of :data:`BODY_READ_ERRORS` at once if there is no body there.
    """
    # One open file throughout: the path may name another body a moment later.
    f = _local_path(uri).open("rb")
    try:
        size = _body_size(f)
        f.seek(0)
    except BaseException:
        f.close()
        raise

    def chunks() -> Iterator[bytes]:
        with f, zstandard.ZstdDecompressor().stream_reader(f) as reader:
            while chunk := reader.read(_CHUNK_BYTES):
                yield chunk

    return size, chunks()


class ReadBackObservation(Observation, kw_only=True):
    """An observation with a body that :func:`read_back` could not fill whole.

    The notes are HFAO's words, kept apart from the body so that nobody takes
    them for something the agent said.
    """

    input_note: str | None = None
    output_note: str | None = None


def read_back(
    observations: Sequence[Observation], max_bytes: int = MAX_READ_BACK_BYTES
) -> list[Observation]:
    """The observations of one trace with their offloaded bodies filled in.

    Reads at most ``max_bytes`` of them (§6.6). The smallest go first and none
    takes more than an equal share of what is left, so that a huge body is cut
    before it crowds out the others. An observation with a body that was cut
    or cannot be read becomes a :class:`ReadBackObservation`. The copies are
    for reading: never store them.
    """
    filled: dict[int, dict[str, str]] = {}
    found: list[tuple[int, int, str, str]] = []
    for i, obs in enumerate(observations):
        for field, body, ref in (
            ("input", obs.input, obs.input_ref),
            ("output", obs.output, obs.output_ref),
        ):
            if body or not ref:
                continue
            try:
                with _local_path(ref).open("rb") as f:
                    size = _body_size(f)
            except BODY_READ_ERRORS:
                filled.setdefault(i, {})[f"{field}_note"] = BODY_UNREADABLE
                continue
            found.append((sys.maxsize if size is None else size, i, field, ref))
    found.sort()
    left = max_bytes
    for n, (_, i, field, ref) in enumerate(found):
        changes = filled.setdefault(i, {})
        try:
            text, complete = read_body_start(ref, left // (len(found) - n))
        except BODY_READ_ERRORS:
            changes[f"{field}_note"] = BODY_UNREADABLE
            continue
        left -= len(text.encode("utf-8"))
        changes[field] = text
        if not complete:
            changes[f"{field}_note"] = BODY_CUT
    return [_with(obs, filled[i]) if i in filled else obs for i, obs in enumerate(observations)]


def _with(obs: Observation, changes: dict[str, str]) -> Observation:
    if not changes.keys() & {"input_note", "output_note"}:
        return msgspec.structs.replace(obs, **changes)
    fields: dict[str, Any] = {**msgspec.structs.asdict(obs), **changes}
    return ReadBackObservation(**fields)


def _body_size(f: IO[bytes]) -> int | None:
    """The size of a stored body once decompressed, from the start of its file.

    Moves the position of ``f``.
    """
    f.seek(0)
    size = zstandard.get_frame_parameters(f.read(_FRAME_HEADER_BYTES)).content_size
    return None if size == zstandard.CONTENTSIZE_UNKNOWN else size


def _local_path(uri: str) -> Path:
    if not uri.startswith("file://"):
        raise ValueError(f"LocalBodyStore cannot read non-file URI: {uri}")
    return Path(uri.removeprefix("file://"))


def _read(path: Path) -> str:
    return zstandard.ZstdDecompressor().decompress(path.read_bytes()).decode("utf-8")


def safe_component(component: str) -> str:
    """``component`` as the name of one directory or file, distinct for each value.

    Percent-encodes what would leave the directory, so that two projects never
    share a body (§13). Other values keep their name.
    """
    if component.strip(".") == "":  # also the empty one
        return "%" + component.replace(".", "%2E")
    return component.replace("%", "%25").replace("/", "%2F").replace("\\", "%5C")


def legacy_safe_component(component: str) -> str:
    """The name used before, under which existing bodies stay.

    It is not distinct: ``org/app`` and ``org_app`` share it.
    """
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

    def exceeds(self, body: str) -> bool:
        return len(body.encode("utf-8")) > self._threshold

    def offload(self, obs: Observation, *, may_replace: MayReplace | None = None) -> Observation:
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
                may_replace=may_replace,
            )
            input_val = ""

        if output_val and self.exceeds(output_val):
            output_ref = self._store.put(
                project_id=obs.project_id,
                trace_id=obs.trace_id,
                observation_id=obs.observation_id,
                field="output",
                body=output_val,
                may_replace=may_replace,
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


__all__ = [
    "BODY_CUT",
    "BODY_READ_ERRORS",
    "BODY_UNREADABLE",
    "MAX_READ_BACK_BYTES",
    "BodyOffloader",
    "BodyStore",
    "LocalBodyStore",
    "MayReplace",
    "ReadBackObservation",
    "legacy_safe_component",
    "read_back",
    "read_body",
    "read_body_start",
    "safe_component",
    "stream_body",
]
