"""Granian target for the ingest perf gate's ``harness`` launcher.

Wires the real ingest components (``create_app`` + ``MemoryBuffer`` via
``make_buffer`` + ``IngestWriter`` + ``DuckDBBackend``) exactly the way
``hfao.ingest.server.serve`` does for the single-binary shape, but builds
them *inside the Granian worker process* through Granian's ``--factory``
loading. Configuration comes from the same Appendix A env vars.

It exists only so the gate can still produce numbers when the production
entry point (``python -m hfao.ingest.server``) cannot serve requests; the
gate's default launcher is the production entry point. See README.md.
"""

from __future__ import annotations

import atexit

from hfao.config import HFAOConfig
from hfao.ingest.buffer import make_buffer
from hfao.ingest.server import IngestWriter, create_app
from hfao.storage.duckdb_backend import DuckDBBackend
from starlette.applications import Starlette


def build() -> Starlette:
    config = HFAOConfig.from_env()
    backend = DuckDBBackend(config.duckdb_path)
    backend.init_schema()
    buffer = make_buffer(config.redis_url)
    writer = IngestWriter(backend=backend, buffer=buffer)
    writer.start()
    atexit.register(writer.stop)
    return create_app(backend=backend, buffer=buffer, config=config)
