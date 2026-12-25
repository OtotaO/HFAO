"""HFAO CLI (``hfao`` on PATH).

SPEC §15.2 week 5 schedules `hfao up` / `hfao migrate` / `hfao seed`;
this module ships the portfolio-visible demo surface ahead of that work:

  hfao dashboard   — read-only Rich render of storage + ingest health
  hfao ingest send — write a synthetic OTel GenAI span to the configured
                     backend (in-process); prints the trace_id
  hfao ingest replay-dlq — write dead-lettered batches back to storage
  hfao worker      — run the background workers (ClickHouse shape)
  hfao query N     — tabulate the most recent N traces from events_current
  hfao --version   — print the installed package version

The demo uses the single-file HF Space shape (DuckDB embedded). The in-
process ingest path reuses the Week 3 normalize → redact → body-offload
pipeline, so `hfao ingest send && hfao query 1` produces a real, PII-
safe row in the same terminal session without spinning up Granian.
"""

from __future__ import annotations

import itertools
import logging
import os
import random
import secrets
import signal
import sys
import threading
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from ipaddress import ip_address
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, cast
from urllib.parse import quote, urlsplit, urlunsplit

import msgspec
import typer
from rich.box import ROUNDED
from rich.columns import Columns
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from hfao.config import HFAOConfig, with_local_paths
from hfao.ingest.body_offload import BodyOffloader, LocalBodyStore
from hfao.ingest.normalize import normalize, normalize_scores
from hfao.ingest.redact import RedactionConfig, Redactor
from hfao.schema.events import CostBreakdown, Observation
from hfao.schema.otlp import Span
from hfao.storage.duckdb_backend import DuckDBBackend

if TYPE_CHECKING:
    from hfao.storage import StorageBackend
    from hfao.storage.control_plane import ControlPlane

app = typer.Typer(
    name="hfao",
    help="Hugging Face Agent Observatory — demo CLI.",
    no_args_is_help=True,
    add_completion=False,
    # The default of older Typer versions prints them, passwords included.
    pretty_exceptions_show_locals=False,
)

ingest_app = typer.Typer(
    help="Ingest plane demo commands (SPEC §5 / §7).",
    no_args_is_help=True,
)
app.add_typer(ingest_app, name="ingest")

eval_app = typer.Typer(
    help="Eval engine (SPEC §8.2): offline runs + CI gates.",
    no_args_is_help=True,
)
app.add_typer(eval_app, name="eval")

parquet_app = typer.Typer(
    help="Warm-tier Parquet export (SPEC §16 Q-13).",
    no_args_is_help=True,
)
app.add_typer(parquet_app, name="parquet")

retention_app = typer.Typer(
    help="Retention worker (SPEC §6.4): hot-tier + body purge.",
    no_args_is_help=True,
)
app.add_typer(retention_app, name="retention")

user_app = typer.Typer(
    help="Cockpit logins (SPEC §10.5, §16 Q-39).",
    no_args_is_help=True,
)
app.add_typer(user_app, name="user")


# ---- shared helpers ----


def _version_string() -> str:
    try:
        return version("hfao")
    except PackageNotFoundError:
        return "0.0.0-dev"


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"hfao {_version_string()}")
        raise typer.Exit()


@app.callback()
def root_callback(
    _version_flag: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_version_callback,
            is_eager=True,
            help="Print the installed hfao version and exit.",
        ),
    ] = False,
) -> None:
    """HFAO CLI root — hands off to subcommands (dashboard / ingest / query)."""


def _duckdb_path_for(cfg: HFAOConfig) -> str:
    """Resolve the DuckDB path (``./hfao.duckdb`` unless set explicitly)."""
    return with_local_paths(cfg).duckdb_path


def _bodies_root_for(cfg: HFAOConfig) -> Path:
    """Resolve the body-offload root (``./hfao-bodies`` unless set explicitly).

    Every command (``ingest send``, ``seed``, ``retention run``) uses this
    one resolver so retention prunes the same tree the CLI writes.
    """
    return Path(with_local_paths(cfg).bodies_path)


def _redact_dsn(dsn: str) -> str:
    """Replace the password in a ``scheme://user:pass@host`` DSN with ``***``."""
    try:
        parts = urlsplit(dsn)
    except ValueError:
        return "<unparseable dsn>"
    if parts.password is None:
        return dsn
    host = parts.hostname or ""
    if parts.port is not None:
        host = f"{host}:{parts.port}"
    netloc = f"{parts.username or ''}:***@{host}"
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


def _storage_label(cfg: HFAOConfig) -> str:
    if cfg.backend == "clickhouse":
        return f"dsn={_redact_dsn(cfg.clickhouse_dsn or '')}"
    return f"path={_duckdb_path_for(cfg)}"


@contextmanager
def _open_backend(cfg: HFAOConfig) -> Iterator[StorageBackend]:
    """Open the hot-tier backend selected by ``HFAO_BACKEND`` (§6.1, App. A)."""
    backend: StorageBackend
    if cfg.backend == "clickhouse":
        if not cfg.clickhouse_dsn:
            raise typer.BadParameter(
                "HFAO_BACKEND=clickhouse requires HFAO_CLICKHOUSE_DSN"
            )
        from hfao.storage.clickhouse_backend import ClickHouseBackend

        backend = ClickHouseBackend(cfg.clickhouse_dsn)
    else:
        backend = DuckDBBackend(_duckdb_path_for(cfg))
    try:
        backend.init_schema()
        yield backend
    finally:
        backend.close()


# ---- synthetic span generator (used by `ingest send` and `screenshot`) ----

_MODELS = [
    "claude-opus-4-7",
    "claude-sonnet-4-6",
    "claude-haiku-4-5",
    "gpt-4o-mini",
    "gpt-4o",
    "qwen3-8b",
]
_OPS = ["chat", "invoke_agent", "execute_tool", "embeddings"]
_USERS = ["alice@example.com", "bob+dev@hfao.dev", "+14155551212 carol"]


def _synthetic_span(
    *,
    project_id: str,
    model: str | None = None,
    operation: str | None = None,
    latency_ms: int | None = None,
    cost_usd: float | None = None,
    status_fail: bool | None = None,
    rng: random.Random | None = None,
    now: datetime | None = None,
) -> Span:
    rng = rng or random.Random()
    now = now or datetime.now(timezone.utc)
    mdl = model or rng.choice(_MODELS)
    op = operation or rng.choice(_OPS)
    lat = latency_ms if latency_ms is not None else rng.randint(120, 3200)
    _ = cost_usd  # cost is derived from usage on the way out via CostBreakdown
    failing = status_fail if status_fail is not None else (rng.random() < 0.18)

    prompt_tokens = rng.randint(30, 800)
    completion_tokens = rng.randint(20, 400)
    total_tokens = prompt_tokens + completion_tokens

    trace_id_hex = secrets.token_hex(16)
    span_id_hex = secrets.token_hex(8)
    user = rng.choice(_USERS)

    end = now
    start = end - timedelta(milliseconds=lat)

    attributes: dict[str, object] = {
        "gen_ai.operation.name": op,
        "gen_ai.request.model": mdl,
        "gen_ai.response.model": mdl,
        "gen_ai.usage.input_tokens": prompt_tokens,
        "gen_ai.usage.output_tokens": completion_tokens,
        "gen_ai.usage.total_tokens": total_tokens,
        "gen_ai.request.temperature": round(rng.uniform(0.0, 1.0), 2),
        "gen_ai.conversation.id": f"conv-{uuid.uuid4().hex[:8]}",
        "user.id": user,  # redactor will catch the PII
        "tag.tags": ["demo", op],
        "hfao.project_id": project_id,
        "gen_ai.input.messages": (
            f'[{{"role":"user","content":"contact: {user}"}}]'
        ),
        "gen_ai.output.messages": '[{"role":"assistant","content":"ok"}]',
    }

    return Span(
        trace_id=trace_id_hex,
        span_id=span_id_hex,
        name=op,
        start_time=start,
        end_time=end,
        status="error" if failing else "ok",
        status_message="tool timeout" if failing else None,
        attributes=attributes,
    )


def _ingest_one(
    span: Span,
    *,
    backend: StorageBackend,
    redactor: Redactor,
    offloader: BodyOffloader,
    project_id: str,
    cost_usd: float | None = None,
) -> Observation:
    observations = normalize(span, default_project_id=project_id)
    scores = normalize_scores(span)
    to_write: list[Observation] = []
    for obs in observations:
        processed = offloader.offload(redactor.redact_observation(obs))
        if cost_usd is not None:
            # OTel GenAI has no standard cost attribute, so a synthetic span
            # carries none. Demo cost shows the rollup path works end-to-end
            # and keeps the dashboard column meaningful.
            processed = msgspec.structs.replace(
                processed,
                cost=CostBreakdown(
                    input_cost_usd=round(cost_usd * 0.25, 6),
                    output_cost_usd=round(cost_usd * 0.75, 6),
                    total_cost_usd=round(cost_usd, 6),
                ),
            )
        to_write.append(processed)
    backend.write_events(to_write)
    if scores:
        backend.write_scores(scores)
    return to_write[0]


# ---- commands ----


@ingest_app.command("send")
def ingest_send(
    count: Annotated[
        int, typer.Option("--count", "-n", min=1, help="Number of spans to send.")
    ] = 1,
    vary: Annotated[
        bool,
        typer.Option(
            "--vary/--no-vary",
            help="Randomize model / latency / cost / status across spans.",
        ),
    ] = False,
    model: Annotated[str | None, typer.Option(help="Override model name.")] = None,
    seed: Annotated[
        int | None,
        typer.Option(help="Seed the RNG for reproducible synthetic spans."),
    ] = None,
) -> None:
    """Send one or more synthetic OTel GenAI spans into the configured backend."""
    cfg = HFAOConfig.from_env()
    console = Console()
    rng = random.Random(seed) if seed is not None else random.Random()

    redactor = Redactor(RedactionConfig.for_profile(cfg.redaction_profile))
    store_root = _bodies_root_for(cfg)
    offloader = BodyOffloader(
        LocalBodyStore(store_root),
        threshold_bytes=cfg.body_offload_threshold_bytes,
    )

    sent: list[Observation] = []
    with _open_backend(cfg) as backend:
        for _ in range(count):
            span = _synthetic_span(
                project_id=cfg.project,
                model=model,
                rng=rng if vary else random.Random(seed if seed is not None else 42),
            )
            obs = _ingest_one(
                span,
                backend=backend,
                redactor=redactor,
                offloader=offloader,
                project_id=cfg.project,
                cost_usd=round(rng.uniform(0.0005, 0.12), 6),
            )
            sent.append(obs)

    for obs in sent:
        console.print(f"[green]ingested[/green] trace_id={obs.trace_id}")


@ingest_app.command("replay-dlq")
def ingest_replay_dlq() -> None:
    """Write dead-lettered batches back and remove those that succeed (§7.2).

    Reads the ``dead-letter/`` directory next to the DuckDB file and, when
    ``HFAO_REDIS_URL`` is set, the ``hfao:dlq`` stream. Rows that fail again
    stay dead-lettered; the exit code is then 1. With DuckDB, stop the ingest
    server first: one process owns the file.
    """
    # Lazy: the ingest server pulls in the OTLP and MCP stacks.
    from hfao.ingest.buffer import (
        Rows,
        file_dead_letters,
        redis_dead_letters,
        redis_merge_lock,
        replay_dead_letter,
    )
    from hfao.ingest.messages import no_lock
    from hfao.ingest.server import store_batch
    from hfao.storage.duckdb_backend import DuckDBFileLockedError

    cfg = HFAOConfig.from_env()
    console = Console()
    offloader = BodyOffloader(
        LocalBodyStore(_bodies_root_for(cfg)),
        threshold_bytes=cfg.body_offload_threshold_bytes,
    )
    # The ingest workers may be merging messages into the same spans.
    merge_lock = partial(redis_merge_lock, cfg.redis_url) if cfg.redis_url else no_lock
    stored = failed = unreadable = 0
    try:
        with _open_backend(cfg) as backend:

            def store(rows: Rows) -> Rows:
                return store_batch(backend, offloader, rows, merge_lock)

            letters = file_dead_letters(Path(_duckdb_path_for(cfg)).parent / "dead-letter")
            if cfg.redis_url:
                letters = itertools.chain(letters, redis_dead_letters(cfg.redis_url))
            for letter in letters:
                try:
                    ok, left = replay_dead_letter(letter, store)
                except ValueError as exc:
                    unreadable += 1
                    console.print(f"[yellow]{escape(str(exc))}[/yellow]")
                    continue
                stored += ok
                failed += left
                console.print(f"{escape(letter.name)}: {ok} row(s) stored, {left} left")
    except DuckDBFileLockedError as exc:
        Console(stderr=True).print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(code=1) from exc
    console.print(
        f"replayed {stored} row(s); {failed} row(s) and {unreadable} unreadable "
        "batch(es) stay dead-lettered"
    )
    if failed or unreadable:
        raise typer.Exit(code=1)


@app.command()
def up(
    host: Annotated[
        str,
        typer.Option(
            "--host",
            help="Bind host, of the MCP server and OTLP ingest too (HFAO_INGEST_HOST "
            "sets another for ingest). An address other than loopback needs a "
            "login: create the first user with `hfao user add`, or set "
            "HFAO_ADMIN_USER and HFAO_ADMIN_PASSWORD_FILE.",
        ),
    ] = "127.0.0.1",
    port: Annotated[
        int, typer.Option("--port", "-p", min=1, max=65535, help="Cockpit port.")
    ] = 7860,
    mcp_port: Annotated[
        int, typer.Option("--mcp-port", min=1, max=65535, help="MCP server port (§9.1).")
    ] = 4319,
    mcp_server: Annotated[
        bool,
        typer.Option(
            "--mcp-server/--no-mcp-server",
            help="Mount Gradio's auto-MCP export (cockpit.read.* / cockpit.write.*).",
        ),
    ] = True,
    share: Annotated[
        bool,
        typer.Option(
            "--share/--no-share",
            help="Tunnel via gradio.live for remote demos. Needs a login, like --host.",
        ),
    ] = False,
) -> None:
    """Boot the observatory: cockpit, MCP server and, on DuckDB, OTLP ingest.

    With DuckDB (the default) this one process owns the file, so it also
    serves OTLP on :4318 (HFAO_INGEST_PORT) and runs the background workers.
    With HFAO_BACKEND=clickhouse, run `python -m hfao.ingest.server` and
    `hfao worker` beside it. SPEC §1.3, §16 Q-25.
    """
    # Imported lazily so `hfao --version` / `hfao migrate` don't pay
    # the Gradio import cost on cold start.
    import gradio as gr  # noqa: PLC0415 — lazy boot path

    from hfao.auth.hf_oauth import HFOAuthError

    try:
        from apps.cockpit.cockpit import IN_SPACE, app_kwargs, demo, launch_auth, share_backend
    except ModuleNotFoundError as exc:
        if exc.name is None or not exc.name.startswith("apps"):
            raise
        Console(stderr=True).print(
            "[red]hfao up:[/red] the cockpit package (apps.cockpit) is not "
            "importable from this environment. From a source checkout of the "
            "HFAO repository root, run `PYTHONPATH=. uv run hfao up` (the "
            "console script does not put the current directory on the import "
            "path)."
        )
        raise typer.Exit(code=1) from exc
    except HFOAuthError as exc:
        Console(stderr=True).print(f"[red]hfao up:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from None

    cfg = HFAOConfig.from_env()
    if not IN_SPACE:
        # A Space has no passwords; there the row would let in whoever has that
        # name on Hugging Face.
        _create_first_owner(cfg)

    auth = launch_auth()
    if auth is None and not IN_SPACE and (share or not _is_loopback(host)):
        what = "open a public --share link" if share else f"listen on {escape(host)!r}"
        Console(stderr=True).print(
            f"[red]hfao up:[/red] refusing to {what}: the "
            "cockpit has no users, so anyone who can reach that address could "
            "read and change every project. Create the first user and start "
            "again:\n"
            "  hfao user add NAME --role owner\n"
            "  docker compose run --rm cockpit user add NAME --role owner"
            "   (Compose)\n"
            "or set HFAO_ADMIN_USER and HFAO_ADMIN_PASSWORD_FILE, or listen on "
            "this machine only: --host 127.0.0.1, without --share."
        )
        raise typer.Exit(code=1)

    from hfao import services

    # Gradio doesn't re-export `themes` at top-level; pyright flags the
    # access. Use the canonical attribute path with a strict-mode shim.
    themes_mod = gr.themes  # type: ignore[reportPrivateImportUsage]
    theme = themes_mod.Soft(primary_hue="indigo", secondary_hue="violet")

    def start_cockpit(backend: StorageBackend | None) -> Callable[[], None]:
        share_backend(backend)
        try:
            demo.launch(
                server_name=host,
                server_port=port,
                mcp_server=mcp_server,
                share=share,
                theme=theme,
                auth=auth,
                app_kwargs=app_kwargs(),
                prevent_thread_lock=True,
            )
        except BaseException:
            demo.close()
            raise
        return demo.close

    def on_ready(urls: dict[str, str]) -> None:
        for name, url in urls.items():
            typer.echo(f"  {name:<8} {url}")
        typer.echo("HFAO is ready. Stop it with Ctrl-C.")

    _log_to_stderr()
    try:
        with _stop_on_signal() as stop:
            services.run_up(
                cfg,
                host=host,
                port=port,
                # `ingest_host` defaults to 0.0.0.0 for the standalone server
                # (§7.1); here only an explicit choice opens it to the network.
                ingest_host=cfg.ingest_host if "HFAO_INGEST_HOST" in os.environ else host,
                mcp_port=mcp_port,
                start_cockpit=start_cockpit,
                stop=stop,
                on_ready=on_ready,
            )
    except services.ServiceError as exc:
        Console(stderr=True).print(f"[red]hfao up:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc


def _create_first_owner(cfg: HFAOConfig) -> None:
    """Create ``HFAO_ADMIN_USER`` if the control plane has no user (§16 Q-49).

    Once a user exists the two variables are not looked at, so the password
    file may be removed.
    """
    if cfg.admin_user is None and cfg.admin_password_file is None:
        return
    from hfao.auth import users
    from hfao.storage.control_plane import ControlPlane

    cp = ControlPlane(cfg.control_plane_dsn)
    try:
        cp.init_schema()
        if cp.has_users():
            return
        if cfg.admin_user is None or cfg.admin_password_file is None:
            raise ValueError("set both HFAO_ADMIN_USER and HFAO_ADMIN_PASSWORD_FILE, or neither")
        created = users.create_first_owner(
            cp,
            username=cfg.admin_user,
            password=_read_password_file(cfg.admin_password_file),
        )
    except ValueError as exc:
        Console(stderr=True).print(
            f"[red]hfao up:[/red] cannot create the first owner: {escape(str(exc))}"
        )
        raise typer.Exit(code=1) from None
    finally:
        cp.close()
    if created:
        typer.echo(f"Created the first owner {cfg.admin_user} (HFAO_ADMIN_USER).")


def _read_password_file(path: str) -> str:
    try:
        # -sig: some Windows editors put a byte order mark in front.
        password = Path(path).read_text(encoding="utf-8-sig").rstrip("\r\n")
    except OSError as exc:
        raise ValueError(
            f"cannot read HFAO_ADMIN_PASSWORD_FILE {path}: {exc.strerror}"
        ) from None
    except UnicodeDecodeError:
        raise ValueError(f"HFAO_ADMIN_PASSWORD_FILE {path} is not UTF-8 text") from None
    if not password:
        raise ValueError(f"HFAO_ADMIN_PASSWORD_FILE {path} is empty")
    return password


@contextmanager
def _stop_on_signal() -> Iterator[threading.Event]:
    """An event set by SIGTERM or Ctrl-C; a second signal acts as usual."""
    stop = threading.Event()
    signals = (signal.SIGTERM, signal.SIGINT)
    previous = {s: signal.getsignal(s) for s in signals}

    def restore() -> None:
        for s, handler in previous.items():
            signal.signal(s, handler)

    def on_signal(*_: object) -> None:
        stop.set()
        restore()

    for s in signals:
        signal.signal(s, on_signal)
    try:
        yield stop
    finally:
        restore()


def _log_to_stderr() -> None:
    """Show HFAO's own progress, and only warnings of the libraries."""
    logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("hfao").setLevel(logging.INFO)


@app.command()
def worker() -> None:
    """Run the background workers until stopped (SPEC §8, §16 Q-28).

    Cost rollup (60 s), monitors (60 s), anomaly detection (5 min), retention
    (daily, first pass at start) and causal attribution of failing traces
    (60 s), for every project of the control plane and the configured default
    project, and for every project with events while no API key exists. Run
    one per deployment. With DuckDB, `hfao up` runs them instead.
    """
    from hfao.compute.worker import WorkerSet
    from hfao.storage.control_plane import ControlPlane

    cfg = HFAOConfig.from_env()
    if cfg.backend == "duckdb":
        Console(stderr=True).print(
            "[red]hfao worker:[/red] with DuckDB one process owns the file, and "
            "`hfao up` already runs the workers in it. Set HFAO_BACKEND=clickhouse "
            "to run them separately."
        )
        raise typer.Exit(code=1)
    _log_to_stderr()
    with _stop_on_signal() as stop, _open_backend(cfg) as backend:
        control = ControlPlane(cfg.control_plane_dsn)
        try:
            control.init_schema()
            workers = WorkerSet(backend, control, cfg, bodies_root=_bodies_root_for(cfg))
            workers.start()
            stop.wait()
            workers.stop()
        finally:
            control.close()


def _is_loopback(host: str) -> bool:
    try:
        return host == "localhost" or ip_address(host).is_loopback
    except ValueError:
        return False


@app.command()
def migrate() -> None:
    """Initialize storage schemas for the configured backend + control plane.

    SPEC §15.2 Week 5. Idempotent: ``init_schema()`` is a CREATE TABLE
    IF NOT EXISTS sequence on every backend, so re-running is safe.
    """
    cfg = HFAOConfig.from_env()
    console = Console()
    with _open_backend(cfg):
        # _open_backend already ran the idempotent init_schema().
        console.print(
            f"[green]✓[/green] hot-tier schema initialised — backend={cfg.backend} "
            f"{escape(_storage_label(cfg))}"
        )

    from hfao.storage.control_plane import ControlPlane

    # Use the Appendix A DSN as-is: ``sqlite:///data/control.db`` is a
    # cwd-relative path (three slashes), which is the same file the
    # cockpit, ``hfao retention`` and ``hfao eval`` open.
    dsn = cfg.control_plane_dsn
    cp = ControlPlane(dsn)
    cp.init_schema()
    cp.close()
    console.print(
        f"[green]✓[/green] control plane schema initialised — "
        f"dsn={escape(_redact_dsn(dsn))}"
    )


@app.command()
def seed(
    count: Annotated[
        int, typer.Option("--count", "-n", min=1, help="Number of synthetic traces.")
    ] = 25,
    seed: Annotated[
        int, typer.Option(help="RNG seed for reproducible cockpit demos.")
    ] = 1337,
) -> None:
    """Seed the configured backend with synthetic traces for the cockpit demo.

    Uses the same in-process ingest pipeline as ``hfao ingest send``: each
    span runs through the §5.6 normalizer + §6.5 redactor + §6.6 body
    offloader before landing in storage. ``hfao up`` after this gives the
    Home / Traces / Live tail tabs something to render.
    """
    cfg = HFAOConfig.from_env()
    console = Console()
    rng = random.Random(seed)

    redactor = Redactor(RedactionConfig.for_profile(cfg.redaction_profile))
    store_root = _bodies_root_for(cfg)
    offloader = BodyOffloader(
        LocalBodyStore(store_root),
        threshold_bytes=cfg.body_offload_threshold_bytes,
    )

    with _open_backend(cfg) as backend:
        for _ in range(count):
            span = _synthetic_span(project_id=cfg.project, rng=rng)
            _ingest_one(
                span,
                backend=backend,
                redactor=redactor,
                offloader=offloader,
                project_id=cfg.project,
                cost_usd=round(rng.uniform(0.0005, 0.12), 6),
            )

    console.print(
        f"[green]✓[/green] seeded {count} traces into project={cfg.project} "
        f"(seed={seed})"
    )


@app.command()
def query(
    n: Annotated[int, typer.Argument(min=1, help="How many traces to show.")] = 20,
) -> None:
    """Tabulate the most recent N traces from ``events_current``."""
    cfg = HFAOConfig.from_env()
    console = Console()
    with _open_backend(cfg) as backend:
        rows = backend.list_traces(cfg.project, limit=n)
        op_by_trace = {
            r["trace_id"]: _lookup_name_for(backend, cfg.project, r["trace_id"])
            for r in rows
        }

    table = Table(title=f"hfao query — last {n} traces ({cfg.project})", box=ROUNDED)
    table.add_column("trace_id", style="cyan", no_wrap=True)
    table.add_column("op", style="magenta")
    table.add_column("spans", justify="right")
    table.add_column("latency", justify="right", style="yellow")
    table.add_column("tokens", justify="right")
    table.add_column("cost", justify="right", style="green")
    table.add_column("status", justify="center")
    table.add_column("session", style="blue", no_wrap=True)

    for r in rows:
        latency_ms = _latency_ms(r)
        status = "[red]error[/red]" if r.get("has_error") else "[green]ok[/green]"
        # Names / session ids are ingested data: escape them so Rich
        # never interprets e.g. ``[/INST]`` as console markup.
        table.add_row(
            escape(str(r["trace_id"])[:16]) + "…",
            escape(op_by_trace.get(r["trace_id"], "—")),
            str(r["span_count"]),
            f"{latency_ms} ms",
            str(r.get("total_tokens") or 0),
            f"${float(r.get('total_cost_usd') or 0):.4f}",
            status,
            escape(str(r.get("session_id") or "—")[:18]),
        )

    console.print(table)


@app.command()
def dashboard() -> None:
    """Render a one-shot dashboard of storage + ingest health."""
    cfg = HFAOConfig.from_env()
    console = Console()
    render_dashboard(console=console, cfg=cfg)


# ---- shared render helpers (also used by scripts/generate_cli_screenshot.py) ----


def render_dashboard(*, console: Console, cfg: HFAOConfig) -> None:
    with _open_backend(cfg) as backend:
        stats = _collect_stats(backend, cfg)
        recent = backend.list_traces(cfg.project, limit=10)
        op_by_trace = {
            r["trace_id"]: _lookup_name_for(backend, cfg.project, r["trace_id"])
            for r in recent
        }
        redaction_rate = _compute_redaction_rate(backend, cfg)

    header = Text()
    header.append("HFAO Observatory", style="bold cyan")
    header.append("   ·   ", style="dim")
    header.append(
        f"project={cfg.project}   backend={cfg.backend}   {_storage_label(cfg)}",
        style="dim",
    )
    console.print(Panel(header, box=ROUNDED, border_style="cyan"))

    console.print(
        Columns(
            [
                _panel_kv(
                    "Storage",
                    [
                        ("rows (events)", stats["rows_events"]),
                        ("rows (scores)", stats["rows_scores"]),
                        ("rows (causal_edges)", stats["rows_edges"]),
                        ("distinct traces", stats["distinct_traces"]),
                    ],
                    border="blue",
                ),
                _panel_kv(
                    "Ingest (last 5 min)",
                    [
                        ("spans / minute", stats["spans_per_min"]),
                        ("tokens / minute", stats["tokens_per_min"]),
                        ("error rate", f"{stats['error_rate']:.1%}"),
                        ("redaction hits", f"{redaction_rate:.1%}"),
                    ],
                    border="magenta",
                ),
                _panel_kv(
                    "Models in play",
                    cast("list[tuple[str, object]]", stats["top_models"])
                    or [("—", 0)],
                    border="yellow",
                ),
            ],
            expand=True,
            equal=True,
        )
    )

    table = Table(title="Recent traces", box=ROUNDED, expand=True)
    table.add_column("trace_id", style="cyan", no_wrap=True)
    table.add_column("op", style="magenta")
    table.add_column("spans", justify="right")
    table.add_column("latency", justify="right", style="yellow")
    table.add_column("tokens", justify="right")
    table.add_column("cost", justify="right", style="green")
    table.add_column("status", justify="center")

    for r in recent:
        status = "[red]error[/red]" if r.get("has_error") else "[green]ok[/green]"
        table.add_row(
            escape(str(r["trace_id"])[:16]) + "…",
            escape(op_by_trace.get(r["trace_id"], "—")),
            str(r["span_count"]),
            f"{_latency_ms(r)} ms",
            str(r.get("total_tokens") or 0),
            f"${float(r.get('total_cost_usd') or 0):.4f}",
            status,
        )

    console.print(table)

    footer = Text()
    footer.append("hfao ingest send", style="bold")
    footer.append(" · ", style="dim")
    footer.append("hfao query 20", style="bold")
    footer.append(" · ", style="dim")
    footer.append("hfao dashboard", style="bold")
    footer.append("     ", style="dim")
    footer.append(f"v{_version_string()}", style="dim cyan")
    console.print(footer, justify="center")


def _panel_kv(title: str, rows: list[tuple[str, object]], *, border: str) -> Panel:
    body = Table.grid(padding=(0, 2))
    body.add_column(justify="left", style="dim")
    body.add_column(justify="right", style="bold")
    for k, v in rows:
        body.add_row(escape(str(k)), escape(str(v)))
    return Panel(body, title=title, box=ROUNDED, border_style=border)


def _latency_ms(row: dict[str, object]) -> int:
    first = row.get("first_start")
    last = row.get("last_end")
    if isinstance(first, datetime) and isinstance(last, datetime):
        return max(int((last - first).total_seconds() * 1000), 0)
    return 0


def _lookup_name_for(backend: StorageBackend, project_id: str, trace_id: str) -> str:
    obs = backend.get_trace(project_id, trace_id)
    if not obs:
        return "—"
    return obs[0].name


def _collect_stats(backend: StorageBackend, cfg: HFAOConfig) -> dict[str, object]:
    def _scalar(sql: str) -> int:
        rows = backend.execute_readonly_sql(cfg.project, sql)
        if not rows:
            return 0
        first = next(iter(rows[0].values()))
        try:
            return int(first)
        except (TypeError, ValueError):
            return 0

    rows_events = _scalar("SELECT count() AS n FROM events_current")
    rows_scores = _scalar("SELECT count() AS n FROM scores")
    rows_edges = _scalar("SELECT count() AS n FROM causal_edges")
    distinct_traces = _scalar("SELECT count(DISTINCT trace_id) AS n FROM events_current")

    window_rows = backend.execute_readonly_sql(
        cfg.project,
        """
        SELECT count() AS spans,
               sum(total_tokens) AS tokens,
               avg(CASE WHEN status = 'error' THEN 1 ELSE 0 END) AS err_rate
        FROM events_current
        WHERE start_time >= now() - INTERVAL 5 MINUTE
        """,
    )
    window = window_rows[0] if window_rows else {}
    spans = int(window.get("spans") or 0)
    tokens = int(window.get("tokens") or 0)
    err_rate = float(window.get("err_rate") or 0.0)

    top_models_rows = backend.execute_readonly_sql(
        cfg.project,
        """
        SELECT coalesce(nullif(model, ''), '(none)') AS model, count() AS c
        FROM events_current
        WHERE start_time >= now() - INTERVAL 1 HOUR
        GROUP BY 1
        ORDER BY c DESC
        LIMIT 5
        """,
    )
    top_models = [(str(r["model"]), int(r["c"])) for r in top_models_rows]

    return {
        "rows_events": rows_events,
        "rows_scores": rows_scores,
        "rows_edges": rows_edges,
        "distinct_traces": distinct_traces,
        "spans_per_min": round(spans / 5.0, 1),
        "tokens_per_min": round(tokens / 5.0, 1),
        "error_rate": err_rate,
        "top_models": top_models,
    }


def _compute_redaction_rate(backend: StorageBackend, cfg: HFAOConfig) -> float:
    rows = backend.execute_readonly_sql(
        cfg.project,
        """
        SELECT
          count() AS total,
          sum(CASE WHEN input LIKE '%[REDACTED:%' OR output LIKE '%[REDACTED:%'
                   THEN 1 ELSE 0 END) AS hits
        FROM events_current
        """,
    )
    if not rows:
        return 0.0
    total = int(rows[0].get("total") or 0)
    hits = int(rows[0].get("hits") or 0)
    if total == 0:
        return 0.0
    return hits / total


@eval_app.command("run")
def eval_run(
    dataset_arg: Annotated[
        str | None,
        typer.Argument(
            metavar="[DATASET]",
            help="Dataset id OR name (positional alias of --dataset).",
            show_default=False,
        ),
    ] = None,
    dataset_opt: Annotated[
        str | None,
        typer.Option("--dataset", "-d", help="Dataset id OR name (SPEC §8.2)."),
    ] = None,
    evaluators: Annotated[
        str,
        typer.Option(
            "--evaluators",
            "-e",
            help="Comma-separated evaluator names.",
        ),
    ] = "exact_match",
    project: Annotated[
        str | None,
        typer.Option(help="Project id; defaults to HFAO_PROJECT."),
    ] = None,
    runtime_url: Annotated[
        str | None,
        typer.Option("--runtime", help="HTTP runtime URL; POST {input, metadata}."),
    ] = None,
    gate: Annotated[
        str | None,
        typer.Option(
            help='CI gate expression, e.g. "exact_match>=0.9". '
            "Exits 1 on failure."
        ),
    ] = None,
) -> None:
    """Run evaluators offline against a dataset and print a summary table."""
    from rich.console import Console
    from rich.table import Table

    from hfao.compute.eval.runner import run_eval as _run_eval
    from hfao.config import HFAOConfig
    from hfao.storage.control_plane import ControlPlane

    if dataset_opt is not None and dataset_arg is not None and dataset_opt != dataset_arg:
        raise typer.BadParameter(
            f"conflicting datasets: positional {dataset_arg!r} vs --dataset {dataset_opt!r}"
        )
    dataset = dataset_opt or dataset_arg
    if not dataset:
        raise typer.BadParameter("--dataset NAME is required")

    cfg = HFAOConfig.from_env()
    project_id = project or cfg.project
    evaluator_names = [e.strip() for e in evaluators.split(",") if e.strip()]
    if not evaluator_names:
        raise typer.BadParameter("at least one evaluator required")
    try:
        # Open the hot tier through the CLI's shared resolver (./hfao.duckdb
        # unless HFAO_DUCKDB_PATH is set) so eval scores land in the store
        # `hfao query` / `hfao dashboard` read.
        with _open_backend(cfg) as backend:
            control = ControlPlane(cfg.control_plane_dsn)
            try:
                control.init_schema()
                result = _run_eval(
                    project=project_id,
                    dataset=dataset,
                    evaluators=evaluator_names,
                    runtime_url=runtime_url,
                    gate_expression=gate,
                    backend=backend,
                    control=control,
                )
            finally:
                control.close()
    except KeyError as exc:  # unknown dataset / evaluator
        raise typer.BadParameter(str(exc.args[0] if exc.args else exc)) from exc
    except ValueError as exc:  # malformed gate expression
        raise typer.BadParameter(str(exc)) from exc
    console = Console()
    table = Table(title=f"Eval run {result['id']}")
    table.add_column("metric")
    table.add_column("mean", justify="right")
    for name, value in result["summary"].items():
        table.add_row(escape(name), f"{value:.4f}")
    console.print(table)
    console.print(
        f"items={result['sample_count']} status={result['status']} "
        f"gate={result['gate_expression'] or 'none'} passed={result['gate_passed']}"
    )
    if gate and result["gate_passed"] is False:
        raise typer.Exit(code=1)


@parquet_app.command("export")
def parquet_export(
    out: Annotated[
        Path,
        typer.Argument(
            help="Local directory or file path to write Parquet shards into.",
        ),
    ],
    project: Annotated[
        str | None,
        typer.Option(help="Project id; defaults to HFAO_PROJECT."),
    ] = None,
    date_from: Annotated[
        str | None,
        typer.Option(
            "--from",
            help="ISO date/datetime lower bound (inclusive). Default: 7 days ago.",
        ),
    ] = None,
    date_to: Annotated[
        str | None,
        typer.Option(
            "--to",
            help="ISO date/datetime upper bound (exclusive). Default: now.",
        ),
    ] = None,
    hf_bucket: Annotated[
        str | None,
        typer.Option(
            "--hf-bucket",
            help="HF Bucket URL prefix (e.g. f8n-ai/hfao-warm). Uploads after export.",
        ),
    ] = None,
) -> None:
    """One-shot Parquet export per §16 Q-13.

    Reads the closed-hour partitions of events for ``project`` over
    [from, to) and materialises them as Parquet under
    ``{out}/project_id={project}/year={YYYY}/month={MM}/day={DD}/hour={HH}/part-0.parquet``
    matching the §4.4 partition convention, with the project id
    percent-encoded (``org/app`` becomes ``project_id=org%2Fapp``). When ``--hf-bucket`` is set, the
    same paths are mirrored to ``hf://buckets/{bucket}/hfao/v1/events/...``.

    The continuous auto-sync worker (``storage/parquet_sync.py``) is
    deferred to v1.1 per §16 Q-13. This command is the v1 warm-tier path.
    """
    from datetime import datetime, timezone

    from hfao.config import HFAOConfig

    cfg = HFAOConfig.from_env()
    project_id = project or cfg.project

    if cfg.backend != "duckdb":
        raise typer.BadParameter(
            "hfao parquet export is not supported with HFAO_BACKEND="
            f"{cfg.backend}; it uses DuckDB's COPY ... TO PARQUET"
        )

    now_utc = datetime.now(tz=timezone.utc)
    try:
        end = _as_utc(datetime.fromisoformat(date_to)) if date_to else now_utc
        start = (
            _as_utc(datetime.fromisoformat(date_from))
            if date_from
            else end - timedelta(days=7)
        )
    except ValueError as exc:
        raise typer.BadParameter(f"invalid ISO date/datetime: {exc}") from exc
    if end <= start:
        raise typer.BadParameter("--to must be after --from")

    out.mkdir(parents=True, exist_ok=True)

    with _open_backend(cfg) as backend:
        if not isinstance(backend, DuckDBBackend):  # pragma: no cover — guarded above
            raise typer.BadParameter("hfao parquet export requires HFAO_BACKEND=duckdb")
        shards = _export_duckdb_parquet(
            backend, project_id, start, end, out, now=now_utc
        )

    console = Console()
    if not shards:
        console.print(
            "[yellow]No closed hour partitions with data fully inside the "
            "requested range; nothing exported.[/yellow]"
        )
    console.print(
        f"[green]Exported {len(shards)} shard(s)[/green] from "
        f"{start.isoformat()} to {end.isoformat()} into {out}"
    )

    if hf_bucket:
        _upload_shards_to_hf(out, hf_bucket, project_id, shards)
        console.print(
            f"[green]Uploaded shards to hf://{hf_bucket}/hfao/v1/events/[/green]"
        )


def _as_utc(dt: datetime) -> datetime:
    """Treat naive datetimes as UTC; convert aware ones to UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _floor_hour(dt: datetime) -> datetime:
    return dt.replace(minute=0, second=0, microsecond=0)


def _export_duckdb_parquet(
    backend: DuckDBBackend,
    project_id: str,
    start: datetime,
    end: datetime,
    out: Path,
    *,
    now: datetime | None = None,
) -> list[Path]:
    """Materialise per-hour Parquet shards. Returns the written paths.

    Only *closed* hour partitions (§4.4) that lie fully inside
    ``[start, end)`` are written: a shard never holds rows outside the
    requested window, and the still-open current hour is never exported
    as if it were final. The project id is percent-encoded as DuckDB and
    Hive encode partition values, so ``org/app`` stays one path segment
    that their readers decode back (§16 Q-47).
    """
    start = _as_utc(start)
    end = _as_utc(end)
    now = _as_utc(now or datetime.now(timezone.utc))
    shards: list[Path] = []
    cur = _floor_hour(start)
    if cur < start:
        cur += timedelta(hours=1)
    last_end = min(_floor_hour(end), _floor_hour(now))
    while cur + timedelta(hours=1) <= last_end:
        hour_end = cur + timedelta(hours=1)
        partition = (
            out
            / f"project_id={quote(project_id, safe='')}"
            / f"year={cur.year:04d}"
            / f"month={cur.month:02d}"
            / f"day={cur.day:02d}"
            / f"hour={cur.hour:02d}"
        )
        partition.mkdir(parents=True, exist_ok=True)
        shard = partition / "part-0.parquet"
        rows = backend.export_events_to_parquet(
            project_id, start=cur, end=hour_end, out_path=shard.as_posix()
        )
        if rows > 0:
            shards.append(shard)
        elif shard.exists():
            shard.unlink()
        cur = hour_end
    return shards


def _upload_shards_to_hf(
    out: Path, hf_bucket: str, project_id: str, shards: list[Path]
) -> None:
    """Mirror local shards to an HF Bucket under hfao/v1/events/.

    ``project_id`` is already embedded in the local partition path
    (``out/project_id={project_id}/...``); the relative paths preserve it
    when uploaded, so the parameter is captured here only to make the
    contract explicit at the call site.
    """
    del project_id
    from huggingface_hub import HfApi

    api = HfApi()
    for shard in shards:
        rel = shard.relative_to(out)
        remote = f"hfao/v1/events/{rel.as_posix()}"
        api.upload_file(
            path_or_fileobj=str(shard),
            path_in_repo=remote,
            repo_id=hf_bucket,
            repo_type="dataset",
        )


@retention_app.command("set")
def retention_set(
    project: Annotated[str, typer.Argument(help="Project id.")],
    hot_days: Annotated[int, typer.Option(help="Hot-tier retention.")] = 30,
    warm_days: Annotated[
        int,
        typer.Option(
            help="Warm-tier retention (stored; not enforced until v1.1, §16 Q-13)."
        ),
    ] = 365,
    bodies_days: Annotated[int, typer.Option(help="Offloaded-body retention.")] = 90,
    enabled: Annotated[bool, typer.Option(help="Enable retention for this project.")] = True,
) -> None:
    """Create or update a project's retention policy (§6.4)."""
    from hfao.config import HFAOConfig
    from hfao.storage.control_plane import ControlPlane

    cfg = HFAOConfig.from_env()
    cp = ControlPlane(cfg.control_plane_dsn)
    cp.init_schema()
    try:
        policy = cp.upsert_retention_policy(
            project_id=project,
            hot_days=hot_days,
            warm_days=warm_days,
            bodies_days=bodies_days,
            enabled=enabled,
        )
    except KeyError:
        Console(stderr=True).print(
            f"[red]Cannot save a retention policy for project "
            f"{escape(project)!s}:[/red] it does not exist in the control plane."
        )
        raise typer.Exit(code=1) from None
    finally:
        cp.close()
    Console().print(
        f"[green]Saved retention policy[/green] for project {project}: {policy}"
    )


@retention_app.command("run")
def retention_run(
    project: Annotated[
        str | None,
        typer.Option(help="Project id; default: run for every project with a policy."),
    ] = None,
) -> None:
    """Run one retention pass against the configured projects (§6.4)."""
    from hfao.compute.retention import run_once
    from hfao.config import HFAOConfig
    from hfao.storage.control_plane import ControlPlane

    cfg = HFAOConfig.from_env()
    bodies_root = _bodies_root_for(cfg) if cfg.bodies_path else None
    console = Console()
    with _open_backend(cfg) as backend:
        cp: ControlPlane = (
            ControlPlane(cfg.control_plane_dsn)
            if project is None
            else _project_scoped_control_plane(cfg.control_plane_dsn, project)
        )
        cp.init_schema()
        try:
            if project is not None and not any(
                str(p["project_id"]) == project for p in cp.list_retention_policies()
            ):
                Console(stderr=True).print(
                    f"[red]no stored retention policy for project {project!r}; "
                    "nothing was purged[/red]"
                )
                raise typer.Exit(code=1)
            result = run_once(
                backend, cp, bodies_root=bodies_root, project_id=project
            )
        finally:
            cp.close()
    console.print(
        f"[green]Retention pass completed in "
        f"{(result.finished_at - result.started_at).total_seconds():.2f}s[/green]"
    )
    for pid, counts in result.per_project.items():
        console.print(
            f"  {pid}: events={counts['events']} "
            f"scores={counts['scores']} causal_edges={counts['causal_edges']}"
        )
    console.print(f"  body files pruned: {result.bodies_pruned}")
    if result.errors:
        for err in result.errors:
            console.print(f"  [yellow]error:[/yellow] {err}")


def _project_scoped_control_plane(dsn: str, project_id: str) -> ControlPlane:
    """A ControlPlane whose ``list_retention_policies`` returns one project.

    ``hfao retention run --project X`` must only purge X (§6.4). The
    worker's ``run_once`` iterates ``control.list_retention_policies()``
    for both the hot-tier purge and the body prune, so narrowing that one
    read scopes the whole pass without changing the worker's contract.
    """
    from typing import Any

    from hfao.storage.control_plane import ControlPlane as _ControlPlane

    class _ScopedControlPlane(_ControlPlane):
        def list_retention_policies(self) -> list[dict[str, Any]]:
            return [
                p
                for p in super().list_retention_policies()
                if str(p.get("project_id")) == project_id
            ]

    return _ScopedControlPlane(dsn)


@retention_app.command("show")
def retention_show(
    project: Annotated[
        str | None,
        typer.Option(help="Project id; default: list all policies."),
    ] = None,
) -> None:
    """Print the retention policy for a project (or all)."""
    from hfao.config import HFAOConfig
    from hfao.storage.control_plane import ControlPlane

    cfg = HFAOConfig.from_env()
    cp = ControlPlane(cfg.control_plane_dsn)
    cp.init_schema()
    console = Console()
    try:
        if project:
            policy = cp.get_retention_policy(project_id=project)
            console.print(policy)
            if policy.get("updated_at") is None:
                console.print(
                    "[yellow]no stored policy; §6.4 defaults shown, "
                    "not enforced[/yellow]"
                )
        else:
            for p in cp.list_retention_policies():
                console.print(p)
    finally:
        cp.close()


@user_app.command("add")
def user_add(
    username: Annotated[str, typer.Argument(help="Login name.")],
    role: Annotated[str, typer.Option(help="owner, admin, member or viewer (§13.2).")],
    workspace: Annotated[
        str, typer.Option(help="Workspace slug the user belongs to.")
    ] = "default",
) -> None:
    """Create a cockpit user; the cockpit asks for a login once one exists.

    The password is prompted for, or read from the first line of standard
    input when that is not a terminal. Restart a running `hfao up` after
    adding the first user.
    """
    from hfao.auth import users
    from hfao.auth.rbac import Role
    from hfao.storage.control_plane import ControlPlane

    if sys.stdin.isatty():
        password = typer.prompt("Password", hide_input=True, confirmation_prompt=True)
    else:
        password = sys.stdin.readline().rstrip("\r\n")

    cp = ControlPlane(HFAOConfig.from_env().control_plane_dsn)
    try:
        cp.init_schema()
        ws = cp.get_workspace_by_slug(workspace)
        if ws is None:
            if workspace != "default":
                raise ValueError(f"no workspace with slug {workspace!r}")
            ws = cp.create_workspace(slug="default", name="Default")
        users.create(
            cp,
            username=username,
            password=password,
            workspace_id=ws["id"],
            role=cast(Role, role),
        )
    except ValueError as exc:
        Console(stderr=True).print(
            f"[red]hfao user add:[/red] {escape(str(exc))}"
        )
        raise typer.Exit(code=1) from None
    finally:
        cp.close()
    Console().print(
        f"[green]Created user[/green] {escape(username)}: "
        f"role {role}, workspace {escape(workspace)}"
    )


__all__ = ["app", "render_dashboard"]


if __name__ == "__main__":
    # ``python -m hfao.cli up`` (SPEC §10.1) and the container entrypoints
    # invoke the module directly; without this guard they were no-ops.
    app()
