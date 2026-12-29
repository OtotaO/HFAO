"""Monitor / alert engine (SPEC §8.4).

Three pieces:

  * :class:`SQLGenerator` — pluggable NL→SQL backend. Built-ins:
      - :class:`KeywordTemplateGenerator` — deterministic, keyword-driven
        templates over the canonical schema. Used by the cockpit's preview
        (PR #10) and as the test-friendly default.
      - :class:`LLMSQLGenerator` — judge-model-driven, JSON-mode constrained;
        needs a judge exposing plain-text completion (:class:`TextCompleter`)
        and otherwise falls back to the keyword templates.
  * :class:`MonitorEngine` — evaluates a monitor's frozen SQL via the storage
    backend's ``execute_readonly_sql`` (per-project scoped), checks the
    threshold, records an :class:`Alert`, dispatches to configured webhook
    channels.
  * :func:`create_monitor` — top-level helper: NL → SQL (one-shot, on create),
    persisted via the control plane.

Per §8.4 the SQL is **frozen on creation** — :class:`MonitorEngine.evaluate`
never re-asks the LLM. Re-running NL→SQL on every tick would silently change
semantics and is explicitly not the contract.

The third automated insight surface lands here: combined with the Causal
Attribution (PR #12) and the Eval Engine (PR #13), the Monitor Engine
*automatically* fires alerts when KPIs drift — closing the loop from raw
agent traces to actionable outbound signals.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import re
import socket
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Protocol, cast, get_args, runtime_checkable

import httpx

from hfao.compute.periodic import ProjectWorker
from hfao.schema.events import ObservationType
from hfao.schema.monitors import Alert, Monitor, MonitorOperator
from hfao.storage import QueryCancelledError
from hfao.webhooks import ChannelError, parse_channel, resolve_channel

if TYPE_CHECKING:
    from hfao.compute.causal.judge import Judge
    from hfao.storage import StorageBackend
    from hfao.storage.control_plane import ControlPlane


log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# NL → SQL — two backends
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class GeneratedSQL:
    """Output of :class:`SQLGenerator`. Carries provenance so the cockpit /
    MCP can show users which backend produced the SQL (and whether it was a
    deterministic template vs. an LLM)."""

    sql: str
    backend: str
    matched_template: str | None = None


class SQLGenerator(Protocol):
    """Produces the frozen SQL for a monitor from its NL description.

    The contract is **deterministic** for a given (description, window) pair
    when the backend is one of the built-in template generators; LLM-backed
    generators may return different SQL across calls and so should be
    invoked at monitor creation time only.
    """

    backend: str

    def generate(self, *, description: str, window: str) -> GeneratedSQL: ...


@dataclass(frozen=True)
class KeywordTemplateGenerator:
    """Keyword-driven NL→SQL. Covers the most common KPIs the cockpit
    advertises (error rate, total cost, p95 latency, token usage).

    Returns SQL the storage backend's ``execute_readonly_sql`` will accept:
    canonical schema only, single statement, SELECT-prefixed.
    """

    backend: str = "keyword_template"

    def generate(self, *, description: str, window: str) -> GeneratedSQL:
        text = (description or "").lower()
        window_clause = _window_clause(window)
        for keywords, template, label in _TEMPLATES:
            if all(_has_word(text, k) for k in keywords):
                sql = template.replace("{WINDOW}", window_clause)
                return GeneratedSQL(
                    sql=sql, backend=self.backend, matched_template=label
                )
        # Default: total event count over the window — always works.
        return GeneratedSQL(
            sql=(
                "SELECT count() AS value FROM events_current "
                f"WHERE start_time >= {window_clause}"
            ),
            backend=self.backend,
            matched_template="default_count",
        )


def _has_word(text: str, keyword: str) -> bool:
    """Whole-word match (plural tolerated): "rate" must not hit "accelerate".

    Words are runs of letters/digits, so ``_`` and ``-`` separate them:
    snake_case KPI names such as ``error_rate`` / ``total_cost_usd`` /
    ``p95_latency`` match their templates (``\\b`` treats ``_`` as a word
    character and would not).
    """
    return (
        re.search(rf"(?<![a-z0-9]){re.escape(keyword)}s?(?![a-z0-9])", text)
        is not None
    )


# Ordered most-specific first: multi-keyword templates are tried before the
# single-keyword ``cost`` template so "p95 latency per cost center" is a
# latency monitor, not a cost monitor.
_TEMPLATES: tuple[tuple[tuple[str, ...], str, str], ...] = (
    (
        ("error", "rate"),
        (
            "SELECT (count() FILTER (WHERE status = 'error') * 1.0) "
            "/ NULLIF(count(), 0) AS value "
            "FROM events_current WHERE start_time >= {WINDOW}"
        ),
        "error_rate",
    ),
    (
        ("latency", "p95"),
        (
            "SELECT COALESCE(quantile_cont(duration_ms, 0.95), 0.0) AS value "
            "FROM events_current "
            "WHERE start_time >= {WINDOW} AND duration_ms IS NOT NULL"
        ),
        "latency_p95_ms",
    ),
    (
        ("token", "usage"),
        (
            "SELECT COALESCE(SUM(total_tokens), 0) AS value "
            "FROM events_current WHERE start_time >= {WINDOW}"
        ),
        "total_tokens",
    ),
    (
        ("cost",),
        (
            "SELECT COALESCE(SUM(total_cost_usd), 0.0) AS value "
            "FROM events_current WHERE start_time >= {WINDOW}"
        ),
        "total_cost_usd",
    ),
)


_WINDOW_RE = re.compile(r"^\s*(\d+)\s*([smhdw])\s*$", re.IGNORECASE)
_WINDOW_UNITS = {
    "s": ("SECOND", 1),
    "m": ("MINUTE", 60),
    "h": ("HOUR", 3600),
    "d": ("DAY", 86400),
    "w": ("WEEK", 604800),
}


def _window_clause(window: str) -> str:
    """Render a SQL fragment for ``start_time >= now() - INTERVAL ...``."""
    match = _WINDOW_RE.match(window)
    if not match:
        # Fall back to one hour; never emit invalid SQL.
        return "now() - INTERVAL '1 HOUR'"
    qty, unit = int(match.group(1)), match.group(2).lower()
    sql_unit, _seconds = _WINDOW_UNITS[unit]
    return f"now() - INTERVAL '{qty} {sql_unit}'"


def _validate_window(window: str) -> None:
    """Reject a window the SQL templates cannot express faithfully."""
    match = _WINDOW_RE.match(window or "")
    if not match or int(match.group(1)) <= 0:
        raise ValueError(
            f"invalid monitor window: {window!r} (expected e.g. '5m', '1h', '24h')"
        )


def parse_window_seconds(window: str) -> int:
    """Return the window length in seconds (used by the runner cadence)."""
    match = _WINDOW_RE.match(window)
    if not match:
        return 3600
    qty, unit = int(match.group(1)), match.group(2).lower()
    _sql_unit, seconds = _WINDOW_UNITS[unit]
    return qty * seconds


LLM_SQL_SYSTEM_PROMPT = (
    "You are an HFAO monitor generator. Translate a natural-language "
    "description into a SINGLE SQL statement against the canonical schema. "
    "Allowed tables: events_current, scores, causal_edges, cost_daily. "
    "Return ONLY JSON: {\"sql\": \"SELECT ... AS value FROM ...\"}. The query "
    "MUST return exactly one row with one numeric column named `value`. "
    "Use the configured window for time ranges: filter with "
    "`start_time >= now() - INTERVAL '<n> <UNIT>'` on events_current. "
    "Do not filter on project_id; the query is scoped to the project. "
    "events_current columns: trace_id, observation_id, parent_observation_id, "
    "session_id, user_id, environment, release, name, type ("
    + "|".join(f"'{t}'" for t in get_args(ObservationType))
    + "; tool calls are 'TOOL', LLM calls 'GENERATION'), start_time, "
    "end_time, duration_ms, status ('ok'|'error'|'unset'), status_message, "
    "model, prompt_tokens, completion_tokens, total_tokens, input_cost_usd, "
    "output_cost_usd, total_cost_usd, tool_call_names, agent_id, agent_role, "
    "prompt_name, prompt_version, prompt_label, tags. "
    "cost_daily columns: date, user_id, agent_id, model, prompt_name, "
    "total_cost_usd, total_tokens, call_count. "
    "scores columns: trace_id, observation_id, name, value, string_value, "
    "source, timestamp."
)


@runtime_checkable
class TextCompleter(Protocol):
    """A judge that can return a plain-text completion for a system + user
    prompt. :class:`LLMSQLGenerator` needs this to send the NL description;
    judges that only implement causal ``attribute`` cannot generate SQL."""

    model: str

    def complete(self, *, system: str, user: str) -> str: ...


def _parse_llm_sql(reply: str) -> str | None:
    """Extract and sanity-check ``{"sql": "..."}`` from an LLM reply.

    Accepts only a single SELECT / WITH statement; anything else returns
    ``None`` so the caller falls back to the keyword template. Anthropic has
    no JSON mode, so the object may come in a code fence.
    """
    try:
        parsed: Any = json.loads(reply[reply.find("{") : reply.rfind("}") + 1])
    except (TypeError, ValueError):
        return None
    if not isinstance(parsed, dict):
        return None
    raw: Any = cast("dict[str, Any]", parsed).get("sql")
    if not isinstance(raw, str):
        return None
    sql = raw.strip().rstrip(";").strip()
    if not sql or ";" in sql:
        return None
    head = sql.split(None, 1)[0].lower()
    if head not in ("select", "with"):
        return None
    return sql


@dataclass
class LLMSQLGenerator(SQLGenerator):
    """LLM-driven generator. The judge is asked for JSON-only output; the
    runner falls back to the keyword template generator on any failure so
    the monitor is never created with empty SQL.

    The judge must implement :class:`TextCompleter`. A judge that does not
    (e.g. :class:`hfao.compute.causal.judge.DeterministicJudge`) is never
    called; the keyword template is used and labelled
    ``llm_fallback:keyword_template``.
    """

    judge: Judge | TextCompleter | None = None
    backend: str = "llm"
    _fallback: KeywordTemplateGenerator = field(
        default_factory=KeywordTemplateGenerator, init=False, repr=False
    )

    def generate(self, *, description: str, window: str) -> GeneratedSQL:
        if self.judge is None:
            from hfao.compute.causal.judge import select_judge
            from hfao.config import HFAOConfig

            self.judge = select_judge(HFAOConfig.from_env())
        judge = self.judge
        if isinstance(judge, TextCompleter):
            prompt = json.dumps({"description": description, "window": window})
            try:
                reply = judge.complete(system=LLM_SQL_SYSTEM_PROMPT, user=prompt)
                sql = _parse_llm_sql(reply)
                if sql is not None:
                    return GeneratedSQL(sql=sql, backend=f"llm:{judge.model}")
                log.warning(
                    "LLMSQLGenerator: judge reply was not a single SELECT; "
                    "falling back to template"
                )
            except Exception as exc:  # noqa: BLE001 — fall through to template
                log.warning(
                    "LLMSQLGenerator failed; falling back to template: %s", exc
                )
        else:
            log.info(
                "LLMSQLGenerator: judge %s has no text completion; using template",
                type(judge).__name__,
            )
        fallback = self._fallback.generate(description=description, window=window)
        return GeneratedSQL(
            sql=fallback.sql,
            backend=f"llm_fallback:{self._fallback.backend}",
            matched_template=fallback.matched_template,
        )


# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class MonitorEvaluation:
    """The result of one ``MonitorEngine.evaluate`` call."""

    monitor_id: str
    # ``None`` when the query produced no numeric value (no rows, NULL,
    # non-numeric or non-finite) — "no data" is never treated as a 0.
    actual_value: float | None
    threshold_breached: bool
    message: str
    alert: Alert | None


# Limits of one webhook delivery: each network operation, and the whole of it.
_WEBHOOK_OP_TIMEOUT_S = 5.0
_WEBHOOK_TOTAL_TIMEOUT_S = 10.0


class _Cutoff:
    """Ends a delivery at its deadline by shutting its socket down.

    httpx timeouts restart with every read, so a receiver that sends one byte
    at a time would otherwise hold the worker for as long as it likes. The
    socket is learnt from httpx's ``trace`` request extension.
    """

    def __init__(self, seconds: float) -> None:
        self._deadline = time.monotonic() + seconds
        self._lock = threading.Lock()
        self._sock: socket.socket | None = None
        self._expired = False
        self._timer = threading.Timer(seconds, self._expire)
        self._timer.daemon = True

    def __enter__(self) -> _Cutoff:
        self._timer.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._timer.cancel()

    def remaining(self) -> float:
        return self._deadline - time.monotonic()

    def trace(self, event: str, info: dict[str, Any]) -> None:
        if event in ("connection.connect_tcp.complete", "connection.start_tls.complete"):
            with self._lock:
                self._sock = info["return_value"].get_extra_info("socket")
                self._shut()

    def _expire(self) -> None:
        with self._lock:
            self._expired = True
            self._shut()

    def _shut(self) -> None:
        if self._expired and self._sock is not None:
            # Already closed, or handed over to TLS (whose handshake has a
            # total timeout of its own).
            with contextlib.suppress(OSError):
                # Not SSLSocket.shutdown, which drops the TLS state the
                # sending thread is still using.
                socket.socket.shutdown(self._sock, socket.SHUT_RDWR)


class _HideWebhookURL(logging.Filter):
    """Drops httpx's INFO line for requests sent by a webhook delivery.

    It holds the full URL, and a webhook URL is often itself the credential.
    """

    def __init__(self) -> None:
        super().__init__()
        self._sending = threading.local()

    def filter(self, record: logging.LogRecord) -> bool:
        return not getattr(self._sending, "active", False)

    @contextlib.contextmanager
    def active(self) -> Iterator[None]:
        self._sending.active = True
        try:
            yield
        finally:
            self._sending.active = False


_hide_webhook_url = _HideWebhookURL()
logging.getLogger("httpx").addFilter(_hide_webhook_url)


WebhookFn = Callable[[str, dict[str, Any]], tuple[bool, str | None]]


def http_webhook(url: str, payload: dict[str, Any]) -> tuple[bool, str | None]:
    """POST ``payload`` as JSON once. Returns ``(ok, error_message)``.

    Only http(s) URLs are posted to (§16 Q-34), and only when every address
    of the host is allowed (Q-33). The connection goes to one of the checked
    addresses, never to a second lookup of the name; the original name stays
    in the ``Host`` header and in TLS server-name and certificate checks.
    Environment proxies are not used because a proxy would do its own lookup.

    Redirects are not followed, and only a 2xx response is success. The error
    is ``unsupported channel``, a refused destination, ``HTTP <status>``, or
    ``HTTP request failed``: response bodies and exception text are not copied
    into ``delivery_errors``, and one bad channel cannot skip alert recording.
    The response body is not read, and a delivery that is not answered within
    ``_WEBHOOK_TOTAL_TIMEOUT_S`` fails, however slowly the receiver sends.
    """
    try:
        target = parse_channel(url)
        addresses = resolve_channel(target)
    except ChannelError as exc:
        return False, str(exc)
    except (OSError, UnicodeError):
        # UnicodeError: an over-long or empty DNS label fails IDNA encoding.
        return False, "HTTP request failed"
    with _hide_webhook_url.active(), _Cutoff(
        _WEBHOOK_TOTAL_TIMEOUT_S
    ) as cutoff, httpx.Client(
        # Built separately so that SSL_CERT_FILE still applies.
        verify=httpx.create_ssl_context(),
        trust_env=False,
        follow_redirects=False,
    ) as client:
        for address in addresses:
            remaining = cutoff.remaining()
            if remaining <= 0:
                break
            try:
                with client.stream(
                    "POST",
                    target.copy_with(host=address),
                    json=payload,
                    headers={"Host": target.netloc.decode("ascii")},
                    timeout=min(_WEBHOOK_OP_TIMEOUT_S, remaining),
                    extensions={
                        "sni_hostname": target.raw_host.decode("ascii"),
                        "trace": cutoff.trace,
                    },
                ) as resp:
                    status = resp.status_code
            except (httpx.ConnectError, httpx.ConnectTimeout):
                continue
            except httpx.HTTPError:
                break
            if not 200 <= status < 300:
                return False, f"HTTP {status}"
            return True, None
    return False, "HTTP request failed"


# How ``delivery_errors`` ends for a channel without an outcome. The second text
# also records that the channel has had its second try (Q-59).
_UNFINISHED = ": delivery not finished"
_UNFINISHED_AGAIN = ": delivery not finished, sent again after a restart"
# Older alerts are not sent again.
_RESEND_MAX_AGE = timedelta(hours=1)


class MonitorEngine:
    """Evaluates monitors and dispatches alerts.

    ``webhook`` is parameterised so AC tests can capture deliveries without
    standing up a real HTTP server. Production uses :func:`http_webhook`.
    """

    def __init__(
        self,
        backend: StorageBackend,
        control: ControlPlane,
        *,
        webhook: WebhookFn = http_webhook,
        router: Any = None,
        workspace_id: str | None = None,
    ) -> None:
        """``router`` is an optional :class:`hfao.compute.routing.InsightRouter`
        that fans persisted alerts through subscriptions (§16 Q-19). Typed
        ``Any`` to avoid an import cycle with ``compute.routing``."""
        self._backend = backend
        self.control = control
        self._webhook = webhook
        self._router = router
        self._workspace_id = workspace_id

    def evaluate(
        self, monitor: dict[str, Any] | Monitor
    ) -> MonitorEvaluation:
        """Run one monitor and emit an :class:`Alert` if its threshold breaks."""
        row = monitor if isinstance(monitor, dict) else _monitor_to_dict(monitor)
        project_id = str(row["project_id"])
        monitor_id = str(row["id"])
        actual = self._run_query(project_id, str(row["sql_query"]))
        threshold = float(row["threshold"])
        operator = str(row["operator"])
        if actual is None:
            self.control.mark_monitor_evaluated(
                project_id=project_id, monitor_id=monitor_id
            )
            return MonitorEvaluation(
                monitor_id=monitor_id,
                actual_value=None,
                threshold_breached=False,
                message="no data (query returned no numeric value) → ok",
                alert=None,
            )
        if not _compare(actual, operator, threshold):
            self.control.mark_monitor_evaluated(
                project_id=project_id, monitor_id=monitor_id
            )
            return MonitorEvaluation(
                monitor_id=monitor_id,
                actual_value=actual,
                threshold_breached=False,
                message=(
                    f"value={actual:.4f} {operator} {threshold:.4f} → ok"
                ),
                alert=None,
            )
        # Threshold breached. The alert is recorded before anything else: the
        # monitor is not due again for a whole window, and the process may be
        # stopped during a delivery.
        message = (
            f"{row['name']!s}: value={actual:.4f} {operator} {threshold:.4f} "
            f"over {row['window']!s}"
        )
        channels = _parse_channels(row.get("channels"))
        fired_at = datetime.now(timezone.utc).isoformat()
        record = self.control.record_alert(
            project_id=project_id,
            monitor_id=monitor_id,
            fired_at=fired_at,
            actual_value=actual,
            threshold=threshold,
            operator=operator,
            message=message,
            delivery_errors=[url + _UNFINISHED for url in channels],
        )
        self.control.mark_monitor_evaluated(
            project_id=project_id, monitor_id=monitor_id
        )
        delivered: list[str] = []
        errors: list[str] = []
        payload = _alert_payload({**record, **row, "monitor_name": row["name"]})
        for n, url in enumerate(channels, 1):
            error = self._send(url, payload)
            if error is None:
                delivered.append(url)
            else:
                errors.append(error)
            if n < len(channels):
                # A restart must repeat the unfinished channels only (Q-59).
                with contextlib.suppress(Exception):  # the last update counts
                    self.control.update_alert_delivery(
                        str(record["id"]),
                        channels_notified=delivered,
                        delivery_errors=errors + [u + _UNFINISHED for u in channels[n:]],
                    )
        record = self.control.update_alert_delivery(
            str(record["id"]), channels_notified=delivered, delivery_errors=errors
        )
        # Q-19: fan the alert through the subscription router. Alerts route
        # under the implicit kind "threshold_breach_implicit" so subscribers
        # can target them the same way as anomaly insights of that kind.
        if self._router is not None:
            try:
                self._router.route_insight(
                    project_id=project_id,
                    kind="threshold_breach_implicit",
                    signal_name=str(row["name"]),
                    severity="warning",
                    payload={
                        "alert_id": record.get("id"),
                        "monitor_id": monitor_id,
                        "project_id": project_id,
                        "monitor_name": row["name"],
                        "actual_value": actual,
                        "threshold": threshold,
                        "operator": operator,
                        "window": row["window"],
                        "message": message,
                        "fired_at": fired_at,
                    },
                    workspace_id=self._workspace_id
                    or self.control.get_project(project_id)["workspace_id"],
                )
            except Exception:  # noqa: BLE001 — routing never blocks alert persistence
                log.exception("MonitorEngine: router failed for monitor %s", monitor_id)
        return MonitorEvaluation(
            monitor_id=monitor_id,
            actual_value=actual,
            threshold_breached=True,
            message=message,
            alert=_alert_from_row(record),
        )

    def _send(self, url: str, payload: dict[str, Any]) -> str | None:
        """Deliver to one channel; returns its ``delivery_errors`` entry, if any."""
        try:
            ok, err = self._webhook(url, payload)
        except Exception as exc:  # noqa: BLE001 — a raising channel must not lose the alert
            ok, err = False, f"{type(exc).__name__}: {exc}"
        return None if ok else f"{url}: {err or 'delivery failed'}"

    def resend_unfinished(
        self, *, project_id: str | None = None, stop: threading.Event | None = None
    ) -> None:
        """Repeat, once, the deliveries a previous process did not finish (Q-59).

        For start-up, before anything is evaluated: a delivery that is still
        running looks the same. Each channel is marked before it is sent, so
        neither another worker nor a later start sends it a third time.
        """
        since = datetime.now(timezone.utc) - _RESEND_MAX_AGE
        for row in self.control.list_undelivered_alerts(since=since, project_id=project_id):
            alert_id = str(row["id"])
            payload = _alert_payload(row)
            delivered = _parse_channels(row["channels_notified"])
            errors = _parse_channels(row["delivery_errors"])
            for entry in list(errors):
                # Another worker may have taken it since the list was read.
                if not entry.endswith(_UNFINISHED) or entry not in errors:
                    continue
                age = datetime.now(timezone.utc) - _parse_iso(row["fired_at"])
                if (stop is not None and stop.is_set()) or age >= _RESEND_MAX_AGE:
                    return
                url = entry.removesuffix(_UNFINISHED)
                at = errors.index(entry)
                marked = [*errors[:at], url + _UNFINISHED_AGAIN, *errors[at + 1 :]]
                if not self.control.swap_alert_delivery(
                    alert_id, was=errors, channels_notified=delivered, delivery_errors=marked
                ):
                    break  # another worker has it
                log.info("sending alert %s to a channel again", alert_id)
                delivered, errors = self._record_second_try(
                    alert_id, url, self._send(url, payload)
                )

    def _record_second_try(
        self, alert_id: str, url: str, error: str | None
    ) -> tuple[list[str], list[str]]:
        """Replace the mark of a second try by its outcome; returns the new state.

        Another worker may have marked or finished other channels meanwhile, so
        this starts from the stored state, again until nobody was in between.
        """
        while (row := self.control.get_alert(alert_id)) is not None:
            delivered = _parse_channels(row["channels_notified"])
            marked = _parse_channels(row["delivery_errors"])
            if url + _UNFINISHED_AGAIN not in marked:
                return delivered, marked
            at = marked.index(url + _UNFINISHED_AGAIN)
            errors = [*marked[:at], *([] if error is None else [error]), *marked[at + 1 :]]
            if error is None:
                delivered.append(url)
            if self.control.swap_alert_delivery(
                alert_id, was=marked, channels_notified=delivered, delivery_errors=errors
            ):
                return delivered, errors
        return [], []  # the project was deleted

    def evaluate_all_enabled(
        self, *, project_id: str
    ) -> list[MonitorEvaluation]:
        """Evaluate every enabled monitor in a project once.

        A monitor that raises (e.g. its frozen SQL references a missing
        table) is logged and skipped; the rest are still evaluated. Only
        monitors that evaluated appear in the result.
        """
        monitors = self.control.list_monitors(
            project_id=project_id, only_enabled=True
        )
        return self._evaluate_each(monitors)

    def evaluate_due(
        self,
        *,
        project_id: str,
        now: datetime | None = None,
        stop: threading.Event | None = None,
    ) -> list[MonitorEvaluation]:
        """Evaluate the enabled monitors whose ``window`` has elapsed since
        their ``last_evaluated_at`` (or that were never evaluated).

        This is the :class:`MonitorWorker` cadence: the worker ticks every
        ``interval_s`` but each monitor runs at most once per its window, so
        a breached 24h monitor alerts once a day rather than every minute.
        No further monitor is started once ``stop`` is set.
        """
        now = now or datetime.now(timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        monitors = self.control.list_monitors(
            project_id=project_id, only_enabled=True
        )
        due = [m for m in monitors if _is_due(m, now)]
        return self._evaluate_each(due, stop)

    def _evaluate_each(
        self, monitors: list[dict[str, Any]], stop: threading.Event | None = None
    ) -> list[MonitorEvaluation]:
        out: list[MonitorEvaluation] = []
        for m in monitors:
            if stop is not None and stop.is_set():
                break
            try:
                out.append(self.evaluate(m))
            except QueryCancelledError:
                raise
            except Exception:  # noqa: BLE001 — one bad monitor must not block the rest
                log.exception("monitor %s evaluation failed; continuing", m.get("id"))
        return out

    def _run_query(self, project_id: str, sql: str) -> float | None:
        rows = self._backend.execute_readonly_sql(project_id, sql)
        if not rows:
            return None
        first = rows[0]
        if "value" in first:
            return _coerce_float(first["value"])
        # Caller may have omitted the alias — take the first column.
        first_key = next(iter(first.keys()))
        return _coerce_float(first[first_key])


def _alert_payload(row: dict[str, Any]) -> dict[str, Any]:
    """What a channel receives, from an alert row and its monitor's fields."""
    return {
        "monitor_id": str(row["monitor_id"]),
        "monitor_name": row["monitor_name"],
        "project_id": str(row["project_id"]),
        "actual_value": float(row["actual_value"]),
        "threshold": float(row["threshold"]),
        "operator": str(row["operator"]),
        "window": row["window"],
        "message": row["message"],
        "nl_description": row["nl_description"],
    }


def _coerce_float(value: Any) -> float | None:
    """Numeric value or ``None`` for NULL / non-numeric / non-finite."""
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _is_due(row: dict[str, Any], now: datetime) -> bool:
    raw = row.get("last_evaluated_at")
    if not raw:
        return True
    try:
        last = _parse_iso(raw)
    except ValueError:
        return True
    if last.tzinfo is None:
        last = last.replace(tzinfo=timezone.utc)
    window_s = parse_window_seconds(str(row.get("window") or ""))
    return (now - last).total_seconds() >= window_s


_OPS: dict[MonitorOperator, Callable[[float, float], bool]] = {
    "gt": lambda a, b: a > b,
    "lt": lambda a, b: a < b,
    "gte": lambda a, b: a >= b,
    "lte": lambda a, b: a <= b,
    "eq": lambda a, b: a == b,
}


def _compare(value: float, operator: str, threshold: float) -> bool:
    op = _OPS.get(operator)  # type: ignore[arg-type]
    if op is None:
        raise ValueError(f"unknown operator: {operator!r}")
    return op(value, threshold)


def _parse_channels(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(c) for c in raw]  # type: ignore[arg-type]
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [str(c) for c in parsed]  # type: ignore[arg-type]
        except json.JSONDecodeError:
            pass
    return []


def _monitor_to_dict(monitor: Monitor) -> dict[str, Any]:
    return {
        "project_id": monitor.project_id,
        "id": monitor.id,
        "name": monitor.name,
        "nl_description": monitor.nl_description,
        "sql_query": monitor.sql_query,
        "threshold": monitor.threshold,
        "operator": monitor.operator,
        "window": monitor.window,
        "channels": list(monitor.channels),
        "enabled": monitor.enabled,
    }


def _alert_from_row(row: dict[str, Any]) -> Alert:
    return Alert(
        id=str(row["id"]),
        project_id=str(row["project_id"]),
        monitor_id=str(row["monitor_id"]),
        fired_at=_parse_iso(row["fired_at"]),
        actual_value=float(row["actual_value"]),
        threshold=float(row["threshold"]),
        operator=row["operator"],
        message=str(row["message"]),
        channels_notified=_parse_channels(row.get("channels_notified")),
        delivery_errors=_parse_channels(row.get("delivery_errors")),
    )


def _parse_iso(raw: Any) -> datetime:
    if isinstance(raw, datetime):
        return raw
    text = str(raw)
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    return datetime.fromisoformat(text)


# --------------------------------------------------------------------------- #
# Top-level create helper
# --------------------------------------------------------------------------- #


def default_sql_generator() -> KeywordTemplateGenerator | LLMSQLGenerator:
    """§8.4: NL→SQL uses the configured judge model when one is usable.

    With no usable judge (no SDK / credential for any rung of the Q-1
    chain) the keyword template is used directly, as before.
    """
    from hfao.compute.causal.judge import select_usable_judge
    from hfao.config import HFAOConfig

    judge = select_usable_judge(HFAOConfig.from_env())
    if judge is None:
        return KeywordTemplateGenerator()
    return LLMSQLGenerator(judge=judge)


def create_monitor(
    control: ControlPlane,
    *,
    project_id: str,
    name: str,
    nl_description: str,
    threshold: float,
    operator: str,
    window: str,
    channels: list[str] | None = None,
    enabled: bool = True,
    generator: SQLGenerator | None = None,
) -> dict[str, Any]:
    """NL → SQL (one-shot) → persist via the control plane.

    Per §8.4 the SQL is frozen at this point. Editing the SQL later is a
    deliberate update; the engine never regenerates it from the description.
    Without an explicit ``generator`` the configured judge writes the SQL
    (:func:`default_sql_generator`).
    """
    _validate_window(window)
    gen = generator or default_sql_generator()
    sql = gen.generate(description=nl_description, window=window).sql
    return control.create_monitor(
        project_id=project_id,
        name=name,
        nl_description=nl_description,
        sql_query=sql,
        threshold=threshold,
        operator=operator,
        window=window,
        channels=channels,
        enabled=enabled,
    )


# --------------------------------------------------------------------------- #
# Worker — periodic evaluation across all enabled monitors
# --------------------------------------------------------------------------- #


class MonitorWorker(ProjectWorker):
    """Periodically evaluate enabled monitors, of one project or (without a
    ``project_id``) of every project. Best-effort: any individual monitor
    failure is logged and the loop continues.

    The worker wakes every ``interval_s`` (tick granularity) but evaluates
    each monitor at most once per its ``window`` via
    :meth:`MonitorEngine.evaluate_due`. Its first tick also repeats the
    deliveries a previous process left unfinished (Q-59)."""

    DEFAULT_INTERVAL_S = 60

    def __init__(
        self,
        engine: MonitorEngine,
        *,
        project_id: str | None = None,
        interval_s: int = DEFAULT_INTERVAL_S,
    ) -> None:
        super().__init__(
            engine.control,
            project_id=project_id,
            name="hfao-monitor-worker",
            interval_s=max(1, int(interval_s)),
        )
        self._engine = engine
        self._resent = False

    def tick(self) -> None:
        if not self._resent:
            try:
                self._engine.resend_unfinished(project_id=self._project_id, stop=self._stop)
                self._resent = True
            except Exception:  # noqa: BLE001 — the monitors still run
                log.exception("repeating unfinished deliveries failed; will retry")
        super().tick()

    def run_project(self, project_id: str) -> None:
        self._engine.evaluate_due(project_id=project_id, stop=self._stop)


__all__ = [
    "LLM_SQL_SYSTEM_PROMPT",
    "Alert",
    "GeneratedSQL",
    "KeywordTemplateGenerator",
    "LLMSQLGenerator",
    "Monitor",
    "MonitorEngine",
    "MonitorEvaluation",
    "MonitorWorker",
    "SQLGenerator",
    "TextCompleter",
    "WebhookFn",
    "create_monitor",
    "default_sql_generator",
    "http_webhook",
    "parse_window_seconds",
]
