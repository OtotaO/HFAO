"""Outbound and MCP resolutions: SPEC §16 Q-32, Q-33, Q-34 and Q-36.

Webhook tests run real local HTTP(S) servers and replace only name lookup.
MCP tests go through a real Streamable HTTP client, as in test_ac_9_mcp.py.
"""

from __future__ import annotations

import datetime as dt
import importlib
import json
import os
import socket
import sqlite3
import ssl
import sys
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from ipaddress import ip_address
from pathlib import Path
from typing import Any

import pytest
from hfao.compute.monitor import MonitorEngine, MonitorWorker, create_monitor, http_webhook
from hfao.compute.routing import InsightRouter
from hfao.config import HFAOConfig
from hfao.mcp_server.server import build_asgi_app
from hfao.schema.events import Observation
from hfao.storage import StorageBackend
from hfao.storage.clickhouse_backend import ClickHouseBackend
from hfao.storage.control_plane import ControlPlane
from hfao.storage.duckdb_backend import DuckDBBackend

from tests.acceptance.test_ac_9_mcp import (
    Env,
    _call_error,
    _call_ok,
    _client,
    _eval_scores,
    _run,
    _running,
    _seed_dataset,
)

_ALLOW = "HFAO_WEBHOOK_ALLOW_PRIVATE"
_PUBLIC = "93.184.216.34"
_real_getaddrinfo = socket.getaddrinfo

# Refused whatever the setting is.
_ALWAYS_BLOCKED = [
    "http://169.254.169.254/latest/meta-data/",
    "http://2852039166/",  # 169.254.169.254 in decimal
    "http://0xa9.0xfe.0xa9.0xfe/",
    "http://025177524776/",  # and in octal
    "http://169.254.169.254./",
    "http://user:pw@169.254.169.254/",
    "http://hooks.example.com@169.254.169.254/",
    "http://[fe80::1]/",
    "http://[::ffff:169.254.169.254]/",
    "http://[64:ff9b::a9fe:a9fe]/",
    "http://[2002:a9fe:a9fe::1]/",
    "http://0.0.0.0/",
    "http://0/",
    "http://[::]/",
    "http://224.0.0.1/",
    "http://[ff02::1]/",
    "http://255.255.255.255/",
    "http://240.0.0.1/",
    "http://metadata.google.internal/computeMetadata/v1/",
    "http://METADATA.google.internal./",
    "http://100.100.100.200/",
    "http://[fd00:ec2::254]/",
]

# Refused unless HFAO_WEBHOOK_ALLOW_PRIVATE=true.
_PRIVATE = [
    "http://127.0.0.1:9000/hook",
    "http://127.1/",
    "http://2130706433/",
    "http://0x7f000001/",
    "http://0177.1/",
    "http://017700000001/",
    "http://127.0.0.1./",
    "http://localhost/",
    "http://10.0.0.5/",
    "http://172.16.3.4/",
    "http://192.168.1.1/",
    "http://100.64.0.1/",
    "http://[::1]/",
    "http://[fd12:3456::1]/",
    "http://[::ffff:10.0.0.5]/",
    "http://[64:ff9b::a00:5]/",
    "http://[2002:a00:5::1]/",
]

_NOT_HTTP = [
    "alice@example.com", "mailto:a@example.com", "ftp://h/x", "http:///x", "http://[::1",
    "hook", "",
    "http://0177.0.0.1/",  # dotted octal is not a valid URL host
]


@pytest.fixture(autouse=True)
def _default_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(_ALLOW, raising=False)


@pytest.fixture
def control(tmp_path: Path) -> Iterator[ControlPlane]:
    cp = ControlPlane(f"sqlite:///{tmp_path / 'cp.db'}")
    cp.init_schema()
    ws = cp.create_workspace(slug="acme", name="Acme")
    cp.create_project_with_id(project_id="p1", workspace_id=ws["id"], slug="p1", name="p1")
    yield cp
    cp.close()


@pytest.fixture
def backend() -> Iterator[DuckDBBackend]:
    b = DuckDBBackend(":memory:")
    b.init_schema()
    yield b
    b.close()


def _monitor(control: ControlPlane, *channels: str) -> dict[str, Any]:
    """A monitor that always breaches."""
    return create_monitor(
        control, project_id="p1", name="m", nl_description="total cost",
        threshold=-1.0, operator="gt", window="1h", channels=list(channels),
    )


def _subscription(control: ControlPlane, *channels: str) -> dict[str, Any]:
    return control.upsert_subscription(
        project_id="p1", subscriber_kind="role", subscriber_id="oncall",
        channels=list(channels),
    )


def _legacy_channels(tmp_path: Path, table: str, *channels: str) -> None:
    """Rewrite stored channels, as rows from before the check hold them."""
    con = sqlite3.connect(tmp_path / "cp.db")
    con.execute(f"UPDATE {table} SET channels = ?", (json.dumps(channels),))
    con.commit()
    con.close()


def _resolve(monkeypatch: pytest.MonkeyPatch, *answers: list[str]) -> list[str]:
    """Answer lookups of names with ``answers`` in turn (the last repeats)."""
    looked_up: list[str] = []

    def fake(host: Any, port: Any, *args: Any, **kwargs: Any) -> Any:
        name = host.decode() if isinstance(host, bytes) else host
        try:
            ip_address(name)
        except ValueError:
            looked_up.append(name)
            answer = answers[min(len(looked_up), len(answers)) - 1]
            if not answer:
                raise socket.gaierror(-2, "Name or service not known") from None
            return [
                info
                for address in answer
                for info in _real_getaddrinfo(address, port, type=socket.SOCK_STREAM)
            ]
        return _real_getaddrinfo(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", fake)
    return looked_up


class _Receiver:
    """A local HTTP(S) server that records what it was sent."""

    def __init__(self, tls: ssl.SSLContext | None = None, status: int = 204) -> None:
        self.requests: list[tuple[str, str, dict[str, Any]]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers["content-length"]))
                outer.requests.append((self.path, self.headers["host"], json.loads(body)))
                self.send_response(status)
                if status == 302:
                    self.send_header("Location", "/second")
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *_args: Any) -> None:
                pass

        self._server = HTTPServer(("127.0.0.1", 0), Handler)
        if tls is not None:
            self._server.socket = tls.wrap_socket(
                self._server.socket, server_side=True, do_handshake_on_connect=False
            )
        self.port = self._server.server_port
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> _Receiver:
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._server.shutdown()
        self._server.server_close()


# --------------------------------------------------------------------------- #
# Q-34: http(s) webhook channels only
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("channel", _NOT_HTTP)
@pytest.mark.parametrize("create", [_monitor, _subscription])
def test_create_rejects_non_http_channels(
    control: ControlPlane, create: Callable[..., Any], channel: str
) -> None:
    with pytest.raises(ValueError, match="unsupported channel .* http"):
        create(control, "https://hook.example/ok", channel)
    assert control.list_monitors(project_id="p1") == []
    assert control.list_subscriptions(project_id="p1") == []


def test_rejected_upsert_keeps_the_existing_subscription(control: ControlPlane) -> None:
    before = _subscription(control, "https://hook.example/ok")
    with pytest.raises(ValueError, match="unsupported channel"):
        _subscription(control, "alice@example.com")
    assert control.list_subscriptions(project_id="p1") == [before]


def test_control_plane_create_monitor_rejects_email(control: ControlPlane) -> None:
    with pytest.raises(ValueError, match="unsupported channel"):
        control.create_monitor(
            project_id="p1", name="m", nl_description="d", sql_query="SELECT 1",
            threshold=0.0, operator="gt", window="1h", channels=["alice@example.com"],
        )


def test_mcp_create_subscription_rejects_bad_channels() -> None:
    env = Env()
    args = {"project": env.project_a, "subscriber_kind": "role", "subscriber_id": "oncall"}
    with _running(build_asgi_app(HFAOConfig(), env.backend, env.control)) as url:
        email = _call_error(
            url, env.key_a, "create_subscription", {**args, "channels": ["a@example.com"]}
        )
        private = _call_error(
            url, env.key_a, "create_subscription", {**args, "channels": ["http://10.0.0.5/"]}
        )
    assert "unsupported channel" in email
    assert _ALLOW in private
    assert env.control.list_subscriptions(project_id=env.project_a) == []
    assert env.control.list_audit(env.ws_a_id) == []


def test_cockpit_create_monitor_rejects_bad_channels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HFAO_DUCKDB_PATH", str(tmp_path / "h.duckdb"))
    monkeypatch.setenv("HFAO_CONTROL_PLANE_DSN", f"sqlite:///{tmp_path / 'c.db'}")
    monkeypatch.setenv("HFAO_BODIES_PATH", str(tmp_path / "bodies"))
    sys.modules.pop("apps.cockpit.cockpit", None)
    cockpit = importlib.import_module("apps.cockpit.cockpit")
    try:
        for channels, error in (
            ("alice@example.com", "unsupported channel"),
            ("https://hook.example/ok, http://127.0.0.1/x", _ALLOW),
        ):
            with pytest.raises(ValueError, match=error):
                cockpit.cockpit_create_monitor("p", "m", "cost", 1.0, channels=channels)
        assert cockpit.cockpit_monitors_list("p") == []
    finally:
        sys.modules.pop("apps.cockpit.cockpit", None)


def test_legacy_email_channel_is_recorded_as_unsupported(
    control: ControlPlane, backend: DuckDBBackend, tmp_path: Path
) -> None:
    _monitor(control)
    _subscription(control)
    _legacy_channels(tmp_path, "monitors", "alice@example.com")
    _legacy_channels(tmp_path, "subscriptions", "bob@example.com")

    MonitorEngine(backend, control).evaluate_all_enabled(project_id="p1")
    [alert] = control.list_alerts(project_id="p1")
    assert json.loads(alert["delivery_errors"]) == ["alice@example.com: unsupported channel"]
    assert json.loads(alert["channels_notified"]) == []

    routed = InsightRouter(control=control).route_insight(
        project_id="p1", kind="spike", signal_name="cost", severity="warning", payload={}
    )
    assert len(routed.webhook_failures) == 1
    assert routed.webhook_failures[0].endswith("bob@example.com: unsupported channel")


# --------------------------------------------------------------------------- #
# Q-33: webhook destinations
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("allow", ["false", "true"])
@pytest.mark.parametrize("url", _ALWAYS_BLOCKED)
def test_link_local_and_special_addresses_are_always_blocked(
    control: ControlPlane, monkeypatch: pytest.MonkeyPatch, url: str, allow: str
) -> None:
    monkeypatch.setenv(_ALLOW, allow)
    for create in (_monitor, _subscription):
        with pytest.raises(ValueError, match="blocked destination address"):
            create(control, url)
    assert http_webhook(url, {}) == (False, "blocked destination address")


@pytest.mark.parametrize("url", _PRIVATE)
def test_private_addresses_need_the_setting(
    control: ControlPlane, monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    for create in (_monitor, _subscription):
        with pytest.raises(ValueError, match=_ALLOW):
            create(control, url)
    ok, error = http_webhook(url, {})
    assert ok is False
    assert error is not None and _ALLOW in error

    monkeypatch.setenv(_ALLOW, "true")
    _monitor(control, url)
    _subscription(control, url)


@pytest.mark.parametrize("bad", ["10.0.0.5", "169.254.169.254", "::1", "fe80::1"])
def test_one_refused_address_refuses_the_name(
    control: ControlPlane, monkeypatch: pytest.MonkeyPatch, bad: str
) -> None:
    _resolve(monkeypatch, [_PUBLIC, bad])
    with pytest.raises(ValueError, match="destination address"):
        _monitor(control, "https://mixed.example/hook")
    ok, error = http_webhook("https://mixed.example/hook", {})
    assert ok is False
    assert error is not None and "destination address" in error


def test_public_and_unresolvable_names_are_accepted_at_create(
    control: ControlPlane, monkeypatch: pytest.MonkeyPatch
) -> None:
    _resolve(monkeypatch, [_PUBLIC])
    _monitor(control, "https://hook.example/x", f"https://user:pw@{_PUBLIC}/x")
    _resolve(monkeypatch, [])
    _monitor(control, "https://down.example/x")
    assert http_webhook("https://down.example/x", {}) == (False, "HTTP request failed")


def test_name_that_turns_private_is_blocked_and_recorded(
    control: ControlPlane, backend: DuckDBBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Allowed at create, refused at send; the worker pass goes on."""
    with _Receiver() as receiver:
        url = f"http://hook.example:{receiver.port}/x"
        _resolve(monkeypatch, [_PUBLIC], ["127.0.0.1"])
        monitor = _monitor(control, url)
        worker = MonitorWorker(MonitorEngine(backend, control), project_id="p1")
        worker.start()
        try:
            for _ in range(200):
                if control.list_alerts(project_id="p1"):
                    break
                threading.Event().wait(0.05)
            assert worker._thread is not None and worker._thread.is_alive()
        finally:
            worker.stop()
        assert receiver.requests == []
    [alert] = control.list_alerts(project_id="p1")
    assert alert["monitor_id"] == monitor["id"]
    assert json.loads(alert["channels_notified"]) == []
    [error] = json.loads(alert["delivery_errors"])
    assert error.startswith(f"{url}: private destination address")


def test_send_connects_to_the_checked_address(monkeypatch: pytest.MonkeyPatch) -> None:
    """The name is looked up once, so a rebinding answer is never used."""
    monkeypatch.setenv(_ALLOW, "true")
    with _Receiver() as receiver:
        looked_up = _resolve(monkeypatch, ["127.0.0.1"], ["169.254.169.254"])
        assert http_webhook(f"http://hook.example:{receiver.port}/a?b=1", {"k": 1}) == (True, None)
        assert looked_up == ["hook.example"]
        assert receiver.requests == [("/a?b=1", f"hook.example:{receiver.port}", {"k": 1})]


def test_send_tries_the_next_checked_address(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(_ALLOW, "true")
    with _Receiver() as receiver:
        _resolve(monkeypatch, ["127.0.0.2", "127.0.0.1"])  # nothing listens on the first
        assert http_webhook(f"http://hook.example:{receiver.port}/", {}) == (True, None)
        assert len(receiver.requests) == 1


def test_send_ignores_environment_proxies(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(_ALLOW, "true")
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    with _Receiver() as proxy, _Receiver() as receiver:
        for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
            monkeypatch.setenv(name, f"http://127.0.0.1:{proxy.port}")
        assert http_webhook(f"http://127.0.0.1:{receiver.port}/", {}) == (True, None)
        assert (len(proxy.requests), len(receiver.requests)) == (0, 1)


def test_send_does_not_follow_redirects(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(_ALLOW, "true")
    with _Receiver(status=302) as receiver:
        assert http_webhook(f"http://127.0.0.1:{receiver.port}/", {}) == (False, "HTTP 302")
        assert len(receiver.requests) == 1


def _self_signed(tmp_path: Path, name: str) -> tuple[Path, Path]:
    pytest.importorskip("cryptography")
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, name)])
    now = dt.datetime.now(dt.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(days=1))
        .not_valid_after(now + dt.timedelta(days=1))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName(name)]), critical=False)
        .sign(key, hashes.SHA256())
    )
    cert_path, key_path = tmp_path / "cert.pem", tmp_path / "key.pem"
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return cert_path, key_path


def test_https_checks_the_certificate_against_the_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pinning the address keeps server name, Host and certificate checks."""
    cert, key = _self_signed(tmp_path, "hook.example")
    monkeypatch.setenv("SSL_CERT_FILE", str(cert))
    monkeypatch.setenv(_ALLOW, "true")
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(cert, key)
    server_names: list[str | None] = []
    tls.sni_callback = lambda _sock, name, _ctx: server_names.append(name)
    with _Receiver(tls) as receiver:
        _resolve(monkeypatch, ["127.0.0.1"])
        assert http_webhook(f"https://hook.example:{receiver.port}/", {}) == (True, None)
        assert server_names == ["hook.example"]
        assert receiver.requests == [("/", f"hook.example:{receiver.port}", {})]
        assert http_webhook(f"https://other.example:{receiver.port}/", {}) == (
            False,
            "HTTP request failed",
        )
        assert len(receiver.requests) == 1


# --------------------------------------------------------------------------- #
# Q-32: MCP run_eval is a write tool
# --------------------------------------------------------------------------- #


def test_run_eval_needs_member_and_a_writable_server() -> None:
    env = Env()
    dataset = _seed_dataset(env)
    with _Receiver(status=200) as runtime:
        args = {
            "project": env.project_a,
            "dataset": dataset,
            "evaluators": ["exact_match"],
            "runtime_url": f"http://127.0.0.1:{runtime.port}/run",
        }
        read_only = build_asgi_app(HFAOConfig(mcp_read_only=True), env.backend, env.control)
        with _running(read_only) as url:
            for key in (env.key_a, env.member_key_a):
                assert "read-only" in _call_error(url, key, "run_eval", args)
        with _running(build_asgi_app(HFAOConfig(), env.backend, env.control)) as url:
            assert "lacks permission" in _call_error(url, env.viewer_key_a, "run_eval", args)
            # Refused before any request is made or score written.
            assert runtime.requests == []
            assert _eval_scores(env) == 0
            # No URL restriction in v1: a loopback runtime is called.
            _call_ok(url, env.member_key_a, "run_eval", args)
    assert [path for path, _host, _body in runtime.requests] == ["/run"]
    assert _eval_scores(env) == 1


def test_mcp_tool_descriptions_state_eval_requests_and_keyword_search() -> None:
    env = Env()

    async def describe(url: str) -> dict[str, str]:
        async with _client(url, env.key_a) as client:
            tools = await client.list_tools()
        return {t.name: " ".join((t.description or "").split()) for t in tools}

    with _running(build_asgi_app(HFAOConfig(), env.backend, env.control)) as url:
        tools = _run(describe(url))
    assert "``runtime_url`` makes the server send" in tools["run_eval"]
    assert "caller-chosen host" in tools["run_eval"]
    assert tools["search_traces"].startswith("Keyword search")
    assert "no semantic search" in tools["search_traces"]


# --------------------------------------------------------------------------- #
# Q-36: keyword search is literal on both backends
# --------------------------------------------------------------------------- #


@pytest.fixture(params=["duckdb", "clickhouse"])
def search_backend(request: pytest.FixtureRequest) -> Iterator[StorageBackend]:
    if request.param == "duckdb":
        b: StorageBackend = DuckDBBackend(":memory:")
    else:
        dsn = os.environ.get("HFAO_TEST_CLICKHOUSE_DSN")
        if not dsn:
            pytest.skip("HFAO_TEST_CLICKHOUSE_DSN not set")
        b = ClickHouseBackend(dsn)
    b.init_schema()
    yield b
    b.close()


def test_mcp_search_matches_wildcards_literally(search_backend: StorageBackend) -> None:
    env = Env()
    now = dt.datetime.now(dt.timezone.utc)
    bodies = {"plain": "Hello", "percent": "50% off", "under": "a_b", "slash": "c:\\path"}
    # The control plane mints a fresh project id, so shared live data is not hit.
    search_backend.write_events(
        [
            Observation(
                project_id=env.project_a, trace_id=trace_id, observation_id="o", name="s",
                type="GENERATION", start_time=now, end_time=now, duration_ms=0,
                ingested_at=now, input=body, event_version=1,
            )
            for trace_id, body in bodies.items()
        ]
    )
    with _running(build_asgi_app(HFAOConfig(), search_backend, env.control)) as url:

        async def search(query: str) -> set[str]:
            async with _client(url, env.key_a) as client:
                result = await client.call_tool(
                    "search_traces", {"project": env.project_a, "query": query}
                )
            return {row["trace_id"] for row in (result.structured_content or {})["result"]}

        assert _run(search("%")) == {"percent"}
        assert _run(search("_")) == {"under"}
        assert _run(search("\\")) == {"slash"}
        assert _run(search("a%b")) == set()
        assert _run(search("hello")) == {"plain"}
