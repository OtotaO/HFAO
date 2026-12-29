"""Webhook outcome reporting through HTTPX, without any live network access.

These tests cover delivery classification and bounded diagnostics. Destination
checks (SPEC §16 Q-33, Q-34) are covered in test_resolutions_outbound.py.
"""

from __future__ import annotations

import json
import socket
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import NoReturn
from unittest.mock import Mock

import httpx
import pytest
from hfao.compute.monitor import MonitorEngine, create_monitor, http_webhook
from hfao.storage.control_plane import ControlPlane
from hfao.storage.duckdb_backend import DuckDBBackend

_URL = "https://alerts.invalid/hook"
_ADDRESS = "93.184.216.34"
_PINNED_URL = f"https://{_ADDRESS}/hook"
_MALFORMED_URL = "http://[::1"
_OVERLONG_HOST_URL = "http://" + "a" * 64 + ".example/hook"
_REMOTE_SECRET = "remote-response-secret-that-must-not-be-recorded"
_EXCEPTION_SECRET = "exception-secret-that-must-not-be-recorded"


def _install_transport(
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[[httpx.Request], httpx.Response],
) -> Mock:
    """Replace the client's transport and the resolver, and nothing else.

    The production client arguments are captured unchanged, and the transport
    never opens a socket.
    """
    monkeypatch.setattr(
        socket, "getaddrinfo",
        lambda *_a, **_k: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (_ADDRESS, 443))],
    )
    factory = Mock(
        side_effect=partial(httpx.Client, transport=httpx.MockTransport(handler)),
    )
    monkeypatch.setattr(httpx, "Client", factory)
    return factory


def _install_idna_failure(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Fail name encoding in the resolver, with DNS and sockets blocked."""

    def resolve(host: str, *args: object, **kwargs: object) -> NoReturn:
        # Python's socket resolver uses this codec before resolving a hostname.
        # Reproduce its failure without ever invoking the system DNS resolver.
        host.encode("idna")
        raise AssertionError("Expected an invalid IDNA hostname")

    resolver = Mock(side_effect=resolve)
    monkeypatch.setattr(socket, "getaddrinfo", resolver)
    monkeypatch.setattr(
        socket.socket, "connect", Mock(side_effect=AssertionError("Network forbidden")),
    )
    return resolver


@pytest.mark.parametrize("status", [200, 201, 202, 204, 299])
def test_webhook_accepts_only_success_class(
    monkeypatch: pytest.MonkeyPatch, status: int,
) -> None:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(status, text=_REMOTE_SECRET)

    factory = _install_transport(monkeypatch, respond)
    payload = {"monitor_id": "monitor-1", "message": "threshold exceeded"}

    assert http_webhook(_URL, payload) == (True, None)
    assert len(requests) == 1
    assert requests[0].method == "POST"
    assert str(requests[0].url) == _PINNED_URL
    assert requests[0].headers["host"] == "alerts.invalid"
    assert requests[0].extensions["sni_hostname"] == "alerts.invalid"
    assert json.loads(requests[0].content) == payload
    assert requests[0].headers["content-type"] == "application/json"
    assert requests[0].extensions["timeout"] == {
        "connect": 5.0, "read": 5.0, "write": 5.0, "pool": 5.0,
    }
    factory.assert_called_once()
    # A proxy would resolve the name itself, after the Q-33 check.
    assert factory.call_args.kwargs["trust_env"] is False
    assert "proxy" not in factory.call_args.kwargs


@pytest.mark.parametrize("status", [100, 199, 300, 304, 399, 400, 401, 429, 500, 599])
def test_webhook_failure_contains_status_without_response_body(
    monkeypatch: pytest.MonkeyPatch, status: int,
) -> None:
    _install_transport(
        monkeypatch,
        lambda request: httpx.Response(status, text=_REMOTE_SECRET),
    )

    result = http_webhook(_URL, {"event": "alert"})

    assert result == (False, f"HTTP {status}")
    assert _REMOTE_SECRET not in str(result)


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_webhook_redirect_is_failed_without_second_request(
    monkeypatch: pytest.MonkeyPatch, status: int,
) -> None:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(
                status,
                headers={"Location": "https://redirect-target.invalid/private"},
                text=_REMOTE_SECRET,
            )
        # A client following the redirect would obtain apparent success.
        return httpx.Response(200)

    _install_transport(monkeypatch, respond)

    result = http_webhook(_URL, {"event": "alert"})

    assert result == (False, f"HTTP {status}")
    assert _REMOTE_SECRET not in str(result)
    assert [str(request.url) for request in requests] == [_PINNED_URL]


@pytest.mark.parametrize(
    "exception_type",
    [httpx.ConnectError, httpx.ReadTimeout, httpx.WriteError, httpx.RemoteProtocolError],
)
def test_webhook_transport_error_does_not_copy_exception_text(
    monkeypatch: pytest.MonkeyPatch, exception_type: type[httpx.RequestError],
) -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise exception_type(_EXCEPTION_SECRET, request=request)

    _install_transport(monkeypatch, fail)

    result = http_webhook(_URL, {"event": "alert"})

    assert result == (False, "HTTP request failed")
    assert _EXCEPTION_SECRET not in str(result)


def test_webhook_malformed_url_fails_before_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200)

    _install_transport(monkeypatch, respond)

    result = http_webhook(_MALFORMED_URL, {"event": "alert"})

    assert result == (False, "unsupported channel")
    assert "Invalid IPv6" not in str(result)
    assert requests == []


@pytest.mark.parametrize("url", [_OVERLONG_HOST_URL, "http://a..example/hook"])
def test_webhook_hostname_encoding_failure_is_reported(
    monkeypatch: pytest.MonkeyPatch, url: str,
) -> None:
    resolver = _install_idna_failure(monkeypatch)

    result = http_webhook(url, {"event": "alert"})

    assert result == (False, "HTTP request failed")
    assert "idna" not in str(result)
    resolver.assert_called_once()
    assert resolver.call_args.args[0] == httpx.URL(url).host


@pytest.mark.parametrize(
    "outcome", ["response", "transport", "redirect", "invalid_url", "idna", "success"],
)
def test_monitor_persists_webhook_outcome(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, outcome: str,
) -> None:
    requests: list[httpx.Request] = []
    url = {"invalid_url": _MALFORMED_URL, "idna": _OVERLONG_HOST_URL}.get(outcome, _URL)

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if outcome == "transport":
            raise httpx.ConnectError(_EXCEPTION_SECRET, request=request)
        if outcome == "redirect":
            return httpx.Response(
                302, headers={"Location": "https://redirect-target.invalid/private"},
                text=_REMOTE_SECRET,
            )
        if outcome == "success":
            return httpx.Response(204)
        return httpx.Response(503, text=_REMOTE_SECRET)

    resolver = None
    if outcome == "idna":
        resolver = _install_idna_failure(monkeypatch)
    else:
        _install_transport(monkeypatch, respond)
    backend = DuckDBBackend(str(tmp_path / "hfao.duckdb"))
    control = ControlPlane(f"sqlite:///{tmp_path / 'control.db'}")
    try:
        backend.init_schema()
        control.init_schema()
        workspace = control.create_workspace(slug="webhook-test", name="Webhook test")
        control.create_project_with_id(
            project_id="p1", workspace_id=workspace["id"], slug="p1", name="p1",
        )
        monitor = create_monitor(
            control, project_id="p1", name="delivery test", nl_description="total cost",
            threshold=-1.0, operator="gt", window="1h",
        )

        # As a legacy row: create_monitor now refuses the malformed URL.
        result = MonitorEngine(backend, control).evaluate({**monitor, "channels": [url]})

        assert result.threshold_breached is True
        assert result.alert is not None
        rows = control.list_alerts(project_id="p1")
        assert len(rows) == 1
        assert json.loads(rows[0]["channels_notified"]) == (
            [url] if outcome == "success" else []
        )
        error_message = {
            "response": "HTTP 503",
            "transport": "HTTP request failed",
            "redirect": "HTTP 302",
            "invalid_url": "unsupported channel",
            "idna": "HTTP request failed",
        }.get(outcome)
        expected_errors = [f"{url}: {error_message}"] if error_message is not None else []
        # The configured destination stays in the stored error. Only untrusted
        # response and exception text is excluded.
        assert json.loads(rows[0]["delivery_errors"]) == expected_errors
        assert _REMOTE_SECRET not in rows[0]["delivery_errors"]
        assert _EXCEPTION_SECRET not in rows[0]["delivery_errors"]
        assert "idna" not in rows[0]["delivery_errors"]
        assert len(requests) == (0 if outcome in {"invalid_url", "idna"} else 1)
        if resolver is not None:
            resolver.assert_called_once()
    finally:
        control.close()
        backend.close()
