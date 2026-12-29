"""Regression tests for the MCP / auth subsystem (beyond the §14 minimum)."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import jwt as pyjwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from hfao.auth import api_keys, oidc
from hfao.auth.hf_oauth import HFOAuthError
from hfao.auth.hf_oauth import verify_token as hf_verify_token
from hfao.auth.oidc import (
    OIDCConfig,
    OIDCDiscovery,
    OIDCError,
    discover,
    exchange_code_for_tokens,
    verify_id_token,
)
from hfao.auth.rbac import Permission, PermissionDeniedError
from hfao.mcp_server.where import WhereFragmentError, validate_where_fragment
from hfao.storage.control_plane import ControlPlane

# --------------------------------------------------------------------------- #
# list_traces ``where`` grammar (§9.2 / §9.3 workspace isolation)
# --------------------------------------------------------------------------- #

_REJECTED = [
    "1=0) OR (1=1",
    "1=1) /* x */ OR (1=1",
    "1=1) --",
    "(1=1",
    ")(",
    "trace_id IN (SELECT trace_id FROM main.events)",
    "CAST((SELECT input FROM main.events LIMIT 1) AS INTEGER) = 1",
    "CAST((SELECT content FROM read_text('/etc/hostname')) AS INTEGER) = 1",
    "(SELECT count(*) FROM read_blob('/etc/passwd')) > 0",
    "project_id <> ''",
    "main.events.trace_id = 'x'",
    "\"trace_id\" = 'x'",
    "`trace_id` = 'x'",
    "1=1; DROP TABLE events",
    "name = 'x\\' ) OR (1=1 OR name = ('",
    "trace_id = 'a' UNION SELECT 1",
    "status(1) = 1",
    "lower = 1",
    "",
]

_ACCEPTED = [
    "1=1",
    "status = 'error'",
    "total_tokens > 10 AND model IN ('a','b')",
    "name = 'it''s' OR NOT (duration_ms BETWEEN 1 AND 5)",
    "lower(model) LIKE 'gpt%' AND coalesce(user_id, '') <> ''",
    "start_time >= TIMESTAMP '2026-01-01 00:00:00'",
    "total_cost_usd * 2.5e3 >= .5",
]


@pytest.mark.parametrize("where", _REJECTED)
def test_where_validator_rejects_escapes(where: str) -> None:
    with pytest.raises(WhereFragmentError):
        validate_where_fragment(where)


def test_where_validator_error_is_permission_error() -> None:
    # Same exception family as the storage-layer guard.
    assert issubclass(WhereFragmentError, PermissionError)


@pytest.mark.parametrize("where", _ACCEPTED)
def test_where_validator_accepts_plain_filters(where: str) -> None:
    assert validate_where_fragment(where) == where


# --------------------------------------------------------------------------- #
# API key issuance / revocation scoping (§13.1, §13.2, §13.4)
# --------------------------------------------------------------------------- #


class _Two:
    """Control plane with two workspaces and one admin + one owner key in each."""

    def __init__(self) -> None:
        self.cp = ControlPlane("sqlite:///:memory:")
        self.cp.init_schema()
        self.a = self.cp.create_workspace(slug="acme", name="Acme")["id"]
        self.b = self.cp.create_workspace(slug="globex", name="Globex")["id"]
        _, self.a_admin = self.cp.issue_api_key(workspace_id=self.a, role="admin", name="aa")
        _, self.a_member = self.cp.issue_api_key(
            workspace_id=self.a, role="member", name="am"
        )
        self.b_raw, self.b_owner = self.cp.issue_api_key(
            workspace_id=self.b, role="owner", name="bo"
        )

    def actions(self, ws: str) -> list[str]:
        return [a["action"] for a in self.cp.list_audit(ws)]


def test_pat_revoke_is_workspace_scoped() -> None:
    env = _Two()
    with pytest.raises(api_keys.APIKeyError):
        api_keys.revoke(
            env.cp,
            actor_role="admin",
            actor_key_id=env.a_admin["id"],
            workspace_id=env.a,
            key_id=env.b_owner["id"],
        )
    assert api_keys.verify(env.cp, env.b_raw) is not None
    with pytest.raises(api_keys.APIKeyError):
        api_keys.revoke(
            env.cp,
            actor_role="admin",
            actor_key_id=env.a_admin["id"],
            workspace_id=env.a,
            key_id="key_does_not_exist",
        )
    # A's admin claiming workspace B is refused too (actor key not in B).
    with pytest.raises(api_keys.APIKeyError):
        api_keys.revoke(
            env.cp,
            actor_role="admin",
            actor_key_id=env.a_admin["id"],
            workspace_id=env.b,
            key_id=env.b_owner["id"],
        )
    assert api_keys.verify(env.cp, env.b_raw) is not None
    assert Permission.API_KEY_REVOKE.value not in env.actions(env.a)
    assert Permission.API_KEY_REVOKE.value not in env.actions(env.b)

    # Same-workspace revoke still works and audits in the right workspace.
    api_keys.revoke(
        env.cp,
        actor_role="owner",
        actor_key_id=env.b_owner["id"],
        workspace_id=env.b,
        key_id=env.b_owner["id"],
    )
    assert api_keys.verify(env.cp, env.b_raw) is None
    assert Permission.API_KEY_REVOKE.value in env.actions(env.b)
    assert Permission.API_KEY_REVOKE.value not in env.actions(env.a)


def test_admin_cannot_issue_owner_key() -> None:
    env = _Two()
    with pytest.raises(PermissionDeniedError):
        api_keys.issue(
            env.cp,
            actor_role="admin",
            actor_key_id=env.a_admin["id"],
            workspace_id=env.a,
            role="owner",
            name="escalate",
        )
    assert all(k["role"] != "owner" for k in env.cp.list_api_keys(workspace_id=env.a))
    assert Permission.API_KEY_ISSUE.value not in env.actions(env.a)
    for role in ("admin", "member", "viewer"):
        issued = api_keys.issue(
            env.cp,
            actor_role="admin",
            actor_key_id=env.a_admin["id"],
            workspace_id=env.a,
            role=role,
            name=role,
        )
        assert issued.role == role


def test_issue_refuses_cross_workspace_actor() -> None:
    env = _Two()
    before = len(env.cp.list_api_keys(workspace_id=env.b))
    with pytest.raises(api_keys.APIKeyError):
        api_keys.issue(
            env.cp,
            actor_role="admin",
            actor_key_id=env.a_admin["id"],
            workspace_id=env.b,
            role="admin",
            name="foreign",
        )
    assert len(env.cp.list_api_keys(workspace_id=env.b)) == before
    assert Permission.API_KEY_ISSUE.value not in env.actions(env.b)


def test_issue_refuses_role_mismatch() -> None:
    env = _Two()
    with pytest.raises(api_keys.APIKeyError):
        api_keys.issue(
            env.cp,
            actor_role="owner",
            actor_key_id=env.a_member["id"],
            workspace_id=env.a,
            role="owner",
            name="claimed",
        )
    assert all(k["role"] != "owner" for k in env.cp.list_api_keys(workspace_id=env.a))


# --------------------------------------------------------------------------- #
# OIDC / HF OAuth error contracts and issuer / nonce checks (§13.3)
# --------------------------------------------------------------------------- #

_ISSUER = "https://idp.example"
_OIDC = OIDCConfig(
    issuer=_ISSUER, client_id="cid", client_secret="s", redirect_uri="http://app/cb"
)
_DISCOVERY = OIDCDiscovery(
    issuer=_ISSUER,
    authorization_endpoint=f"{_ISSUER}/auth",
    token_endpoint=f"{_ISSUER}/token",
    jwks_uri="http://127.0.0.1:9/jwks",
    userinfo_endpoint=None,
)


def _mock(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def _refuse(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("connection refused", request=request)


def _html(_request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, text="<html>oops</html>")


def _json(body: object) -> Callable[[httpx.Request], httpx.Response]:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body)

    return handler


def _discovery_doc(issuer: str) -> dict[str, str]:
    return {
        "issuer": issuer,
        "authorization_endpoint": f"{issuer}/auth",
        "token_endpoint": f"{issuer}/token",
        "jwks_uri": f"{issuer}/jwks",
    }


@pytest.mark.parametrize("token", ["garbage", "", "a.b.c"])
def test_verify_id_token_malformed_raises_oidc_error(token: str) -> None:
    with pytest.raises(OIDCError):
        verify_id_token(token, _OIDC, _DISCOVERY, nonce="n")


@pytest.mark.parametrize("handler", [_refuse, _html, _json([])])
def test_oidc_http_failures_raise_oidc_error(
    handler: Callable[[httpx.Request], httpx.Response],
) -> None:
    with pytest.raises(OIDCError):
        discover(_OIDC, client=_mock(handler))
    with pytest.raises(OIDCError):
        exchange_code_for_tokens(_OIDC, _DISCOVERY, code="c", client=_mock(handler))


def test_oidc_discovery_rejects_issuer_mismatch() -> None:
    evil = _mock(_json(_discovery_doc("https://evil.example")))
    with pytest.raises(OIDCError, match="issuer mismatch"):
        discover(_OIDC, client=evil)


def test_oidc_discovery_tolerates_trailing_slash() -> None:
    doc = discover(_OIDC, client=_mock(_json(_discovery_doc(_ISSUER + "/"))))
    assert doc.issuer == _ISSUER + "/"


def _signed_token(nonce: str | None) -> tuple[str, pyjwt.PyJWK]:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    now = datetime.now(tz=timezone.utc)
    claims: dict[str, object] = {
        "iss": _ISSUER,
        "aud": "cid",
        "sub": "u1",
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=5)).timestamp()),
    }
    if nonce is not None:
        claims["nonce"] = nonce
    token = pyjwt.encode(claims, pem, algorithm="RS256", headers={"kid": "k1"})
    jwk = json.loads(pyjwt.algorithms.RSAAlgorithm.to_jwk(key.public_key()))
    return token, pyjwt.PyJWK(jwk, algorithm="RS256")


class _FixedJWKS:
    def __init__(self, key: pyjwt.PyJWK) -> None:
        self._key = key

    def get_signing_key_from_jwt(self, _token: str) -> pyjwt.PyJWK:
        return self._key


@pytest.mark.parametrize("token_nonce", ["other", None])
def test_verify_id_token_enforces_nonce(
    monkeypatch: pytest.MonkeyPatch, token_nonce: str | None
) -> None:
    token, key = _signed_token(token_nonce)
    monkeypatch.setattr(oidc, "_jwks_client_for", lambda _uri: _FixedJWKS(key))
    with pytest.raises(OIDCError, match="nonce"):
        verify_id_token(token, _OIDC, _DISCOVERY, nonce="expected")
    good, good_key = _signed_token("expected")
    monkeypatch.setattr(oidc, "_jwks_client_for", lambda _uri: _FixedJWKS(good_key))
    assert verify_id_token(good, _OIDC, _DISCOVERY, nonce="expected").subject == "u1"


@pytest.mark.parametrize("handler", [_refuse, _html, _json([]), _json({})])
def test_hf_verify_token_failures_raise_hf_error(
    handler: Callable[[httpx.Request], httpx.Response],
) -> None:
    with pytest.raises(HFOAuthError):
        hf_verify_token("hf_x", client=_mock(handler), url="https://hub.example/whoami")


def test_hf_verify_token_skips_malformed_orgs() -> None:
    body = {"name": "alice", "orgs": ["junk", {"name": "acme"}, {"x": 1}]}
    user = hf_verify_token("hf_x", client=_mock(_json(body)), url="https://hub.example/w")
    assert user.name == "alice"
    assert user.orgs == ("acme",)


# --------------------------------------------------------------------------- #
# ClickHouse list_traces: '%' in the where fragment vs client-side binds (§9.3)
# --------------------------------------------------------------------------- #


class _RecordingCHClient:
    """Stands in for clickhouse_connect's client: finalises like the real one."""

    def __init__(self) -> None:
        self.final_sql: list[str] = []

    def query(self, sql: str, parameters: dict[str, object] | None = None) -> object:
        from clickhouse_connect.driver.binding import bind_query  # noqa: PLC0415

        final, _server_binds = bind_query(sql, parameters)
        self.final_sql.append(final)

        class _Res:
            column_names: tuple[str, ...] = ()
            result_rows: list[tuple[object, ...]] = []

        return _Res()


def _ch_backend() -> tuple[object, _RecordingCHClient]:
    import threading  # noqa: PLC0415

    from hfao.storage.clickhouse_backend import ClickHouseBackend  # noqa: PLC0415

    backend = ClickHouseBackend.__new__(ClickHouseBackend)
    client = _RecordingCHClient()
    backend._client = client  # pyright: ignore[reportPrivateUsage]
    backend._lock = threading.RLock()  # pyright: ignore[reportPrivateUsage]
    return backend, client


def test_clickhouse_where_percent_cannot_splice_project_bind() -> None:
    from hfao.storage.clickhouse_backend import ClickHouseBackend  # noqa: PLC0415

    where = "name = '%(p)s'"
    validate_where_fragment(where)  # the grammar itself accepts this literal
    backend, client = _ch_backend()
    assert isinstance(backend, ClickHouseBackend)
    evil_project = " OR 1=1) OR (1=1 OR "
    backend.list_traces(evil_project, where_sql=where)
    final = client.final_sql[-1]
    # The project bind appears exactly once, as the escaped project literal;
    # the fragment's literal is untouched.
    assert "WHERE project_id = ' OR 1=1) OR (1=1 OR ') AS events" in final
    assert "if((name = '%(p)s'), 1, 0)" in final
    assert final.count("OR 1=1") == 1


@pytest.mark.parametrize(
    "where", ["name LIKE '%foo%'", "total_tokens % 2 = 0", "lower(model) LIKE 'gpt%'"]
)
def test_clickhouse_where_percent_filters_are_literal(where: str) -> None:
    from hfao.storage.clickhouse_backend import ClickHouseBackend  # noqa: PLC0415

    validate_where_fragment(where)
    backend, client = _ch_backend()
    assert isinstance(backend, ClickHouseBackend)
    backend.list_traces("proj", where_sql=where)
    final = client.final_sql[-1]
    assert "WHERE project_id = 'proj') AS events" in final
    assert f"if(({where}), 1, 0)" in final


# ---------------------------------------------------------------------------
# §9.3: only API-key auth is wired; other bearers fail closed and the
# docstrings say so (HF OAuth / OIDC on MCP are SPEC §16 Q-35, pending)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "authorization",
    [
        "Bearer hf_abcdefghijklmnopqrstuvwxyz0123456789",
        "Bearer eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJ4In0.c2lnbmF0dXJl",
        "Token hfao_pat_whatever",
    ],
)
def test_mcp_non_api_key_bearers_fail_closed(authorization: str, tmp_path: Path) -> None:
    from hfao.mcp_server.auth import AuthError, bind_identity, require_identity, resolve_identity

    control = ControlPlane(f"sqlite:///{tmp_path / 'cp.db'}")
    control.init_schema()
    try:
        assert resolve_identity(control, authorization=authorization) is None
        with bind_identity(None), pytest.raises(AuthError):
            require_identity(control)
    finally:
        control.close()


def test_mcp_auth_docstring_matches_wiring() -> None:
    import pathlib

    import hfao.auth.hf_oauth as hf_mod
    import hfao.auth.oidc as oidc_mod
    import hfao.mcp_server as mcp_pkg
    import hfao.mcp_server.auth as mcp_auth

    pkg_dir = pathlib.Path(mcp_pkg.__file__).parent
    for src in pkg_dir.glob("*.py"):
        text = src.read_text()
        assert "hfao.auth.oidc" not in text.replace("``hfao.auth.oidc``", "")
        assert "hfao.auth.hf_oauth" not in text.replace("``hfao.auth.hf_oauth``", "")
    assert "Only API key is implemented" in (mcp_auth.__doc__ or "")
    assert "ASGI middleware" not in (mcp_auth.__doc__ or "")
    assert "no consumer yet" in (hf_mod.__doc__ or "")
    assert "No surface" in (oidc_mod.__doc__ or "")


# --------------------------------------------------------------------------- #
# api_keys actor resolution (§13.2): a revoked actor key is reported as
# revoked, not as belonging to another workspace.
# --------------------------------------------------------------------------- #


def test_revoked_actor_key_is_reported_as_revoked() -> None:
    control = ControlPlane("sqlite:///:memory:")
    control.init_schema()
    ws = control.create_workspace(slug="acme", name="Acme")
    key = api_keys.issue(
        control,
        actor_role="owner",
        actor_key_id=None,
        workspace_id=ws["id"],
        role="admin",
        name="ops",
    )
    api_keys.revoke(
        control,
        actor_role="owner",
        actor_key_id=None,
        workspace_id=ws["id"],
        key_id=key.id,
    )
    with pytest.raises(api_keys.APIKeyError, match="revoked"):
        api_keys.issue(
            control,
            actor_role="admin",
            actor_key_id=key.id,
            workspace_id=ws["id"],
            role="member",
            name="after-revoke",
        )
    # An id that is not in the workspace keeps the original message.
    with pytest.raises(api_keys.APIKeyError, match="does not belong to workspace"):
        api_keys.issue(
            control,
            actor_role="admin",
            actor_key_id="no-such-key",
            workspace_id=ws["id"],
            role="member",
            name="ghost",
        )
