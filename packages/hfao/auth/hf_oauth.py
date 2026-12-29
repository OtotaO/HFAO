"""Hugging Face OAuth helper (SPEC §13.3, §10.5).

The HF-Space cockpit shape uses ``gr.LoginButton`` for the actual OAuth dance —
Gradio handles the redirect, code exchange, and cookie. This module is the
**server-side counterpart** that takes the resulting HF access token and
resolves it to a verified user profile via the HF Hub ``/api/whoami-v2``
endpoint.

It's deliberately tiny: we don't reimplement the OAuth flow, we just verify
the token Gradio (or any other HF client) hands us.

:func:`verify_token` has **no consumer yet**: neither the cockpit nor the MCP
server calls it. Mapping a verified HF user to a workspace and
role (§9.3 mode 2, §13.1) needs the membership/session model of SPEC §16
Q-35 (pending).
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from typing import Any, cast

import httpx

HF_WHOAMI_URL = "https://huggingface.co/api/whoami-v2"


class HFOAuthError(RuntimeError):
    """Raised when an HF token is missing, invalid, or HF Hub is unreachable."""


@dataclass(frozen=True)
class HFUser:
    """Subset of the ``whoami-v2`` response we use."""

    name: str
    email: str | None
    is_pro: bool
    orgs: tuple[str, ...]


def require_sign_in() -> None:
    """Raise :class:`HFOAuthError` unless ``gr.LoginButton`` can work (§16 Q-50)."""
    if any(importlib.util.find_spec(m) is None for m in ("authlib", "itsdangerous")):
        raise HFOAuthError(
            "signing in with Hugging Face needs an extra: pip install 'hfao[space]'"
        )


def verify_token(
    token: str,
    *,
    client: httpx.Client | None = None,
    url: str = HF_WHOAMI_URL,
) -> HFUser:
    """Resolve an HF access token to an :class:`HFUser`.

    ``url`` is parameterised so the AC test can point at a local mock instead
    of hitting the real HF Hub.
    """
    if not token:
        raise HFOAuthError("empty HF token")
    own = client is None
    http = client or httpx.Client(timeout=5.0)
    try:
        resp = http.get(url, headers={"Authorization": f"Bearer {token}"})
    except httpx.HTTPError as exc:
        raise HFOAuthError(f"HF Hub unreachable: {exc}") from exc
    finally:
        if own:
            http.close()
    if resp.status_code == 401:
        raise HFOAuthError("HF token rejected (401)")
    if resp.status_code != 200:
        raise HFOAuthError(f"HF whoami failed: HTTP {resp.status_code}")
    try:
        raw: object = resp.json()
    except ValueError as exc:
        raise HFOAuthError("HF whoami response is not valid JSON") from exc
    if not isinstance(raw, dict):
        raise HFOAuthError("HF whoami response is not a JSON object")
    body = cast(dict[str, Any], raw)
    name = body.get("name")
    if not isinstance(name, str) or not name:
        raise HFOAuthError("HF whoami response missing name")
    orgs_raw: object = body.get("orgs")
    orgs_field: list[object] = (
        list(cast(list[object], orgs_raw)) if isinstance(orgs_raw, list) else []
    )
    org_names = tuple(
        str(o["name"])
        for o in (cast(dict[str, Any], x) for x in orgs_field if isinstance(x, dict))
        if o.get("name")
    )
    email_value = body.get("email")
    return HFUser(
        name=name,
        email=str(email_value) if email_value else None,
        is_pro=bool(body.get("isPro", False)),
        orgs=org_names,
    )


__all__ = ["HFUser", "HFOAuthError", "HF_WHOAMI_URL", "require_sign_in", "verify_token"]
