"""API token management (SPEC §13.4).

Bearer tokens prefixed ``hfao_pat_``; SHA-256 hashed at rest; scoped to a
workspace + role; rotatable. The storage primitives live in
:mod:`hfao.storage.control_plane`; this module is the **auth-layer surface**
that the SDK, MCP server, and cockpit settings tab use so they never reach
across the auth/storage boundary.

Audit-log emission is wired here (not in the control plane) so issuing or
revoking a key always produces a paper trail without callers having to remember.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from hfao.auth.rbac import (
    Permission,
    PermissionDeniedError,
    Role,
    require_permission,
    role_rank,
)

if TYPE_CHECKING:
    from hfao.storage.control_plane import ControlPlane


@dataclass(frozen=True)
class IssuedKey:
    """Result of :func:`issue`. The raw token is **only** returned once."""

    raw: str
    id: str
    workspace_id: str
    role: Role
    name: str
    prefix: str


class APIKeyError(PermissionError):
    """Raised on invalid / revoked tokens or unauthorized issuance."""


def _resolve_actor(
    control: ControlPlane,
    *,
    actor_role: Role,
    actor_key_id: str | None,
    workspace_id: str,
) -> Role:
    """Return the role the actor may act with inside ``workspace_id``.

    ``actor_key_id=None`` is the explicit out-of-band / bootstrap path and
    trusts ``actor_role``. Otherwise the actor key must be a live key of
    ``workspace_id`` (workspace isolation, §13.1) whose stored role equals
    the claimed ``actor_role`` -- a caller cannot claim a role its key lacks
    or act in a workspace its key does not belong to.
    """
    if actor_key_id is None:
        return actor_role
    for row in control.list_api_keys(workspace_id=workspace_id):
        if row["id"] != actor_key_id:
            continue
        if row["revoked_at"] is not None:
            raise APIKeyError("actor key is revoked")
        if row["role"] != actor_role:
            raise APIKeyError("actor role does not match the actor key")
        return actor_role
    raise APIKeyError("actor key does not belong to workspace")


def issue(
    control: ControlPlane,
    *,
    actor_role: Role,
    actor_key_id: str | None,
    workspace_id: str,
    role: Role,
    name: str,
) -> IssuedKey:
    """Issue a new ``hfao_pat_`` token. Records an audit entry.

    ``actor_role`` is the role of the caller; only ``admin`` / ``owner`` may
    issue new keys (§13.2). ``actor_key_id`` is recorded as the audit actor;
    when issuance happens out-of-band (e.g. ``hfao up`` bootstrap), pass
    ``None`` and ``"bootstrap"`` is recorded.

    When ``actor_key_id`` is given it must be a live key of ``workspace_id``
    holding ``actor_role``. A key may never be issued above the actor's own
    role (an ``admin`` cannot mint ``owner`` keys).
    """
    actor = _resolve_actor(
        control,
        actor_role=actor_role,
        actor_key_id=actor_key_id,
        workspace_id=workspace_id,
    )
    require_permission(actor, Permission.API_KEY_ISSUE)
    try:
        requested_rank = role_rank(role)
    except ValueError as exc:
        raise APIKeyError(f"unknown role {role!r}") from exc
    if requested_rank > role_rank(actor):
        raise PermissionDeniedError(
            f"role {actor!r} cannot issue a key with role {role!r}"
        )
    raw, meta = control.issue_api_key(
        workspace_id=workspace_id, role=role, name=name
    )
    control.record_audit(
        workspace_id=workspace_id,
        actor=actor_key_id or "bootstrap",
        action=Permission.API_KEY_ISSUE.value,
        target=meta["id"],
        details=json.dumps({"role": role, "name": name, "prefix": meta["prefix"]}),
    )
    return IssuedKey(
        raw=raw,
        id=meta["id"],
        workspace_id=workspace_id,
        role=role,
        name=name,
        prefix=meta["prefix"],
    )


def verify(control: ControlPlane, raw: str) -> dict[str, Any] | None:
    """Return the key row if ``raw`` is a live token, else ``None``.

    Updates ``last_used_at`` as a side effect (delegated to the control plane).
    Revoked keys return ``None`` immediately on the next verify call after the
    revoke commits — the cache is the control-plane row itself, no app-level
    state in front of it.
    """
    return control.verify_api_key(raw)


def revoke(
    control: ControlPlane,
    *,
    actor_role: Role,
    actor_key_id: str | None,
    workspace_id: str,
    key_id: str,
) -> None:
    """Revoke ``key_id``. Requires ``api_key:revoke`` and records an audit row.

    ``key_id`` must be a live key of ``workspace_id``; an unknown id, an
    already-revoked key and another workspace's key all raise the same
    :class:`APIKeyError` (so the call cannot probe for foreign key ids), and
    nothing is revoked or audited.
    """
    actor = _resolve_actor(
        control,
        actor_role=actor_role,
        actor_key_id=actor_key_id,
        workspace_id=workspace_id,
    )
    require_permission(actor, Permission.API_KEY_REVOKE)
    live = {
        row["id"]
        for row in control.list_api_keys(workspace_id=workspace_id)
        if row["revoked_at"] is None
    }
    if key_id not in live:
        raise APIKeyError(f"api key {key_id!r} not found in workspace")
    control.revoke_api_key(key_id)
    control.record_audit(
        workspace_id=workspace_id,
        actor=actor_key_id or "bootstrap",
        action=Permission.API_KEY_REVOKE.value,
        target=key_id,
        details="{}",
    )


def list_keys(
    control: ControlPlane, *, workspace_id: str
) -> list[dict[str, Any]]:
    """List keys (without the raw token or hash) for a workspace."""
    return control.list_api_keys(workspace_id=workspace_id)


__all__ = ["APIKeyError", "IssuedKey", "issue", "list_keys", "revoke", "verify"]
