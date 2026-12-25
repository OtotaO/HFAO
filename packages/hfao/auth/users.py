"""Cockpit users: username/password login (SPEC §10.5, §13.2, §16 Q-39).

Passwords are stored as scrypt hashes that carry their own salt and cost
parameters, so the parameters can be raised later without breaking existing
users. Rows live in the control plane's ``users`` table.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
from typing import TYPE_CHECKING, Any, get_args

from hfao.auth.rbac import Role

if TYPE_CHECKING:
    from hfao.storage.control_plane import ControlPlane

# 16 MiB per check; five passes make up for the modest memory cost.
_N, _R, _P = 2**14, 8, 5


def _scrypt(password: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    return hashlib.scrypt(
        password.encode(), salt=salt, n=n, r=r, p=p, maxmem=256 * n * r, dklen=32
    )


def hash_password(password: str) -> str:
    """Return ``scrypt$n$r$p$salt$hash`` with a fresh random salt."""
    salt = secrets.token_bytes(16)
    digest = _scrypt(password, salt, _N, _R, _P)
    encoded = "$".join(base64.b64encode(b).decode() for b in (salt, digest))
    return f"scrypt${_N}${_R}${_P}${encoded}"


def verify_password(password: str, stored: str) -> bool:
    """Check ``password`` against a stored hash in constant time."""
    _, n, r, p, salt, digest = stored.split("$")
    actual = _scrypt(password, base64.b64decode(salt), int(n), int(r), int(p))
    return hmac.compare_digest(actual, base64.b64decode(digest))


def create(
    control: ControlPlane,
    *,
    username: str,
    password: str,
    workspace_id: str,
    role: Role,
    actor: str = "cli",
) -> dict[str, Any]:
    """Create a user and record an audit entry by ``actor``.

    Raises ``ValueError`` for an empty or padded username (Gradio strips what
    is typed at login), an empty password, an unknown role or a taken name.
    """
    _check(username, password)
    if role not in get_args(Role):
        raise ValueError(f"unknown role {role!r}; use one of {', '.join(get_args(Role))}")
    user = control.create_user(
        username=username,
        password_hash=hash_password(password),
        workspace_id=workspace_id,
        role=role,
    )
    _audit(control, user, actor)
    return user


def create_first_owner(control: ControlPlane, *, username: str, password: str) -> bool:
    """Create an owner in the default workspace, if no user exists (§16 Q-49).

    Returns whether it did. Raises ``ValueError`` like :func:`create`.
    """
    _check(username, password)
    user = control.create_first_owner(
        username=username, password_hash=hash_password(password)
    )
    if user is not None:
        _audit(control, user, "cli")
    return user is not None


def _check(username: str, password: str) -> None:
    if not username or username != username.strip():
        raise ValueError("username must not be empty or have surrounding spaces")
    if not password:
        raise ValueError("password must not be empty")


def _audit(control: ControlPlane, user: dict[str, Any], actor: str) -> None:
    control.record_audit(
        workspace_id=user["workspace_id"],
        actor=actor,
        action="create_user",
        target=user["username"],
        details=json.dumps({"role": user["role"]}),
    )


def authenticate(control: ControlPlane, username: str, password: str) -> bool:
    """True when ``username`` exists and ``password`` is theirs.

    An unknown username costs the same scrypt work as a wrong password, so
    timing does not reveal which names exist.
    """
    stored = control.get_password_hash(username)
    if stored is None:
        _scrypt(password, bytes(16), _N, _R, _P)
        return False
    return verify_password(password, stored)


__all__ = ["authenticate", "create", "create_first_owner", "hash_password", "verify_password"]
