"""HFAO runtime configuration.

SPEC Appendix A. Env-driven settings consumed by the ingest server, cockpit,
and MCP server. Values are resolved lazily at service startup via
``HFAOConfig.from_env()`` and frozen for the process lifetime.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from msgspec import Struct
from msgspec.structs import replace

Backend = Literal["duckdb", "clickhouse"]
JudgeProvider = Literal["anthropic", "openai", "hf"]
RedactionProfile = Literal["off", "standard", "strict"]


class HFAOConfig(Struct, frozen=True, kw_only=True):
    base_url: str = "http://localhost:4318"
    api_key: str | None = None
    project: str = "default"
    environment: str = "production"

    backend: Backend = "duckdb"
    duckdb_path: str = "/data/hfao.duckdb"
    clickhouse_dsn: str | None = None

    control_plane_dsn: str = "sqlite:///data/control.db"
    redis_url: str | None = None
    bodies_path: str = "/data/bodies"
    hf_bucket: str | None = None

    mcp_read_only: bool = False

    judge_provider: JudgeProvider = "anthropic"
    judge_model: str = "claude-haiku-4-5"
    # Q-52: judge calls per UTC day by the background worker; 0 turns them off.
    auto_judge_daily_limit: int = 200

    redaction_profile: RedactionProfile = "standard"

    # Q-33: let webhooks reach loopback and RFC 1918 addresses.
    webhook_allow_private: bool = False
    # Q-43: operator-supplied JSON price file.
    prices_path: str | None = None

    oidc_issuer_url: str | None = None
    oidc_client_id: str | None = None
    oidc_client_secret: str | None = None

    # Q-49: `hfao up` creates this owner when the control plane has no user.
    admin_user: str | None = None
    admin_password_file: str | None = None

    # Ingest server
    ingest_host: str = "0.0.0.0"
    ingest_port: int = 4318
    ingest_max_body_bytes: int = 4 * 1024 * 1024
    body_offload_threshold_bytes: int = 64 * 1024

    @classmethod
    def from_env(cls) -> HFAOConfig:
        def _bool(key: str, default: bool) -> bool:
            raw = os.environ.get(key)
            if raw is None:
                return default
            return raw.lower() in ("1", "true", "yes", "on")

        def _int(key: str, default: int) -> int:
            raw = os.environ.get(key)
            try:
                return int(raw) if raw else default
            except ValueError:
                raise ValueError(f"{key} must be a whole number, got: {raw!r}") from None

        auto_judge_daily_limit = _int("HFAO_AUTO_JUDGE_DAILY_LIMIT", 200)
        if auto_judge_daily_limit < 0:
            raise ValueError(
                "HFAO_AUTO_JUDGE_DAILY_LIMIT must be 0 (off) or more, "
                f"got: {auto_judge_daily_limit}"
            )

        backend_raw = os.environ.get("HFAO_BACKEND", "duckdb").lower()
        if backend_raw not in ("duckdb", "clickhouse"):
            raise ValueError(
                f"HFAO_BACKEND must be duckdb or clickhouse, got: {backend_raw!r}"
            )
        judge_provider_raw = os.environ.get("HFAO_JUDGE_PROVIDER", "anthropic").lower()
        if judge_provider_raw not in ("anthropic", "openai", "hf"):
            raise ValueError(
                f"HFAO_JUDGE_PROVIDER must be anthropic/openai/hf, "
                f"got: {judge_provider_raw!r}"
            )

        redaction_raw = os.environ.get("HFAO_REDACTION_PROFILE", "standard").lower()
        if redaction_raw not in ("off", "standard", "strict"):
            raise ValueError(
                f"HFAO_REDACTION_PROFILE must be off/standard/strict, "
                f"got: {redaction_raw!r}"
            )

        return cls(
            base_url=os.environ.get("HFAO_BASE_URL", "http://localhost:4318"),
            api_key=os.environ.get("HFAO_API_KEY"),
            project=os.environ.get("HFAO_PROJECT", "default"),
            environment=os.environ.get("HFAO_ENVIRONMENT", "production"),
            backend=backend_raw,
            duckdb_path=os.environ.get("HFAO_DUCKDB_PATH", "/data/hfao.duckdb"),
            clickhouse_dsn=os.environ.get("HFAO_CLICKHOUSE_DSN"),
            control_plane_dsn=os.environ.get(
                "HFAO_CONTROL_PLANE_DSN", "sqlite:///data/control.db"
            ),
            redis_url=os.environ.get("HFAO_REDIS_URL"),
            bodies_path=os.environ.get("HFAO_BODIES_PATH", "/data/bodies"),
            hf_bucket=os.environ.get("HFAO_HF_BUCKET"),
            mcp_read_only=_bool("HFAO_MCP_READ_ONLY", False),
            judge_provider=judge_provider_raw,
            judge_model=os.environ.get("HFAO_JUDGE_MODEL", "claude-haiku-4-5"),
            auto_judge_daily_limit=auto_judge_daily_limit,
            redaction_profile=redaction_raw,
            webhook_allow_private=_bool("HFAO_WEBHOOK_ALLOW_PRIVATE", False),
            prices_path=os.environ.get("HFAO_PRICES_PATH") or None,
            oidc_issuer_url=os.environ.get("HFAO_OIDC_ISSUER_URL"),
            oidc_client_id=os.environ.get("HFAO_OIDC_CLIENT_ID"),
            oidc_client_secret=os.environ.get("HFAO_OIDC_CLIENT_SECRET"),
            admin_user=os.environ.get("HFAO_ADMIN_USER") or None,
            admin_password_file=os.environ.get("HFAO_ADMIN_PASSWORD_FILE") or None,
            ingest_host=os.environ.get("HFAO_INGEST_HOST", "0.0.0.0"),
            ingest_port=_int("HFAO_INGEST_PORT", 4318),
            ingest_max_body_bytes=_int("HFAO_INGEST_MAX_BODY_BYTES", 4 * 1024 * 1024),
            body_offload_threshold_bytes=_int(
                "HFAO_BODY_OFFLOAD_THRESHOLD_BYTES", 64 * 1024
            ),
        )


# Appendix A defaults, read off the config model so they cannot drift.
_DEFAULTS = HFAOConfig()


def with_local_paths(cfg: HFAOConfig) -> HFAOConfig:
    """``cfg`` with usable DuckDB and bodies paths on a machine without ``/data``.

    The Appendix A defaults (``/data/...``) need root on most laptops, so an
    untouched default becomes ``./hfao.duckdb`` / ``./hfao-bodies``. An
    explicit ``HFAO_DUCKDB_PATH=/data/...`` (docker-compose sets exactly that)
    is honoured as-is, and so is any other value.
    """

    def local(env_name: str, value: str, default: str, fallback: str) -> str:
        if env_name in os.environ or value != default:
            return value
        return str(Path.cwd() / fallback)

    return replace(
        cfg,
        duckdb_path=local(
            "HFAO_DUCKDB_PATH", cfg.duckdb_path, _DEFAULTS.duckdb_path, "hfao.duckdb"
        ),
        bodies_path=local(
            "HFAO_BODIES_PATH", cfg.bodies_path, _DEFAULTS.bodies_path, "hfao-bodies"
        ),
    )


__all__ = [
    "Backend",
    "HFAOConfig",
    "JudgeProvider",
    "RedactionProfile",
    "with_local_paths",
]
