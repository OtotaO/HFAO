# Auth & RBAC

SPEC §13 describes workspaces, four roles, API tokens, SSO and an audit log.
This page documents what the code does today, which is narrower. Read the
[enforcement table](#where-each-check-is-enforced) before relying on any of it
as a security boundary.

!!! note "What was run"
    The API-key and role example below was executed. The MCP server's checks
    were exercised over HTTP ([MCP server](mcp.md#authentication-and-authorization)).
    The OIDC and Hugging Face OAuth helpers were **not** run: they need an
    identity provider or network access to huggingface.co.

## Tenancy model

```text
workspace
  └── project
        └── trace
              └── observation
```

- **API keys** belong to one workspace and carry one role.
- **Projects** belong to one workspace. All trace data and all control-plane
  objects (prompts, datasets, monitors, …) are keyed by project.
- There is no users table. "A user belongs to one or more workspaces with a
  role" (SPEC §13.1) is not modelled; the only principals are API keys.

## API keys

A key is `hfao_pat_` followed by a random URL-safe string. Only its SHA-256
digest is stored, so the raw value is shown once, at issue time. Each key
records a role, a name, creation time, last-used time and (when revoked) a
revocation time.

```python
from hfao.auth import Permission, api_keys, can
from hfao.storage.control_plane import ControlPlane

control = ControlPlane("sqlite:///:memory:")
control.init_schema()
ws = control.create_workspace(slug="acme", name="Acme")

key = api_keys.issue(
    control, actor_role="owner", actor_key_id=None,
    workspace_id=ws["id"], role="member", name="ci",
)
print(key.raw[:9], key.prefix[:9], key.role)
print(api_keys.verify(control, key.raw)["role"])

print(can("member", Permission.EVAL_RUN), can("member", Permission.REDACTION_CONFIG_WRITE))

api_keys.revoke(control, actor_role="admin", actor_key_id=None, workspace_id=ws["id"], key_id=key.id)
print(api_keys.verify(control, key.raw))
print([a["action"] for a in control.list_audit(ws["id"])])

for actor in (key.id, api_keys.issue(
    control, actor_role="owner", actor_key_id=None,
    workspace_id=ws["id"], role="member", name="ci-2",
).id):
    try:
        api_keys.issue(control, actor_role="member", actor_key_id=actor,
                       workspace_id=ws["id"], role="admin", name="escalate")
    except PermissionError as exc:
        print(type(exc).__name__, exc)
```

```text
hfao_pat_ hfao_pat_ member
member
True False
None
['api_key:revoke', 'api_key:issue']
APIKeyError actor key is revoked
PermissionDeniedError role 'member' lacks permission 'api_key:issue'
```

- `verify` returns the key's row (and updates its last-used time) or `None`.
- Revocation takes effect on the next `verify`; there is no cache in front of
  the control plane.
- To rotate, issue a new key and revoke the old one.
- There is no CLI command for keys. Issue them from Python, as in
  [`serve_mcp.py`](mcp.md#starting-it). The cockpit's Settings tab lists keys
  but cannot create or revoke them.

`actor_role` is an argument supplied by the caller. With `actor_key_id` set,
`issue` and `revoke` require that key to be a live key of `workspace_id` whose
stored role equals `actor_role`, and `issue` refuses a role ranked above the
actor's. With `actor_key_id=None` (the bootstrap path) the caller is trusted.
`revoke` only revokes live keys of `workspace_id`. A revoked actor key is
refused with `APIKeyError: actor key is revoked` before any role check, as the
first exception above shows.

## Roles and permissions

Four roles, each including everything the one before it may do:

| Permission | viewer | member | admin | owner |
| :-- | :-: | :-: | :-: | :-: |
| `trace:read` | yes | yes | yes | yes |
| `score:write` | | yes | yes | yes |
| `annotation:write` | | yes | yes | yes |
| `dataset:write` | | yes | yes | yes |
| `eval:run` | | yes | yes | yes |
| `prompt:write` | | | yes | yes |
| `monitor:write` | | | yes | yes |
| `project:create` | | | yes | yes |
| `api_key:issue` | | | yes | yes |
| `api_key:revoke` | | | yes | yes |
| `trace:delete` | | | yes | yes |
| `settings:write` | | | yes | yes |
| `redaction:config:write` | | | | yes |
| `sso:config:write` | | | | yes |
| `project:delete` | | | | yes |

`hfao.auth.can(role, permission)` answers a question;
`hfao.auth.rbac.require_permission(role, permission)` raises
`PermissionDeniedError`.

## Where each check is enforced

The role matrix is a library. Whether it applies depends on the surface:

| Surface | Authentication | Workspace isolation | Role matrix |
| :-- | :-- | :-- | :-- |
| OTLP ingest (`/v1/traces`, `/v1/logs`) | **none** — the `Authorization` header is not read | none — the project comes from the span's attributes | not applied |
| HFAO MCP server | API key on every tool call | yes — a key can only name projects in its own workspace | applied — read tools need `trace:read`, and each write tool needs its own permission ([MCP server](mcp.md#authentication-and-authorization)) |
| Cockpit UI | **none** | none | not applied |
| Cockpit's Gradio MCP export | **none** | none | not applied |
| `hfao` CLI | none — whoever can run it has the data files | n/a | not applied |
| `api_keys.issue` / `api_keys.revoke` | n/a (library call) | n/a | applied to the caller-supplied `actor_role` |

In practice: the MCP server is the only network surface that authenticates,
and it separates both workspaces and roles. Treat the ingest endpoint and the
cockpit as unauthenticated services and protect them at the network layer.

Project-level isolation inside the storage layer does hold: read-only SQL is
rewritten so that a query for one project cannot read another's rows
([Storage](storage.md#read-only-sql)), and control-plane lookups are keyed by
project.

Per-project encryption of offloaded bodies (SPEC §13.5) is not implemented.

## Audit log

The control plane has an append-only `audit_log` per workspace
(`control.list_audit(workspace_id)`), with actor, action, target and details.
Entries are written by:

- `api_keys.issue` and `api_keys.revoke`;
- the MCP write tools `score_observation`, `create_subscription` and
  `run_eval`;
- the cockpit's write functions (create dataset, add a dataset item from a
  trace, create prompt, move prompt label, launch eval, create annotation
  queue, create monitor). Since the cockpit has no login, the actor on those
  entries is a fixed cockpit identity, not a person. *(read)*

SPEC §13.5 asks for "every write" to be audited. Writes made directly through
the Python API or the CLI do not add audit entries.

## Single sign-on

Two helper modules exist. **Neither is wired into the cockpit, the MCP server
or the ingest app**, so configuring them changes nothing by itself.

**Generic OIDC** — `hfao.auth.oidc` implements the pieces of an authorization
code flow as plain functions: `discover`, `make_state` / `make_nonce`,
`build_authorization_url`, `exchange_code_for_tokens`, and `verify_id_token`
(RS256 against the provider's JWKS). They take an `OIDCConfig` object from the
caller. `HFAO_OIDC_ISSUER_URL`, `HFAO_OIDC_CLIENT_ID` and
`HFAO_OIDC_CLIENT_SECRET` are parsed into `HFAOConfig`, but no code builds an
`OIDCConfig` from them.

**Hugging Face OAuth** — `hfao.auth.hf_oauth.verify_token(token)` calls the
Hub's `whoami-v2` endpoint and returns the user name, e-mail and
organisations. The cockpit has no `gr.LoginButton`.

SAML is out of scope for v1 (SPEC §13.3).
