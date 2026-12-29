# Auth & RBAC

SPEC §13 describes workspaces, four roles, API tokens, SSO and an audit log.
This page documents what the code does today, which is narrower. Read the
[enforcement table](#where-each-check-is-enforced) before relying on any of it
as a security boundary.

!!! note "What was run"
    The API-key and role example below was executed. The MCP server's checks
    were exercised over HTTP ([MCP server](mcp.md#authentication-and-authorization)).
    The OIDC and Hugging Face OAuth helpers were **not** run: they need an
    identity provider or network access to huggingface.co. `hfao user add` was
    run with the password on standard input, and `hfao up` with a password file.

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
- **Users** sign in to the cockpit. Each belongs to one workspace and has one
  role. SPEC §13.1 allows several workspaces per user; that is not implemented.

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
- Revocation takes effect on the next `verify`. The ingest server caches
  answers for 5 seconds, so there a revoked key works for up to that long.
- The first key you issue also makes ingest
  [require a key](ingest.md#authentication). Give your applications one
  (`HFAO_API_KEY`, role `member` or above) at the same time.
- To rotate, issue a new key and revoke the old one.
- There is no CLI command for keys. Issue them from Python, as in
  [`issue_key.py`](mcp.md#issuing-a-key). The cockpit's Settings tab lists keys
  but cannot create or revoke them.

`actor_role` is an argument supplied by the caller. With `actor_key_id` set,
`issue` and `revoke` require that key to be a live key of `workspace_id` whose
stored role equals `actor_role`, and `issue` refuses a role ranked above the
actor's. With `actor_key_id=None` (the bootstrap path) the caller is trusted.
`revoke` only revokes live keys of `workspace_id`. A revoked actor key is
refused with `APIKeyError: actor key is revoked` before any role check, as the
first exception above shows.

## Cockpit users

```console
$ hfao user add alice --role owner
Password:
Repeat for confirmation:
Created user alice: role owner, workspace default
```

The password is prompted for, or read from the first line of standard input
when that is not a terminal. `--workspace` takes the slug of an existing
workspace; `default` is created if missing. The command writes to the control
plane named by `HFAO_CONTROL_PLANE_DSN`, so set it as for the cockpit.
Passwords are stored as salted scrypt hashes.

The cockpit asks for a login once one user exists. Restart `hfao up` after
adding the first; until then the running cockpit refuses every request.
Signed-in users see only the projects of their workspace, and each write needs
the permission below. A project id that is not in the control plane counts as
part of the `default` workspace.

There is no command to change a password or a role, or to list or remove users,
and login attempts are not limited.

### The first user from the environment

`hfao up` refuses `--share`, and any `--host` other than loopback, until a user
exists. A container always listens on `0.0.0.0`. So that it can start without a
prompt, name the first user in two variables:

```console
$ (umask 077; openssl rand -base64 18 > admin-password)
$ export HFAO_ADMIN_USER=admin HFAO_ADMIN_PASSWORD_FILE=./admin-password
$ PYTHONPATH=. uv run hfao up --host 0.0.0.0
Created the first owner admin (HFAO_ADMIN_USER).
```

(Output abridged.) If the control plane has no user, `hfao up` creates this one as
`owner` in the `default` workspace. The password is the content of the file
without trailing newlines.

- Once any user exists, both variables are ignored. They never change a user or a
  password, and the file may be gone.
- If only one is set, or the file is missing, unreadable, empty or not UTF-8,
  `hfao up` exits with a message.
- They have no effect on a [Hugging Face Space](#on-a-hugging-face-space), which
  has no passwords.

[Storage](storage.md#docker-compose-not-run) has the Compose and Helm commands.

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
| OTLP ingest (`/v1/traces`, `/v1/logs`) | API key, once one has been issued ([Ingest](ingest.md#authentication)) | yes, with a key | writing needs `member` or above |
| Ingest `/metrics`, `/health` | **none** | n/a | n/a |
| HFAO MCP server | API key on every tool call | yes — a key can only name projects in its own workspace | applied — read tools need `trace:read`, and each write tool needs its own permission ([MCP server](mcp.md#authentication-and-authorization)) |
| Cockpit UI | user name and password, once a user exists | yes, with a login | applied, with a login |
| Cockpit's Gradio MCP export | same session as the UI | same | same |
| `hfao` CLI | none — whoever can run it has the data files | n/a | not applied |
| `api_keys.issue` / `api_keys.revoke` | n/a (library call) | n/a | applied to the caller-supplied `actor_role` |

A fresh install has no keys and no users, so ingest and the cockpit are open.
Before you expose them, create a cockpit user, issue an API key, and use TLS in
front of both: HFAO serves plain HTTP. `hfao up` binds `127.0.0.1`, ingest
included; the standalone `python -m hfao.ingest.server` binds `0.0.0.0`.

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
  trace, re-run attribution, create prompt, move prompt label, launch eval,
  create annotation queue, create monitor). The actor is the signed-in user, or
  `cockpit` while login is off;
- `hfao user add` (actor `cli`).

SPEC §13.5 asks for "every write" to be audited. Writes made directly through
the Python API or by other CLI commands do not add audit entries.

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

**Hugging Face tokens** — `hfao.auth.hf_oauth.verify_token(token)` calls the
Hub's `whoami-v2` endpoint and returns the user name, e-mail and
organisations.

### On a Hugging Face Space

There the cockpit shows Gradio's Hugging Face sign-in button instead of the
password form. This was tested against a stand-in for the sign-in server, not on a
real Space.

- Install the extra `hfao[space]`; the images include it. Without it `hfao up` stops
  and names it.
- Set `hf_oauth: true` in the metadata of the Space's README.
- The account that owns the Space (`SPACE_AUTHOR_NAME`) becomes `owner` of the
  `default` workspace when it first signs in.
- Everyone else is refused until an HFAO user with exactly their Hub user name
  exists. `hfao user add` creates it; the password it asks for is not used there.
- If an organization owns the Space, no account matches the owner, so add the first
  user by hand.

SAML is out of scope for v1 (SPEC §13.3).
