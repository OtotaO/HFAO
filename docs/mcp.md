# MCP server

HFAO exposes its data as a Model Context Protocol server so that an agent — a
coding assistant, an on-call bot, your own tooling — can query traces, read
causal hypotheses, check costs and launch evals without a UI (SPEC §9).

It is built with FastMCP and speaks **Streamable HTTP** at `/mcp`.

!!! note "What was run"
    The server was started with the script below and exercised with the
    FastMCP client over HTTP on `localhost:4319`: tool listing, tool calls, the
    resource template, the prompt, a bad key, an unknown project, a
    `viewer`-role key, and read-only mode. It was not connected to any
    third-party MCP client application.

## Starting it

!!! warning "No shipped command starts this server"
    `hfao up` launches the cockpit only. The Compose file and the Helm chart
    publish port 4319 on the cockpit container, but nothing listens there
    ([details](known-limitations.md#nothing-starts-the-mcp-server)). Start the
    server yourself with `hfao.mcp_server.serve`.

`serve_mcp.py` bootstraps a workspace, a project and an API key (the server
refuses unauthenticated tool calls, and there is no CLI for issuing keys), then
serves:

```python
"""Bootstrap a workspace + API key and serve the HFAO MCP server."""

from hfao.auth import api_keys
from hfao.config import HFAOConfig
from hfao.mcp_server import serve
from hfao.storage.control_plane import ControlPlane
from hfao.storage.duckdb_backend import DuckDBBackend

config = HFAOConfig.from_env()
backend = DuckDBBackend(config.duckdb_path)
backend.init_schema()
control = ControlPlane(config.control_plane_dsn)
control.init_schema()

workspace = control.get_workspace_by_slug("default") or control.create_workspace(
    slug="default", name="Default"
)
try:
    control.get_project(config.project)
except KeyError:
    control.create_project_with_id(
        project_id=config.project,
        workspace_id=workspace["id"],
        slug=config.project,
        name=config.project,
    )
key = api_keys.issue(
    control,
    actor_role="owner",
    actor_key_id=None,
    workspace_id=workspace["id"],
    role="admin",
    name="mcp-quickstart",
)
print(f"API key (shown once): {key.raw}", flush=True)

serve(config, backend, control, host="127.0.0.1", port=4319)
```

```console
$ export HFAO_PROJECT=demo HFAO_DUCKDB_PATH=./hfao.duckdb HFAO_CONTROL_PLANE_DSN=sqlite:///hfao-control.db
$ uv run python serve_mcp.py
API key (shown once): hfao_pat_…
```

The first key also makes [ingest require one](ingest.md#authentication).
Every run of this script issues another key; in a real deployment issue keys
once and keep them ([Auth & RBAC](auth.md#api-keys)). The script opens the
DuckDB file itself, so do not run it against a file another process is writing.

Other entry points in `hfao.mcp_server`: `build_server(config, backend,
control)` returns the FastMCP object, and `build_asgi_app(...)` returns an ASGI
app you can mount in your own server.

## Calling it

```python
import asyncio
import os

from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport


async def main() -> None:
    transport = StreamableHttpTransport(
        "http://localhost:4319/mcp",
        headers={"Authorization": f"Bearer {os.environ['HFAO_API_KEY']}"},
    )
    async with Client(transport) as client:
        print(len(await client.list_tools()), "tools")
        traces = await client.call_tool("list_traces", {"project": "demo", "limit": 2})
        for row in traces.data:
            print(row["trace_id"], row["span_count"], row["has_error"])
        report = await client.call_tool(
            "get_causal_attribution",
            {"project": "demo", "trace_id": traces.data[0]["trace_id"]},
        )
        print(report.data["disclaimer"])
        print(len(report.data["hypotheses"]), "hypotheses")


asyncio.run(main())
```

Run against a project holding seeded demo traces, with `HFAO_API_KEY` set to
the key printed above, this printed `15 tools`, two trace rows, and:

```text
These are ranked hypotheses produced by static analysis and/or an LLM judge, not verdicts. Weigh each by its confidence, method, and evidence.
0 hypotheses
```

(Zero hypotheses, because nothing had run the
[causal pipeline](causal/index.md#running-the-pipeline) on that trace.)

Any MCP client that supports Streamable HTTP and lets you set an
`Authorization` header should be able to connect to the same URL; none was
tested for these docs.

## Tools

Fifteen tools, one resource template and one prompt. The
[MCP tool reference](reference/mcp-tools.md) is generated from the running
server and lists every argument.

| Group | Tools |
| :-- | :-- |
| Traces | `list_traces`, `get_trace`, `search_traces`, `compare_runs` |
| Causal | `get_causal_attribution`, `list_decisive_errors` |
| Evals & prompts | `run_eval`, `get_prompt`, `list_prompts` |
| Cost | `get_cost_by` |
| Insights & routing | `list_insights`, `get_insight`, `list_subscriptions`, `create_subscription` |
| Writes | `score_observation`, `create_subscription` |

- Resource template `hfao://traces/{project}/{trace_id}` returns a trace as
  JSON.
- Prompt `explain_failure(project, trace_id)` returns a templated prompt for
  the client's own model.

Notes on specific tools:

- `get_causal_attribution` and `list_decisive_errors` return **hypotheses**,
  each with `confidence`, `method`, `replay_supported` and `evidence`, plus the
  disclaimer shown above. They read stored edges; they do not run the
  pipeline.
- `list_traces` takes a `where` SQL fragment. It must stay inside a small
  allow-listed grammar (`hfao.mcp_server.where`): string and numeric
  literals, `events_current` columns other than `project_id`, comparison and
  boolean operators, `lower` / `upper` / `coalesce`, and balanced
  parentheses — no subqueries or other functions. It is then applied inside
  the project-scoped, read-only query path. It selects the traces in which at
  least one observation matches; each summary covers the whole trace.
- `search_traces` looks for the query as literal text, ignoring case. There is
  no semantic search in v1 (SPEC §16 Q-36).
- `run_eval` with a `runtime_url` makes the HFAO server send each dataset item's
  input and metadata to that address. Addresses are not restricted, so whoever
  holds a `member` key can reach hosts that only the server can reach.
- `get_cost_by` reads the daily rollup, which on DuckDB is empty until
  something [refreshes it](cost.md#the-daily-rollup). It does not say how many
  calls are unpriced.
- There is no free-form SQL tool. From Python, use
  [`execute_readonly_sql`](storage.md#read-only-sql).
- `create_subscription` requires `channels` (pass `[]` for none), which must be
  [allowed webhook URLs](monitors.md#channels).

## Authentication and authorization

Send an HFAO API key with every request, as either

- `Authorization: Bearer hfao_pat_…`, or
- HTTP Basic with the workspace slug as the user name and the key as the
  password.

What is and is not enforced — each point was checked against the running
server:

| Check | Behaviour |
| :-- | :-- |
| Missing or invalid key | The MCP `initialize` handshake still succeeds (HTTP 200). Every **tool call** fails with `authentication required: present a valid hfao_pat_ API key`. |
| Project in another workspace, or unknown | Tool call fails with `project nope is not in workspace <slug>`. Unknown and foreign projects get the same message on purpose, so a key cannot tell which project ids exist (`authorize_project`). *(read)* |
| Role of the key | Checked against the [role matrix](auth.md#roles-and-permissions): `score_observation` needs `score:write`, `run_eval` needs `eval:run`, `create_subscription` needs `monitor:write`, and read tools need `trace:read`. *(read)* |
| Revoked key | `api_keys.verify` returns nothing for a revoked key (checked at the library level, not through the server). |

Since authentication happens per tool call, the tool *list* is visible to an
unauthenticated client.

SPEC §9.3 also describes exchanging a Hugging Face OAuth token for an HFAO
session on Spaces deployments. The server has no such flow; API keys are the
only credential it accepts (deferred to after v1.0.0, SPEC §16 Q-35).

## Read-only mode

Set `HFAO_MCP_READ_ONLY=true` (also `1`, `yes`, `on`) to refuse the tools
that write:

```text
Error calling tool 'score_observation': server is in read-only mode (HFAO_MCP_READ_ONLY=true)
```

`create_subscription` and `run_eval` have the same guard. *(read)*

## Audit

`score_observation`, `create_subscription` and `run_eval` write an audit
entry (actor = the API key id) to the workspace's audit log. *(read)* See [Auth & RBAC](auth.md#audit-log).

## The cockpit's MCP export is a different thing

Gradio can expose a Blocks app's handlers as MCP tools, and `hfao up` enables
that by default at `/gradio_api/mcp/` on the cockpit's port. That endpoint is
generated by Gradio from the UI, uses the cockpit's login instead of API keys,
and is not the server described on this page. See [Cockpit](cockpit.md#gradio-mcp-export).
