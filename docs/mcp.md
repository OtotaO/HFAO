# MCP server

HFAO exposes its data as a Model Context Protocol server so that an agent — a
coding assistant, an on-call bot, your own tooling — can query traces, read
causal hypotheses, check costs and launch evals without a UI (SPEC §9).

It is built with FastMCP and speaks **Streamable HTTP** at `/mcp`.

!!! note "What was run"
    The server was started with `hfao up` and from Python, and exercised
    with the FastMCP client over HTTP on `localhost:4319`: tool listing, tool calls, the
    resource template, the prompt, a bad key, an unknown project, a
    `viewer`-role key, and read-only mode. Claude Code was registered against
    `hfao up` and reported the server as connected; no other client
    application was tried.

## Starting it

`hfao up` serves it at `http://localhost:4319/mcp`, next to the cockpit, with
both DuckDB and ClickHouse. It listens on the same `--host` as the cockpit;
`--mcp-port` changes the port.

```console
$ PYTHONPATH=. uv run hfao up
  cockpit  http://127.0.0.1:7860
  MCP      http://127.0.0.1:4319/mcp
  OTLP     http://127.0.0.1:4318
HFAO is ready. Stop it with Ctrl-C.
```

(Output abridged.)

Each time a client disconnects, the MCP library may log a traceback, "Error in
standalone SSE writer". It is harmless. *(read)*

To host the server yourself, `hfao.mcp_server` has `serve(config, backend,
control, host=…, port=…)`, `build_server(config, backend, control)`, which
returns the FastMCP object, and `build_asgi_app(...)`, which returns an ASGI app
to mount in your own server. With DuckDB the `backend` must live in the one
process that owns the file.

## Issuing a key

The server refuses tool calls without an API key, and there is no command to
issue one. Save this as `issue_key.py`; it can run while `hfao up` does:

```python
from hfao.auth import api_keys
from hfao.config import HFAOConfig
from hfao.storage.control_plane import ControlPlane

control = ControlPlane(HFAOConfig.from_env().control_plane_dsn)
control.init_schema()
workspace = control.get_workspace_by_slug("default") or control.create_workspace(
    slug="default", name="Default"
)
key = api_keys.issue(
    control,
    actor_role="owner",
    actor_key_id=None,
    workspace_id=workspace["id"],
    role="member",
    name="quickstart",
)
print(key.raw)
```

```console
$ export HFAO_API_KEY=$(uv run python issue_key.py)
```

Run it with the `HFAO_CONTROL_PLANE_DSN` of the server. The key is shown once,
and every run issues another. Pick the role by what the client may do
([Auth & RBAC](auth.md#roles-and-permissions)).

The first key also makes [ingest require one](ingest.md#authentication).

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

Run against a project holding seeded demo traces, with `HFAO_API_KEY` set as
above, this printed `15 tools`, two trace rows, and:

```text
These are ranked hypotheses produced by static analysis and/or an LLM judge, not verdicts. Weigh each by its confidence, method, and evidence.
0 hypotheses
```

(Zero hypotheses, because nothing had attributed that trace yet. Failing traces get them
[automatically](causal/index.md#automatic-attribution), about two minutes after
they arrive.)

Claude Code connects like this:

```console
$ claude mcp add --transport http hfao http://localhost:4319/mcp --header "Authorization: Bearer $HFAO_API_KEY"
$ claude mcp list
hfao: http://localhost:4319/mcp (HTTP) - √ Connected
```

Any other MCP client that supports Streamable HTTP and lets you set an
`Authorization` header should be able to use the same URL; none was tested.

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
- `get_trace` and the trace resource include
  [offloaded bodies](storage.md#body-offload), up to 1 MiB per trace. An
  observation with a body that was cut or cannot be read has the keys `input_note`
  and `output_note`, which say so. They are HFAO's words, not trace content.
- `search_traces` and the `where` of `list_traces` do not look inside offloaded
  bodies.
- `run_eval` with a `runtime_url` makes the HFAO server send each dataset item's
  input and metadata to that address. Addresses are not restricted, so whoever
  holds a `member` key can reach hosts that only the server can reach.
- `get_cost_by` reads the [daily rollup](cost.md#the-daily-rollup), which on
  DuckDB is up to a minute old. It does not say how many calls are unpriced.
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
