# Cockpit

The cockpit is a single-file Gradio app (`apps/cockpit/cockpit.py`, SPEC §10)
for browsing traces and managing datasets, prompts and monitors. It reads the
hot tier and the control plane directly; it does not go through the ingest or
MCP servers.

!!! note "What was run"
    The cockpit was launched with `hfao up --host 127.0.0.1 --port 7911` and
    answered HTTP 200 on its root URL, and its Gradio MCP endpoint was listed
    with a FastMCP client. The tab descriptions
    on this page come from reading `cockpit.py`; the UI was not driven in a
    browser for these docs.

## Launching

The cockpit lives outside the installed `hfao` package, so run it from the
repository root with the root on the import path:

```console
$ PYTHONPATH=. uv run hfao up --host 127.0.0.1
```

Without `PYTHONPATH=.` the command exits with "the cockpit package
(apps.cockpit) is not importable from this environment"; run
`PYTHONPATH=. uv run hfao up` from the repository root. Options (`--host`, `--port`,
`--mcp-server/--no-mcp-server`, `--share`) are in the
[CLI reference](reference/cli.md#hfao-up).

`hfao up` starts the cockpit only — not the OTLP endpoint and not the
[HFAO MCP server](mcp.md).

!!! danger "Open until you create a user"
    With no users there is no login: anyone who can reach the port can read
    every project, create datasets, prompts, annotation queues and monitors, and
    launch eval runs. `hfao up` therefore listens on `127.0.0.1` by default and
    refuses any address other than loopback. `--share` is not refused: it
    publishes the open cockpit through a public Gradio tunnel.

    Create a user, then restart `hfao up`:

    ```console
    $ hfao user add alice --role owner
    $ PYTHONPATH=. uv run hfao up --host 0.0.0.0
    ```

    From then on the cockpit asks for a login, and applies the user's workspace
    and role to every read and write
    ([Auth](auth.md#cockpit-users)). It serves plain HTTP; put TLS in front of
    it. OIDC header forwarding (SPEC §10.5) is not implemented.

## Storage

The cockpit opens the backend named by `HFAO_BACKEND` (DuckDB by default, the
ClickHouse backend when set to `clickhouse`) and the control plane from
`HFAO_CONTROL_PLANE_DSN`. With DuckDB it opens the file for each request and
closes it again; another process holding the file open for writing can make a
request fail.

A workspace selector, a project selector and a Refresh button sit above the tabs.

## Tabs

| Tab | What it does |
| :-- | :-- |
| **Home** | Last-24-hour counts (traces, spans, error rate, total cost) over at most 5000 recent traces; recent activity. |
| **Traces** | Table of traces with an optional SQL `WHERE` filter and a row limit (≤ 5000). The filter selects traces in which some span matches; each row covers the whole trace. Clicking a row opens it in Trace detail. |
| **Trace detail** | Paste a trace id (or click one in Traces): span tree, the trace rendered as a chat, a Scores table, a Causal edges table (source, target, edge type, confidence, method, replay supported), and an "Add to dataset" accordion that adds the root span (or a chosen observation) to a dataset as an item. |
| **Live tail** | Polls the latest traces once a second. |
| **Datasets** | List and create datasets; select one to see its items. |
| **Prompts** | List prompts; create a version (text or chat) with an optional label; move a label to a version. |
| **Evals** | Launch an offline eval run over a dataset (evaluators and an optional gate; echo runtime only), and list past runs aggregated from scores by `eval_run_id`. |
| **Annotations** | List and create annotation queues. |
| **Monitors** | List monitors and their alert history; preview the SQL a description generates; create a monitor. |
| **Costs** | Cost pivot by a chosen dimension over a window, with an HTML bar chart of cost per group, and a count of [unpriced calls](cost.md#where-cost-lives). |
| **Insights** | List insights filtered by age and minimum severity; open one by id. |
| **Settings** | Shows the effective configuration, the API keys in the control plane (prefix, role, name, revoked; with a login, your workspace's only) and the project's insight-routing subscriptions (SPEC §16 Q-19). |
| **Ask HFAO** | A keyword-routed chat box; see below. |

Compared with SPEC §10.2, the following are not in the UI: an annotation
review mode, a prompt diff view, forms for retention, redaction, judge model
or API-key management, and the Trace detail "Re-run causal attribution"
button. Eval runs launched from the cockpit use the echo runtime; a runtime
URL is only accepted by `hfao eval run --runtime` and the MCP `run_eval`
tool.
Use the [CLI](reference/cli.md), the [MCP tools](reference/mcp-tools.md) or the
Python API for those.

Things worth knowing when reading the tabs:

- **Causal edges are hypotheses.** The table shows `method` and `confidence`
  but not `evidence`, and it does not relabel `LLM_JUDGE` rows. Read every
  `LLM_JUDGE` row as a hypothesis, not a cause
  ([Causal attribution](causal/index.md)).
- **Costs** reads the daily rollup, which on DuckDB is empty until something
  [refreshes it](cost.md#the-daily-rollup). The cockpit does not refresh it.
- **Monitors** created here are stored but not evaluated by the cockpit; see
  [Monitors → Scheduling](monitors.md#scheduling).
- **Settings** is a read-only view. The values come from the process
  environment; nothing on the tab changes them.

### Ask HFAO

The chat box is a deterministic keyword router, not a language model:

| Your message contains | Answer |
| :-- | :-- |
| `trace <token>`, where the token is an existing trace id or looks like an id (contains a digit, `-` or `_`); checked before the keywords below | span count and status of that trace, plus up to five stored causal hypotheses with their evidence |
| `fail`, `error` or `decisive` | the ten most recent traces with an error |
| `cost` | cost by model over the last 7 days |
| anything else | recent traces |

It queries the storage backend in-process. No model is called and nothing is
sent anywhere.

## Gradio MCP export

With `--mcp-server` (the default), Gradio publishes the app's event handlers
as MCP tools at `/gradio_api/mcp/` on the cockpit's port. Only listeners with
an explicit `cockpit.read.*` or `cockpit.write.*` `api_name` are exported;
every other listener is registered with `api_visibility="private"`. Listing
the endpoint on a running cockpit returned 25 tools:

- 18 `cockpit_read_*` tools;
- 7 `cockpit_write_*` tools: add dataset item from trace, create dataset,
  create prompt, move prompt label, launch eval, create annotation queue,
  create monitor.

The export uses the cockpit's login. With no users it is open. With users it
needs the cookie of a signed-in browser session, which most MCP clients cannot
send.

This export is a by-product of the UI. The supported agent interface is the
[HFAO MCP server](mcp.md), which has API-key authentication and workspace
scoping. Pass `--no-mcp-server` to turn the Gradio export off.
