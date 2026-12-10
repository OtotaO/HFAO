# Cockpit

The cockpit is a single-file Gradio app (`apps/cockpit/cockpit.py`, SPEC §10)
for browsing traces and managing datasets, prompts and monitors. It reads the
hot tier and the control plane directly; it does not go through the ingest or
MCP servers.

!!! note "What was run"
    The cockpit was launched with the command below and answered HTTP 200 on
    its root URL, and its Gradio MCP endpoint was listed. The tab descriptions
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

!!! danger "No login, and write handlers are exposed"
    The cockpit has no authentication of any kind: no login button, no
    password, no role check on its forms. Anyone who can reach the port can
    read every project and create datasets, prompts, annotation queues and
    monitors. `--share` publishes it through a public Gradio tunnel.

    Bind it to `127.0.0.1` (as above) or put it behind an authenticating
    proxy. SPEC §10.5 describes Hugging Face OAuth, a self-host login and OIDC
    header forwarding; none of these is implemented.

## Storage

The cockpit opens the backend named by `HFAO_BACKEND` (DuckDB by default, the
ClickHouse backend when set to `clickhouse`) and the SQLite control plane from
`HFAO_CONTROL_PLANE_DSN`. With DuckDB it opens the file for each request and
closes it again; another process holding the file open for writing can make a
request fail.

A project selector and a Refresh button sit above the tabs.

## Tabs

| Tab | What it does |
| :-- | :-- |
| **Home** | Counts over the most recent 200 traces: traces, spans, error rate, total cost; recent activity. |
| **Traces** | Table of traces with an optional SQL `WHERE` filter. |
| **Trace detail** | Paste a trace id: span tree, the trace rendered as a chat, a Scores table, and a Causal edges table (source, target, edge type, confidence, method, replay supported). |
| **Live tail** | Polls the latest traces once a second. |
| **Datasets** | List and create datasets. |
| **Prompts** | List prompts; create a version (text or chat) with an optional label; move a label to a version. |
| **Evals** | Read-only list of past eval runs, aggregated from scores by `eval_run_id`. |
| **Annotations** | List and create annotation queues. |
| **Monitors** | List monitors; preview the SQL a description generates; create a monitor. |
| **Costs** | Cost pivot by a chosen dimension over a window. |
| **Insights** | List insights filtered by age and minimum severity; open one by id. |
| **Settings** | Shows the effective configuration and the API keys in the control plane (prefix, role, name, revoked). |
| **Ask HFAO** | A keyword-routed chat box; see below. |

Compared with SPEC §10.2, the following are not in the UI: launching an eval
run, an annotation review mode, alert history, a prompt diff view, a cost
chart, forms for retention, redaction, judge model or API-key management, and
the Trace detail buttons ("Add to dataset", "Re-run causal attribution").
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
| `fail`, `error` or `decisive` | the ten most recent traces with an error |
| `cost` | cost by model over the last 7 days |
| starts with `trace ` followed by an id | span count and status of that trace, plus up to five stored causal hypotheses |
| anything else | recent traces |

It queries the storage backend in-process. No model is called and nothing is
sent anywhere.

## Gradio MCP export

With `--mcp-server` (the default), Gradio publishes the app's event handlers
as MCP tools at `/gradio_api/mcp/` on the cockpit's port. Listing that endpoint
on a running cockpit returned 37 tools. That set:

- includes the handlers named `cockpit.read.*` and five `cockpit.write.*`
  handlers (create dataset, create prompt, move prompt label, create
  annotation queue, create monitor);
- also includes handlers that were given no `api_name`, under generated names
  such as `_list` and `_load` — SPEC §10.4 says only `cockpit.read.*` and
  `cockpit.write.*` should be exported;
- has **no authentication**.

This export is a by-product of the UI. The supported agent interface is the
[HFAO MCP server](mcp.md), which has API-key authentication and workspace
scoping. Pass `--no-mcp-server` to turn the Gradio export off.
