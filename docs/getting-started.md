# Getting started

This page takes a source checkout from nothing to: traces in DuckDB, a real
OTLP round-trip through the SDK, the cockpit, and a gated eval run. No API keys
are needed.

!!! note "What was run"
    Every command and script on this page was executed in a fresh clone (of a
    local copy of the repository) with `uv run`, on Linux with Python 3.10, and
    the output shown is what came back.

## Install from source

`hfao` is **not on PyPI yet**, so `pip install hfao` does not work. Install
from a checkout with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/OtotaO/HFAO.git
cd HFAO
uv sync
```

Python 3.10 or newer is required (`requires-python = ">=3.10"`). `uv sync`
installs the `hfao` package in editable mode and puts the `hfao` command in the
project virtualenv; run it as `uv run hfao`.

```console
$ uv run hfao --version
hfao 1.0.0
```

The version string comes from `pyproject.toml`. It is not a release: nothing
has been tagged or published.

## Choose where data lives

The defaults in [Configuration](reference/configuration.md) point at `/data`,
which normally needs root. `hfao` commands then use the working directory
instead. Set the three paths and the data stays in one place, wherever you start
a command:

```bash
export HFAO_HOME="$PWD/.hfao"
mkdir -p "$HFAO_HOME"
export HFAO_PROJECT=demo
export HFAO_DUCKDB_PATH="$HFAO_HOME/hfao.duckdb"
export HFAO_CONTROL_PLANE_DSN="sqlite:///$HFAO_HOME/control.db"
export HFAO_BODIES_PATH="$HFAO_HOME/bodies"
```

`HFAO_DUCKDB_PATH` is the hot tier (traces, scores, causal edges).
`HFAO_CONTROL_PLANE_DSN` is the SQLite control plane (projects, users, API keys,
datasets, prompts, monitors, …). `HFAO_BODIES_PATH` receives request/response
bodies larger than 64 KiB.

## Start HFAO

```console
$ PYTHONPATH=. uv run hfao up
  cockpit  http://127.0.0.1:7860
  MCP      http://127.0.0.1:4319/mcp
  OTLP     http://127.0.0.1:4318
HFAO is ready. Stop it with Ctrl-C.
```

(Log lines before these are left out.) `PYTHONPATH=.` is needed because the
cockpit lives in `apps/`, outside the installed package; run the command from the
repository root. It creates the schemas on first use.

This one process serves the cockpit, the OTLP endpoint and the
[HFAO MCP server](mcp.md), and runs the
[background workers](storage.md#background-workers). DuckDB allows only one
process per file, which is why they are together. All of it listens on this
machine only.

## Send spans over OTLP

In a second terminal, with the same variables set:

```console
$ curl -s http://localhost:4318/health
{"status":"ok"}
```

Now an instrumented program. Save as `sdk_app.py`:

```python
import hfao

ctx = hfao.init(project="demo", base_url="http://localhost:4318")


@hfao.observe(type="TOOL")
def lookup(city: str) -> str:
    return f"{city}: 21C, contact ops@example.com"


@hfao.observe(name="answer", type="AGENT")
def answer(question: str) -> str:
    hfao.prompt("weather-answer", version=3, label="production")
    result = lookup("Paris")
    hfao.score("helpfulness", value=0.9, comment="looks right")
    return f"{question} -> {result}"


with hfao.session(session_id="sess-1", user_id="alice"):
    print(answer("weather in Paris?"))

ctx.tracer_provider.force_flush()
print(ctx.instrumentors, ctx.mcp_patched)
```

```console
$ uv run python sdk_app.py
weather in Paris? -> Paris: 21C, contact ops@example.com
() True
```

The empty tuple is the list of auto-instrumented OpenInference packages — none
are installed in a bare checkout. `True` means that MCP tool calls carry trace
context ([Ingest](ingest.md#mcp-and-a2a-context)). `force_flush()` makes the batch exporter send
before the process exits.

## Look at it

Open <http://localhost:7860>. The trace is in the Traces tab a few seconds after
it was sent; click it for the span tree, the scores and the
[causal edges](causal/index.md). The [Cockpit](cockpit.md) page describes the
tabs.

The cockpit is open until you create a user, and by default it also publishes its
handlers, including the ones that write, as Gradio MCP tools; `--no-mcp-server`
turns that off. `hfao up` refuses `--share`, and any `--host` other than loopback,
until `hfao user add NAME --role owner` has created a user.

To query the same data from an agent, [issue a key](mcp.md#issuing-a-key) and
connect an [MCP client](mcp.md#calling-it).

## Use the command line

The remaining commands open the DuckDB file themselves, so **stop `hfao up` with
Ctrl-C first**. While it runs they fail with "DuckDB file … is locked by another
process".

```console
$ uv run hfao query 2
                             hfao query — last 2 traces (demo)
╭───────────────────┬──────────────┬───────┬─────────┬────────┬─────────┬────────┬─────────╮
│ trace_id          │ op           │ spans │ latency │ tokens │    cost │ status │ session │
├───────────────────┼──────────────┼───────┼─────────┼────────┼─────────┼────────┼─────────┤
│ a13810078c38da0c… │ hfao.session │     3 │    0 ms │      0 │ $0.0000 │   ok   │ sess-1  │
╰───────────────────┴──────────────┴───────┴─────────┴────────┴─────────┴────────┴─────────╯
```

What that trace stored, read back with `DuckDBBackend.get_trace` and
`get_scores` (columns: name, type, session, user,
prompt name, version, label, output):

```text
hfao.session SPAN sess-1 alice None None None
answer AGENT sess-1 alice weather-answer 3 production "weather in Paris? -> Paris: 21C, contact [REDACTED:email]"
__main__.lookup TOOL sess-1 alice None None None "Paris: 21C, contact [REDACTED:email]"
score helpfulness 0.9 EXTERNAL looks right
```

- `hfao.prompt(...)` set `prompt_name`, `prompt_version` and `prompt_label`
  on the observation it ran in.
- `hfao.score(...)` arrived with its value, comment and `source="EXTERNAL"`.
- The e-mail address in the outputs was stored as `[REDACTED:email]`.

The built-in generator adds synthetic traces. It pushes them through the same
normalize → redact → body-offload steps as the OTLP endpoint and writes straight
to DuckDB:

```console
$ uv run hfao ingest send --count 3 --vary --seed 7
ingested trace_id=c5f9d2245e04359b2d8d360583cc1151
ingested trace_id=a67bc757c904717b9211d391cd63b5a2
ingested trace_id=0de1f3dc590fe6744bf4aca53b66b52f

$ uv run hfao query 4
                                hfao query — last 4 traces (demo)
╭───────────────────┬──────────────┬───────┬─────────┬────────┬─────────┬────────┬───────────────╮
│ trace_id          │ op           │ spans │ latency │ tokens │    cost │ status │ session       │
├───────────────────┼──────────────┼───────┼─────────┼────────┼─────────┼────────┼───────────────┤
│ a67bc757c904717b… │ invoke_agent │     1 │  273 ms │    513 │ $0.0512 │ error  │ conv-56341576 │
│ 0de1f3dc590fe674… │ chat         │     1 │ 1034 ms │    677 │ $0.0064 │   ok   │ conv-01d52fd1 │
│ c5f9d2245e04359b… │ invoke_agent │     1 │ 1737 ms │    398 │ $0.0074 │   ok   │ conv-96aecaf7 │
│ a13810078c38da0c… │ hfao.session │     3 │    0 ms │      0 │ $0.0000 │   ok   │ sess-1        │
╰───────────────────┴──────────────┴───────┴─────────┴────────┴─────────┴────────┴───────────────╯
```

Trace ids are random, so yours will differ. The cost on the synthetic rows is a
random number. Real calls get a cost from the client or from a price file you
supply (see [Cost](cost.md)). `uv run hfao dashboard` prints a summary of the same
database, and `uv run hfao seed --count 25` adds a larger batch.

## Run a gated eval

`scripts/demo_seed_eval.py` creates a five-item dataset called `goldens` whose
expected output equals its input. With no `--runtime`, `hfao eval run` uses the
built-in echo runtime (output = input), so the gate passes without any model:

```console
$ uv run python scripts/demo_seed_eval.py
dataset 'goldens' ready: id=ds_233cb1461dfe4a5a932df5d8 project=demo items=5

$ uv run hfao eval run goldens --evaluators exact_match,levenshtein_ratio --gate "exact_match>=0.9"
           Eval run
 er_53bd580f8af3439c871c6bc8
┏━━━━━━━━━━━━━━━━━━━┳━━━━━━━━┓
┃ metric            ┃   mean ┃
┡━━━━━━━━━━━━━━━━━━━╇━━━━━━━━┩
│ exact_match       │ 1.0000 │
│ levenshtein_ratio │ 1.0000 │
└───────────────────┴────────┘
items=5 status=done gate=exact_match>=0.9 passed=True
```

The command exits 0 when the gate passes and 1 when it fails; see
[Evals & CI gates](evals.md).

## The scripted version

`scripts/demo.sh` runs migrate → `ingest send` → `query` → seed → gated eval →
`hfao up` in a throwaway directory, checks that the cockpit answers, and stops.

## Next

- Instrument a real framework: [Framework integrations](integrations/index.md).
- Let an MCP client query the data: [MCP server](mcp.md).
- Every environment variable: [Configuration](reference/configuration.md).
- Every command and flag: [CLI reference](reference/cli.md).
