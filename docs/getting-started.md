# Getting started

This page takes a source checkout from nothing to: traces in DuckDB, a real
OTLP round-trip through the SDK, the cockpit, and a gated eval run. No API keys
are needed.

!!! note "What was run"
    Every command and script on this page was executed from an existing
    checkout with `uv run`, on Linux with Python 3.13, and the output shown is
    what came back. The `git clone` and first `uv sync` were not re-run for
    this page.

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
which normally needs root, and the CLI and cockpit each fall back differently
when a default is left in place. Set the three paths explicitly and every
command agrees on where things are:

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

## Create the schemas

```console
$ uv run hfao migrate
✓ hot-tier schema initialised — backend=duckdb path=/…/.hfao/hfao.duckdb
✓ control plane schema initialised — dsn=sqlite:////…/.hfao/control.db
```

`migrate` is idempotent. Most commands also create the schema on first use, so
this step is mainly a check that the paths are writable.

## Put some traces in

The quickest way to see data is the built-in synthetic generator. It builds
OTel GenAI spans and pushes them through the same normalize → redact →
body-offload pipeline the OTLP endpoint uses, writing straight to DuckDB with
no server involved:

```console
$ uv run hfao ingest send --count 3 --vary --seed 7
ingested trace_id=02f5e1531f9458b10019ca889c432cb0
ingested trace_id=4403f73c34c400fa343dbd871900bf66
ingested trace_id=8d9bef7264a170f89ba76bd5aaba9629

$ uv run hfao query 3
                                hfao query — last 3 traces (demo)
╭───────────────────┬──────────────┬───────┬─────────┬────────┬─────────┬────────┬───────────────╮
│ trace_id          │ op           │ spans │ latency │ tokens │    cost │ status │ session       │
├───────────────────┼──────────────┼───────┼─────────┼────────┼─────────┼────────┼───────────────┤
│ 4403f73c34c400fa… │ invoke_agent │     1 │  273 ms │    513 │ $0.0512 │ error  │ conv-a8267a6e │
│ 8d9bef7264a170f8… │ chat         │     1 │ 1034 ms │    677 │ $0.0064 │   ok   │ conv-57099bbc │
│ 02f5e1531f9458b1… │ invoke_agent │     1 │ 1737 ms │    398 │ $0.0074 │   ok   │ conv-837f6cab │
╰───────────────────┴──────────────┴───────┴─────────┴────────┴─────────┴────────┴───────────────╯
```

Trace ids are random, so yours will differ. The cost column on these rows is a
random number the generator attaches. Real calls get a cost from a price file you
supply (see [Cost](cost.md)). `uv run hfao dashboard` renders a one-shot
summary of the same database, and `uv run hfao seed --count 25` adds a larger
batch.

## Send real spans over OTLP

To exercise the actual wire path you need the ingest app listening on `:4318`.

`python -m hfao.ingest.server` serves the OTLP/HTTP app under Granian,
reading the `HFAO_*` variables set above (`HFAO_INGEST_HOST` /
`HFAO_INGEST_PORT` default to `0.0.0.0:4318`). `hfao up` does not start it;
it is a separate process.

```console
$ uv run python -m hfao.ingest.server &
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

DuckDB allows one writing process per file, so **stop the ingest server before
running CLI commands against the same file**:

```console
$ kill %1
$ uv run hfao query 2
                                hfao query — last 2 traces (demo)
╭───────────────────┬──────────────┬───────┬─────────┬────────┬─────────┬────────┬───────────────╮
│ trace_id          │ op           │ spans │ latency │ tokens │    cost │ status │ session       │
├───────────────────┼──────────────┼───────┼─────────┼────────┼─────────┼────────┼───────────────┤
│ 5797abd8e48cdebc… │ hfao.session │     3 │    0 ms │      0 │ $0.0000 │   ok   │ sess-1        │
│ 4403f73c34c400fa… │ invoke_agent │     1 │  273 ms │    513 │ $0.0512 │ error  │ conv-a8267a6e │
╰───────────────────┴──────────────┴───────┴─────────┴────────┴─────────┴────────┴───────────────╯
```

What that trace stored, read back with `DuckDBBackend.get_trace` and
`get_scores` after stopping the server (columns: name, type, session, user,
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

## Open the cockpit

The cockpit module lives at `apps/cockpit/cockpit.py`, outside the installed
package, and the `hfao` console script does not put the working directory on
the import path. From the repository root:

```console
$ PYTHONPATH=. uv run hfao up --host 127.0.0.1
* Running on local URL:  http://127.0.0.1:7860
...
* Streamable HTTP URL: http://127.0.0.1:7860/gradio_api/mcp/
```

(Output abridged.)

Without `PYTHONPATH=.` the command exits with "the cockpit package
(apps.cockpit) is not importable from this environment"; run
`PYTHONPATH=. uv run hfao up` from the repository root. In the run above the page
answered HTTP 200 five seconds after launch.

`hfao up` starts **only the cockpit**. It does not start the OTLP endpoint on
`:4318` or the HFAO MCP server on `:4319`; those are separate processes
(`python -m hfao.ingest.server` above, and [MCP server](mcp.md)). The cockpit is open
until you create a user, and by default it also publishes its handlers —
including the ones that write — as Gradio MCP tools. It listens on `127.0.0.1`
unless you say otherwise, and refuses other addresses until
`hfao user add NAME --role owner` has created a user. Pass `--no-mcp-server`
unless you want that export. See [Cockpit](cockpit.md).

## Run a gated eval

`scripts/demo_seed_eval.py` creates a five-item dataset called `goldens` whose
expected output equals its input. With no `--runtime`, `hfao eval run` uses the
built-in echo runtime (output = input), so the gate passes without any model:

```console
$ uv run python scripts/demo_seed_eval.py
dataset 'goldens' ready: id=ds_74b47ec5112f4418b6318cef project=demo items=5

$ uv run hfao eval run goldens --evaluators exact_match,levenshtein_ratio --gate "exact_match>=0.9"
           Eval run
 er_9175bcc5567d4b3da27e7ded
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

`scripts/demo.sh` runs migrate → cockpit → `ingest send` → `query` → seed →
gated eval in a throwaway directory. It was not re-run for this page; the
individual steps above are the same commands.

## Next

- Instrument a real framework: [Framework integrations](integrations/index.md).
- Let an MCP client query the data: [MCP server](mcp.md).
- Every environment variable: [Configuration](reference/configuration.md).
- Every command and flag: [CLI reference](reference/cli.md).
