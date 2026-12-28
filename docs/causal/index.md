# Causal attribution

When a multi-agent trace fails, HFAO can propose *which step* most plausibly
caused the failure (SPEC §8.1). The output is a list of
[`CausalEdge`](../concepts/data-model.md#causaledge) rows.

!!! warning "Hypotheses, not verdicts"
    An edge is a ranked guess with its evidence attached. An edge whose
    `method` is `LLM_JUDGE` is a **hypothesis**: one model's reading of a trace
    summary. It is never a confirmed cause. Only `COUNTERFACTUAL_REPLAY` edges
    come from an experiment — re-running the agent and seeing the failure go
    away — and those exist only where a replay driver has been registered.
    Every edge carries `confidence`, `method`, `replay_supported` and
    `evidence` so you can weigh it yourself.

!!! note "What was run"
    The example below was executed offline with `DeterministicJudge`. The
    Anthropic, OpenAI and Hugging Face judges were **not** run against the real
    services (no API keys). The tests run the Anthropic and OpenAI SDKs against a
    local stand-in. No real replay driver was run (they need the framework packages
    and model access).

## Running the pipeline

Attribution runs in three ways:

- [automatically](#automatic-attribution) on recent failing traces;
- from the [button](../cockpit.md#re-running-causal-attribution) in the cockpit's
  Trace detail, on any trace;
- from Python, with `attribute_failure`, as below.

The MCP tool `get_causal_attribution` only *reads* stored edges.

### Automatic attribution

The [background workers](../storage.md#background-workers) look for failing
traces every 60 seconds, in every project. They take a trace that

- has a span with status `error`, or a `success` score below 0.5;
- started in the last 24 hours;
- has no causal edges yet;
- has received nothing new for 60 seconds. If a parent span is still missing,
  they wait up to 10 minutes for it.

So edges appear one to two minutes after a trace ends. At most 10 traces a
minute are done, over all projects. A failure that is not reached within 24
hours is left alone; use the button.

!!! warning "It can call a paid model"
    If a [judge](#judges) is usable, these traces are sent to it, with at most
    `HFAO_AUTO_JUDGE_DAILY_LIMIT` requests per UTC day (default 200) over all
    projects. `0` turns automatic judging off. Failed requests and the SDK's own
    retries count. The cockpit's button and calls from Python are not limited.

    `hfao up` and `hfao worker` name the judge and the limit in their start-up log,
    or what is missing:

    ```text
    background workers ready: cost rollup, monitors, anomaly, retention, causal attribution (judge: none usable, static edges only: ANTHROPIC_API_KEY is not set; OPENAI_API_KEY is not set; no HF Inference Provider judge model configured)
    ```

Past the limit, a trace still gets Stage 1 and Stage 2, and the log says so once a
day. It is **not** judged the next day; use the button. The count is kept in memory
by each process, so a restart sets it back to 0.

Traces that yield no edges are remembered in memory only, so after a restart
those of the last 24 hours are tried, and possibly billed, once more. A judge
call that fails is not repeated automatically.

### From Python

```python
from datetime import datetime, timedelta, timezone

from hfao.compute.causal import DeterministicJudge, attribute_failure
from hfao.config import HFAOConfig
from hfao.schema.events import Observation, ToolCall
from hfao.storage.duckdb_backend import DuckDBBackend

t0 = datetime.now(timezone.utc)
retrieved = "Filing FY2023: revenue was 4.1B USD, up 6% year over year."


def obs(i: int, **kw: object) -> Observation:
    return Observation(
        project_id="demo",
        trace_id="trace-1",
        observation_id=f"o{i}",
        start_time=t0 + timedelta(seconds=i),
        end_time=t0 + timedelta(seconds=i + 1),
        ingested_at=t0,
        **kw,
    )


backend = DuckDBBackend(":memory:")
backend.init_schema()
backend.write_events(
    [
        obs(0, name="run", type="AGENT", metadata={"framework": "crewai"}),
        obs(1, name="search", type="RETRIEVAL", parent_observation_id="o0", output=retrieved),
        obs(2, name="draft", type="GENERATION", parent_observation_id="o0",
            input=f"Write a brief from: {retrieved}", output="FY2024 revenue was 4.1B USD."),
        obs(3, name="fact_check", type="TOOL", parent_observation_id="o0", status="error",
            status_message="claimed fiscal year does not match the source",
            tool_calls=[ToolCall(id="c1", name="fact_check", arguments="{}")]),
    ]
)

result = attribute_failure(
    backend,
    project_id="demo",
    trace_id="trace-1",
    config=HFAOConfig(),
    judge=DeterministicJudge(),
)
print(f"static={result.static_edge_count} judge={result.judge_edge_count} "
      f"replay_flipped={result.stage2_flipped} skipped_judge={result.skipped_judge}")
for e in sorted(result.edges, key=lambda e: e.confidence, reverse=True):
    print(f"{e.confidence:.2f} {e.method:<10} {e.edge_type:<19} "
          f"{e.source_observation_id}->{e.target_observation_id} "
          f"replay_supported={e.replay_supported} | {e.evidence}")
```

```text
static=4 judge=1 replay_flipped=0 skipped_judge=False
0.80 STATIC     DATAFLOW            o1->o2 replay_supported=False | RETRIEVAL output appears in the next GENERATION's input — likely RAG conditioning; GENERATION input contains a sibling observation's output verbatim
0.60 LLM_JUDGE  DECISIVE_ERROR      o3->o3 replay_supported=False | claimed fiscal year does not match the source
0.30 STATIC     DATAFLOW            o0->o1 replay_supported=False | parent/child span relation from OTLP span graph
0.30 STATIC     DATAFLOW            o0->o2 replay_supported=False | parent/child span relation from OTLP span graph
0.30 STATIC     DATAFLOW            o0->o3 replay_supported=False | parent/child span relation from OTLP span graph
```

Read that output carefully. The judge edge points at the step that *reported*
the error (`o3`), which here is the fact-checker doing its job; the static
edges are what show the draft was conditioned on the retrieved text. Neither
says "the draft step hallucinated the year". That is the level of evidence the
pipeline gives you: structure and a ranked guess.

`attribute_failure` arguments:

| Argument | Meaning |
| :-- | :-- |
| `judge` | A judge object. When omitted, one is chosen from `HFAO_JUDGE_PROVIDER` / `HFAO_JUDGE_MODEL` and the installed SDKs ([Judges](#judges)); with none usable, Stage 3 is skipped. |
| `persist` | `True` (default) stores the edges, replacing those of an earlier run ([Reading edges](#reading-edges)). |
| `force` | Run even when the trace has no failure signal. |

Without `force`, the pipeline runs when some observation has
`status == "error"` or a stored score named `success` is below 0.5
(SPEC §8.1).

## Stage 1 — static dataflow

`stage1_static` is deterministic and needs no model. It emits:

| Rule | `edge_type` | Confidence |
| :-- | :-- | :-- |
| Parent → child span | `DATAFLOW` | 0.30 |
| `handoff_target_agent_id` is set | `HANDOFF` | 0.95 |
| Handoff inferred from shared A2A task metadata | `HANDOFF` | 0.75 |
| A tool call's arguments contain ≥ 32 characters of an earlier observation's output | `TOOL_DEPENDENCY` | 0.85 |
| A `GENERATION`'s input contains ≥ 32 characters of an earlier sibling's output | `PROMPT_CONDITIONING` | 0.70 |
| A `RETRIEVAL`'s output appears in the next `GENERATION`'s input | `DATAFLOW` | 0.80 |

When several rules link the same two observations, one `STATIC` edge is
returned: the type with the highest confidence, with the evidence of all the
rules joined by "; ". The `o1->o2` edge above is such a case.

[Offloaded bodies](../storage.md#body-offload) are read back first, up to 1 MiB per
trace. Evidence after a cut is missed, and a body that cannot be read is skipped.

Matching is by exact substring (`MIN_LEN = 32`) and looks back at most 50
observations (`MAX_LOOKBACK_SPANS`). The optional embedding-similarity match
that SPEC §8.1 mentions (`MIN_SIM`) is not implemented, so paraphrased content
is not linked. The confidences are fixed constants chosen per rule, not
calibrated probabilities.

## Stage 3 — LLM judge

`stage3_judge` picks up to five candidate observations (targets of the
strongest static edges, then error observations), sends the judge a compact
JSON summary of the steps that lead to them — ids, parents, agents, types, names,
statuses, models, durations, and at most 500 characters of each status message,
input, output and tool-call argument — and turns each returned hypothesis into an edge with:

- `method="LLM_JUDGE"`, `edge_type="DECISIVE_ERROR"`;
- `source_observation_id == target_observation_id` (the blamed step);
- the judge's one-sentence reason as `evidence`, its confidence clamped to
  `[0, 1]`, and `judge_model` set.

A hypothesis naming an observation id that is not in the trace is dropped.

### Judges

| Class | Calls | Credentials |
| :-- | :-- | :-- |
| `AnthropicJudge` | `anthropic.Anthropic().messages.create` | the Anthropic SDK's own environment variable |
| `OpenAIJudge` | `openai.OpenAI().chat.completions.create` | the OpenAI SDK's own environment variable |
| `HFJudge` | `huggingface_hub.InferenceClient().chat_completion` | the Hugging Face token the hub client finds |
| `DeterministicJudge` | nothing — picks the latest error candidate, confidence 0.6 | none |

`HFAO_API_KEY` is not a model credential. The Anthropic and OpenAI SDKs come with
the extra `hfao[judge]` (`uv sync --extra judge`). The container images include
them, the base install does not.

!!! warning "Using the OpenAI judge? Set a model before 2027-01-14"
    `gpt-4o-mini`, the default OpenAI judge, is listed by OpenAI's SDK as shutting
    down on that date. Its successor is an [open question](../known-limitations.md#open-spec-16-questions).
    Set both `HFAO_JUDGE_PROVIDER=openai` and `HFAO_JUDGE_MODEL` to another
    model; without the provider, the model does not reach the OpenAI judge.

!!! warning "Check `skipped_judge`"
    HFAO tries the configured provider (`HFAO_JUDGE_PROVIDER`), then
    Anthropic, OpenAI and Hugging Face, and takes a provider only when its SDK
    is importable and its credential is present (`ANTHROPIC_API_KEY`,
    `OPENAI_API_KEY`, or a Hugging Face token). `HFAO_JUDGE_MODEL` goes to the
    configured provider; an Anthropic or OpenAI fallback uses its own default
    (`claude-haiku-4-5`, `gpt-4o-mini`). Hugging Face has no default model: it
    is used only when `HFAO_JUDGE_MODEL` is set to something other than
    `claude-haiku-4-5`, and then receives that model id, even one meant for
    another provider.

    With no usable provider, Stage 3 is skipped: the static edges are still
    stored, the result has `skipped_judge=True`, and "no judge provider is
    available" is logged with what each one lacks. The same flag is set when a
    judge call fails, or the model refuses or is cut off before its answer is complete.
    Hypotheses from an earlier run are then kept.

    `select_judge`, for callers that want a judge object in any case, returns
    the configured provider's judge when none is usable. That one fails on
    first use. With no SDK installed and no credentials set:

    ```python
    from hfao.compute.causal import select_judge
    from hfao.config import HFAOConfig

    judge = select_judge(HFAOConfig())
    print(type(judge).__name__, judge.model)
    try:
        judge.attribute([], [])
    except Exception as exc:
        print(type(exc).__name__, exc)
    ```

    ```text
    AnthropicJudge claude-haiku-4-5
    ImportError judge SDK 'anthropic' is not installed; run pip install 'hfao[judge]'
    ```

## Stage 2 — counterfactual replay

Stage 2 runs after Stage 1 and before Stage 3 (SPEC §8.1); its verified edges
are passed to Stage 3 as hints. For each of the top five hinted
observations whose framework is replay-capable **and** has a registered
driver, it asks the driver to re-run the agent from that point with a
perturbed input. If the failure flips to success it adds an edge with
`method="COUNTERFACTUAL_REPLAY"`, `edge_type="DECISIVE_ERROR"` and confidence
0.97. A driver error or a non-flip adds nothing; Stage 3's hypothesis stands.

| Framework key (from `metadata["framework"]`) | Driver module |
| :-- | :-- |
| `langgraph` | `hfao.instrumentations.langgraph_extra` |
| `openai-agents` / `openai_agents` | `hfao.instrumentations.openai_agents_extra` |
| `claude-agent-sdk` / `claude_agent_sdk` | `hfao.instrumentations.claude_agent_extra` |

Drivers are **not** registered by `hfao.init()`. Each module exposes
`install_replay_driver(...)`, which you call with whatever the framework needs
to resume (for LangGraph, a factory that returns your compiled graph). With no
driver registered — the default — Stage 2 evaluates nothing, as in the example
above (`replay_flipped=0`).

Ingest sets `metadata["framework"]` from the instrumentation scope of the span,
unless the span names a framework itself. The key a driver resumes from must be
sent by your application:

| Framework | Resume key in `metadata` | Sent by |
| :-- | :-- | :-- |
| LangGraph | `langgraph.thread_id` | `langgraph_extra.install()` and `using_thread(...)`. LangChain spans count as `langgraph` only when they carry it. |
| OpenAI Agents SDK | `openai_agents.run_state` | `openai_agents_extra.using_run_state(...)`; opt-in, because the state can hold user content |
| Claude Agent SDK | `claude_agent_sdk.session_id` | `claude_agent_extra.build_hooks()`, on the span that is current when a hook fires |

[Redaction](../ingest.md#redaction) applies to these values. A thread or
session id that redaction would change, such as a phone number, is dropped, and
that trace cannot be replayed; use opaque ids.

No real driver was executed for these docs; the acceptance tests exercise
Stage 2 with `DeterministicReplayDriver`, an in-process stub.

### `replay_supported`

The flag on each edge says whether the observation's framework is in the
replay-capable list above. It is derived from `metadata["framework"]`
(or `openinference.framework` / `hfao.framework`), falling back to a span-name
prefix such as `langgraph.node`. With no framework information the flag is
`False`. A `True` flag means replay is possible in principle, not that it was
attempted.

## Reading edges

- Through MCP: [`get_causal_attribution`](../reference/mcp-tools.md) returns
  the stored edges as `hypotheses` with a fixed disclaimer.
- In the cockpit: the Trace detail tab has a "Causal edges" table (source,
  target, edge type, confidence, method, replay supported). That table does
  not show `evidence` and does not itself label `LLM_JUDGE` rows as
  hypotheses, so apply the rule above when reading it. The Ask HFAO tab's
  `trace <id>` answer lists the top five as "Causal hypotheses (not verdicts —
  weigh by confidence)".
- In code: `backend.get_causal_edges(project_id, trace_id)`.

Edges are stored under `(project_id, trace_id, source_observation_id,
target_observation_id, method)` (SPEC §4.2). What `attribute_failure` returns is
what is stored.

Running it again on a trace replaces the stored edges of the stages that ran. A
skipped judge keeps the earlier `LLM_JUDGE` edges. A candidate whose replay did
not complete keeps its earlier `COUNTERFACTUAL_REPLAY` edge. On ClickHouse the
replacement is a delete followed by an insert, so a reader can briefly see none.

## Using your own judge model

See [Fine-tuning a judge](finetune.md).
