# Framework integrations

HFAO does not ship its own tracing format. Framework support means: an
OpenInference (or native OpenTelemetry) instrumentor emits spans, `hfao.init()`
points them at your HFAO endpoint, and the
[normalizer](../ingest.md#which-mapping-applies) maps them onto the canonical
model. A few frameworks get a small HFAO helper module on top.

!!! note "What was run"
    **No framework integration was executed for these docs.** The environment
    had none of the framework packages or OpenInference instrumentors
    installed and no model API keys. What was run: `hfao.init()` in that bare
    environment (below), the SDK's own spans end to end
    ([Getting started](../getting-started.md#send-real-spans-over-otlp)), and
    the offline example `examples/multi-framework-a2a/app.py`, which simulates
    three frameworks' span shapes without importing them. Everything else on
    this page is a description of the code.

## What `hfao.init()` does

1. Builds an OpenTelemetry `TracerProvider` with an OTLP/HTTP exporter
   pointed at `{HFAO_BASE_URL}/v1/traces`.
2. For each OpenInference instrumentor in its list that is **installed**,
   calls `.instrument()`. Missing packages are skipped silently.
3. Returns a context object whose `instrumentors` attribute names the ones it
   activated.

```python
import hfao

ctx = hfao.init(project="x", base_url="http://127.0.0.1:9")
print(ctx.instrumentors, ctx.mcp_patched)
```

```text
() True
```

The tuple is empty because no instrumentor package was installed. `True` means
that HFAO patched the `mcp` package to carry trace context: every MCP server
you call then receives your session id and project name
([details](../ingest.md#mcp-and-a2a-context)).

Check `instrumentors` in your own environment to see what was picked up. The
instrumentor packages are not dependencies of `hfao`; install the ones you
need.

`hfao.init()` looks for exactly these twelve modules:

| Instrumentor module | Covers |
| :-- | :-- |
| `openinference.instrumentation.openai` | OpenAI SDK |
| `openinference.instrumentation.anthropic` | Anthropic SDK |
| `openinference.instrumentation.mistralai` | Mistral SDK |
| `openinference.instrumentation.groq` | Groq SDK |
| `openinference.instrumentation.bedrock` | AWS Bedrock |
| `openinference.instrumentation.vertexai` | Vertex AI |
| `openinference.instrumentation.google_genai` | Google GenAI SDK |
| `openinference.instrumentation.langchain` | LangChain and LangGraph |
| `openinference.instrumentation.openai_agents` | OpenAI Agents SDK |
| `openinference.instrumentation.claude_agent_sdk` | Claude Agent SDK |
| `openinference.instrumentation.smolagents` | smolagents |
| `openinference.instrumentation.mcp` | MCP clients and servers |

## Tiers

SPEC §16 Q-12 splits the §12.2 framework matrix into two tiers.

### Tier 1

Covered by per-framework acceptance tests
(`tests/acceptance/test_ac_12_integrations.py`).

| Framework | Auto-instrumented by `init()` | HFAO helper | Replay driver |
| :-- | :-- | :-- | :-- |
| LangGraph / LangChain | yes (`langchain`) | `langgraph_extra.install()` copies the id given to `using_thread(...)` to `session.id` and `langgraph.thread_id` | `LangGraphReplayDriver` |
| OpenAI Agents SDK | yes (`openai_agents`) | `openai_agents_extra.install()` registers `HFAOTracingProcessor`; `using_run_state(...)` records the run state for replay | `OpenAIAgentsReplayDriver` |
| Claude Agent SDK | yes (`claude_agent_sdk`) | `claude_agent_extra.build_hooks()` returns hooks for `ClaudeAgentOptions` | `ClaudeAgentReplayDriver` |
| smolagents | yes (`smolagents`) | `transformers_agents_extra.using_code_action(...)` | none — replay unsupported |
| OpenAI, Anthropic, Mistral, Groq, Bedrock, Vertex AI, Google GenAI SDKs | yes | none needed | n/a |

The helpers live in `hfao.instrumentations`. Replay drivers are registered
explicitly with each module's `install_replay_driver(...)`; see
[Causal attribution](../causal/index.md#stage-2-counterfactual-replay).

Quickstarts:

- [LangGraph](../quickstarts/langgraph.md)
- [OpenAI Agents SDK](../quickstarts/openai-agents.md)
- [Claude Agent SDK](../quickstarts/claude-agent-sdk.md)
- [smolagents](../quickstarts/smolagents.md)
- [Dogfood: Claude Code telemetry](../DOGFOOD_CLAUDE_CODE.md)

!!! warning "The quickstarts were not executed"
    The four framework quickstarts predate this site and are included as
    written. Each needs its framework package, an instrumentor and a model
    API key, none of which were available, so their code and their "what
    lands in the observatory" sections are **unverified here**. Two things to
    correct for when following them:

    - They assume an OTLP endpoint is already listening on `:4318`. Start one
      as shown in
      [Getting started](../getting-started.md#send-real-spans-over-otlp).
    - The Claude Agent SDK and smolagents pages refer to a "replay button" in
      the cockpit. The cockpit has no replay button. Replay is a library
      feature that needs a registered driver.

### Tier 2

SPEC §16 Q-12: "documented integration point + test harness only, not v1 AC".
`hfao.init()` does **not** auto-instrument any of these, and HFAO has no helper
module for them. The integration point is the same for all: install the
framework's OpenInference instrumentor (or enable its native OpenTelemetry
output), call `hfao.init()` first so the global tracer provider exports to
HFAO, then call the instrumentor's `.instrument()` yourself.

| Framework | State in this repository |
| :-- | :-- |
| CrewAI | no auto-instrumentation; listed as replay-unsupported |
| AutoGen / AG2 | no auto-instrumentation; the `autogen_extra` module SPEC §12.2 names does not exist |
| LlamaIndex, Haystack, DSPy | no auto-instrumentation |
| LiteLLM | no auto-instrumentation |
| Pydantic AI | native OpenTelemetry; no HFAO shim |
| Google ADK | `instrumentations/adk_extra.py` is an empty file |
| AWS Strands | `instrumentations/strands_extra.py` is an empty file |
| MCP as instrumentation | auto-instrumented when `openinference-instrumentation-mcp` is installed; otherwise HFAO only propagates context in `_meta` and records no spans of its own |

SPEC §12.2 marks several Tier 2 rows "`hfao.init()` (auto)". That is not what
the code does; they are listed in
[Known limitations](../known-limitations.md#framework-coverage). None of the
Tier 2 paths was run.

The community-contribution path for Tier 2 integrations is described in
`CONTRIBUTING.md` at the repository root.

## Anything that speaks OTLP

A framework does not need to be on either list. If it can export OTLP/HTTP
with OTel GenAI or OpenInference attributes, point its exporter at
`http://<host>:4318/v1/traces` with protocol `http/protobuf` and set the
`hfao.project_id` resource attribute. The [mapping tables](../ingest.md) say
what will be recognised; spans with neither convention are stored as generic
`SPAN` observations.

## Replay support at a glance

| Framework key | `replay_supported` |
| :-- | :-- |
| `langgraph`, `openai-agents` / `openai_agents`, `claude-agent-sdk` / `claude_agent_sdk` | true |
| `crewai`, `smolagents`, `transformers_agents`, `autogen`, `ag2`, `dspy`, `llama_index`, `haystack`, `pydantic_ai`, `google_adk`, `aws_strands`, `litellm`, `mcp` | false |
| unknown or missing | false |

The key is read from an observation's `metadata["framework"]`
(or `openinference.framework` / `hfao.framework`), or from a span-name prefix
such as `langgraph.node`. Ingest fills in `framework` from the instrumentation
scope; what else replay needs is in
[Causal attribution](../causal/index.md#stage-2-counterfactual-replay).
