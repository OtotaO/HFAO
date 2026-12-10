# multi-framework-a2a — causal attribution across three agent frameworks

Three agents cooperate on one A2A task, the task fails, and HFAO ranks
**hypotheses** about which step was decisive. Runs offline, with no API keys
and no framework packages.

```bash
uv run python examples/multi-framework-a2a/app.py
```

Data goes to `$HFAO_DEMO_HOME` (default: a fresh temp directory).

## The scenario

A user asks for a brief on *FY2024* revenue.

| Agent | Span shape | What it does |
| :-- | :-- | :-- |
| Planner | LangGraph | Turns the request into a search query. Its system prompt carries a stale line: "the latest closed fiscal year on file is FY2023". |
| Researcher | CrewAI | Calls `search_filings` with that query, retrieves the matching filing. |
| Writer | OpenAI Agents SDK | Writes the brief from the retrieved passage, then runs a `fact_check` tool, which fails. |

The error surfaces at the writer's `fact_check`. The defect is two agents
upstream, in the planner's prompt.

## What you get

Trimmed output from a real run (`trace_id` and the temp path vary):

```text
outcome   : FAILED - fact check failed: the brief presents a FY2023 figure as FY2024
ingest    : 9 spans accepted over OTLP/HTTP; 9 observations stored in DuckDB

-- Causal pipeline --
stage 1 static edges        : 13
stage 3 judge hypotheses    : 1 (judge=deterministic-judge, offline stand-in for an LLM judge)
stage 2 replay candidates   : 5 ranked, 1 flipped the failure
  replay: openai_agents.generation re-run from its recorded run state -> still fails (...)
  replay: langgraph.node.plan re-run without the stale context line -> ok: Acme Robotics reported total revenue of $57.3 million for fiscal year FY2024.
causal edges persisted      : 15

-- Ranked hypotheses (decision support, not verdicts) --
1. confidence=0.97  DECISIVE_ERROR  (hypothesis, replay-verified)
     where    : langgraph.node.plan [langgraph]
2. confidence=0.85  TOOL_DEPENDENCY  (hypothesis, static dataflow)
     where    : langgraph.node.plan [langgraph] -> crewai.tool.search_filings [crewai]
...
7. confidence=0.60  DECISIVE_ERROR  (hypothesis, judge only, unverified)
     where    : openai_agents.function.fact_check [openai_agents]
```

The judge alone points at the step that raised the error (the symptom).
Static dataflow links the planner's output to the search tool's arguments, and
the retrieval to the generation. Replay is what separates the candidates:
re-running the writer from its recorded state still fails; re-running the
planner node without the stale line makes the task pass.

Every entry is a hypothesis with a confidence, a method and evidence
(SPEC §8.1, Appendix C rule 2). None of them is a verdict.

## What is real and what is a stand-in

Real — HFAO code paths, exercised on every run:

- `hfao.init()` / `hfao.session()` on an OpenTelemetry SDK `TracerProvider`.
- OTLP protobuf POSTed to HFAO's ingest ASGI app (`/v1/traces`), then
  normalize → redact → body-offload → buffer → `IngestWriter` → DuckDB.
- `hfao.compute.causal.attribute_failure`: Stage 1 static, Stage 3 judge,
  Stage 2 counterfactual replay; `CausalEdge` rows persisted and read back.
- `LangGraphReplayDriver` and `OpenAIAgentsReplayDriver`, registered via their
  `install_replay_driver` hooks. Each replay re-executes the agents.

Stand-ins — say so before you show this to anyone:

- **The agents are not LangGraph, CrewAI or the OpenAI Agents SDK.** They are
  deterministic Python functions that emit the OpenInference span shapes
  those frameworks' instrumentors emit, tagged with matching `framework`
  metadata. No framework package is imported.
- **The replay targets are stand-ins too.** HFAO's driver classes are real,
  but they resume a stand-in graph and a JSON run state, not a LangGraph
  checkpointer or an Agents SDK `RunState`. The driver's evidence string says
  "LangGraph checkpointer resume" because that is what the driver class
  always writes.
- **The judge is `DeterministicJudge`**, HFAO's no-network judge. It picks the
  latest error-status candidate. An LLM judge was not run.
- The OTLP request goes through Starlette's in-process `TestClient`, not a
  socket.
- The CrewAI-shaped spans show `replay_supported=True` on some edges because
  Stage 1 sets that flag per trace (true when any span comes from a
  replay-capable framework). No CrewAI span is ever replayed.

## Verified

- Ran `uv run python examples/multi-framework-a2a/app.py`: exit 0, output as
  above, identical across runs apart from `trace_id` and the temp path.
- `tests/acceptance/test_examples.py::test_multi_framework_a2a_runs_offline_end_to_end`
  runs it in a subprocess with model API keys stripped and checks the DuckDB
  file it leaves behind.

Not verified: behaviour with the real frameworks or a real LLM judge.
