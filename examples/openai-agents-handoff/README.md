# openai-agents-handoff

A triage agent that hands the conversation to a Billing or Support specialist,
on the OpenAI Agents SDK, traced by HFAO.

```bash
pip install -r examples/openai-agents-handoff/requirements.txt   # plus hfao from this repo
export OPENAI_API_KEY=sk-...
python examples/openai-agents-handoff/app.py "I was charged twice for my subscription."
```

Per SPEC §12.2 the wiring is `hfao.init()` plus
`agents.set_trace_processors([HFAOTracingProcessor()])`. The processor
re-emits the SDK's own span tree (agent, turn, response, handoff, guardrail,
function) as OTel spans with OpenInference kinds.

## Where the spans go

`hfao.init()` exports OTLP/HTTP to `$HFAO_BASE_URL/v1/traces` (default
`http://localhost:4318`), with `Authorization: Bearer $HFAO_API_KEY` when that
is set. If nothing is listening the example still runs; the OpenTelemetry
exporter logs export errors.

To receive the spans, start HFAO in another terminal, from the repository root:

```bash
HFAO_PROJECT=openai-agents-handoff PYTHONPATH=. uv run hfao up
```

## Verified

- No SDK installed: exits 1 with `error: No module named 'agents'.`
- SDK installed, no key: exits 1 with `error: OPENAI_API_KEY is not set.`
- Wiring check with openai-agents 0.27.0, against a local stub of the
  Responses API (first call returns a `transfer_to_billing` function call,
  second a canned message) and a local OTLP receiver built from
  `hfao.ingest.server.create_app`: the run finished with
  `answered by: Billing`, and HFAO stored one trace of 9 observations —
  `hfao.session`, the workflow span, `AGENT` Triage, `AGENT` handoff (target `Billing`),
  `AGENT` Billing, two turn spans and two `GENERATION` spans.

## Not verified

- **No real OpenAI call was made** (no API key). The stub check exercises the
  tracing and ingest wiring only.
- Counterfactual replay for this framework needs an
  `OpenAIAgentsReplayDriver` wired to your own resume function; this example
  does not register one.
