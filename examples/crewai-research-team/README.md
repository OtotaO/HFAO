# crewai-research-team

A two-agent CrewAI crew — a researcher gathers facts, a writer turns them into
one paragraph — traced by HFAO.

```bash
pip install -r examples/crewai-research-team/requirements.txt   # plus hfao from this repo
export OPENAI_API_KEY=sk-...
python examples/crewai-research-team/app.py "why do transformers use positional encodings?"
```

## Tier 2: generic path, no replay

CrewAI is a Tier 2 integration (SPEC §16 Q-12). HFAO ships no CrewAI-specific
code and no per-framework acceptance test for it:

- Spans come from the community `openinference-instrumentation-crewai`
  package and go through HFAO's generic OpenInference normalizer — the same
  path covered by the shared harness in
  `tests/acceptance/test_ac_12_tier2_harness.py`.
- **Counterfactual replay is not supported.** CrewAI has no
  resume-from-checkpoint API and HFAO registers no replay driver for it.
  `hfao.compute.causal.is_replay_supported("crewai")` returns `False`.
  Causal attribution on a CrewAI trace is limited to static dataflow and the
  judge; nothing is replay-verified.
- `hfao.init()` does not auto-detect the CrewAI instrumentor in this
  checkout, so `app.py` installs it explicitly on HFAO's tracer provider.
- The instrumentor only supports `crewai >= 1.10.1`. With crewai 1.6.1 it
  logged a warning and emitted no agent spans, so `requirements.txt` sets
  that floor.

## Where the spans go

`hfao.init()` exports OTLP/HTTP to `$HFAO_BASE_URL/v1/traces` (default
`http://localhost:4318`), with `Authorization: Bearer $HFAO_API_KEY` when that
is set. If nothing is listening the example still runs; the OpenTelemetry
exporter logs export errors.

In this checkout, `python -m hfao.ingest.server` started but answered every
request, `/health` and `POST /v1/traces` included, with HTTP 500
(`TypeError: granian_app() takes 0 positional arguments but 3 were given`), so
it could not be used as the receiver for the checks below.

## Verified

- No CrewAI installed: exits 1 with `error: No module named 'crewai'.`
- CrewAI installed, no key: exits 1 with `error: OPENAI_API_KEY is not set.`
- Wiring check with crewai 1.15.51 and
  openinference-instrumentation-crewai 1.1.31, against a local stub that
  returns a canned chat completion and a local OTLP receiver built from
  `hfao.ingest.server.create_app`: the crew ran to completion, and HFAO
  stored one trace with the `hfao.session` span, the crew `kickoff` span and
  one `AGENT` observation each for the researcher and the writer.

## Not verified

**No real LLM call was made** (no API key). The stub check exercises the
tracing and ingest wiring only; it says nothing about answer quality, token
usage or cost fields. LLM-call spans were not observed in the stub run: CrewAI
makes those calls through its own LLM client, which this example does not
instrument.
