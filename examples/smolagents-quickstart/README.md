# smolagents-quickstart

The SPEC §12.3 quickstart: a smolagents `CodeAgent` on `HfApiModel`, traced
with one `hfao.init()` call.

```bash
pip install -r examples/smolagents-quickstart/requirements.txt   # plus hfao from this repo
export HF_TOKEN=hf_...          # or: huggingface-cli login
python examples/smolagents-quickstart/app.py
```

Needs a Hugging Face token: `HfApiModel` calls the HF Inference API. smolagents
has no resume API, so HFAO treats these traces as replay-unsupported
(SPEC §12.2).

## Version pin

This example uses `HfApiModel`. smolagents renamed it `InferenceClientModel` in
1.14 and removed the old name in 1.19, so `requirements.txt` pins
`smolagents>=1.14,<1.19`. On a newer smolagents, `app.py` exits with a message
that says this.

## Where the spans go

`hfao.init()` exports OTLP/HTTP to `$HFAO_BASE_URL/v1/traces` (default
`http://localhost:4318`), with `Authorization: Bearer $HFAO_API_KEY` when that
is set. If nothing is listening the example still runs; the OpenTelemetry
exporter logs export errors.

To receive the spans, start `python -m hfao.ingest.server` in another terminal
(set `HFAO_DUCKDB_PATH` to a file you can write to).

## Verified

- No smolagents installed: exits 1 with `error: smolagents is not installed.`
- smolagents 1.26.0 installed: exits 1 with
  `error: this smolagents release has no HfApiModel`.
- smolagents 1.18.0 installed, no token: exits 1 with
  `error: no Hugging Face token found.`
- smolagents 1.18.0: `CodeAgent(model=HfApiModel(token=...), tools=[])`
  constructs (with smolagents' own deprecation warning for `HfApiModel`).

## Not verified

**The agent was never run.** No HF token was available and huggingface.co was
not reachable from the build environment, so no model call was made and no
smolagents span from a real model was ingested.

With the pinned smolagents 1.18.0 and a stub model, the current
`openinference-instrumentation-smolagents` (0.1.57) fails to load, and
`hfao.init()` logs that it was skipped. The run is still traced, but only as
session and step spans: no model or tool calls. SPEC §12.3 has since
moved to `InferenceClientModel` (§16 Q-38); this example has not.
