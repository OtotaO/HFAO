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

SPEC §12.3 uses `HfApiModel`. smolagents renamed it `InferenceClientModel` in
1.14 and removed the old name in 1.19, so `requirements.txt` pins
`smolagents>=1.14,<1.19`. On a newer smolagents, `app.py` exits with a message
that says this.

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
smolagents span was ingested. The spans `openinference-instrumentation-smolagents`
emits, and how HFAO normalizes them, are untested here.
