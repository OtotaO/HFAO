# smolagents-quickstart

The SPEC §12.3 quickstart: a smolagents `CodeAgent` on `InferenceClientModel`,
traced with one `hfao.init()` call.

```bash
pip install -r examples/smolagents-quickstart/requirements.txt   # plus hfao from this repo
export HF_TOKEN=hf_...          # or: hf auth login
python examples/smolagents-quickstart/app.py
```

Needs a Hugging Face token: `InferenceClientModel` calls the HF Inference API.
smolagents has no resume API, so HFAO treats these traces as replay-unsupported
(SPEC §12.2).

`requirements.txt` asks for smolagents 1.24 or later, the oldest release that
`openinference-instrumentation-smolagents` 0.1.57 supports.

## Where the spans go

`hfao.init()` exports OTLP/HTTP to `$HFAO_BASE_URL/v1/traces` (default
`http://localhost:4318`), with `Authorization: Bearer $HFAO_API_KEY` when that
is set. If nothing is listening the example still runs; the OpenTelemetry
exporter logs export errors.

To receive the spans, start HFAO in another terminal, from the repository root:

```bash
HFAO_PROJECT=smol-demo PYTHONPATH=. uv run hfao up
```

## Verified

With smolagents 1.26.2 and `openinference-instrumentation-smolagents` 0.1.57 on
Python 3.13:

- No token: exits 1 with `error: no Hugging Face token found.`
- With the model's HTTP call replaced by a stub, `app.py` prints `Paris`, and
  `hfao up` stored one trace: the session span, `CodeAgent.run` (AGENT),
  `Step 1` (SPAN), `InferenceClientModel.generate` (GENERATION, with model and
  token counts) and `FinalAnswerTool` (TOOL), all with user `alice`.

Without smolagents it exits 1 with `error: smolagents is not installed.`

## Not verified

No real model was called: there was no HF token, and huggingface.co was not
reachable.
