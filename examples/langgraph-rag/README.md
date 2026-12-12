# langgraph-rag

A two-node LangGraph RAG graph — retrieve, then generate — traced by HFAO,
with the LangGraph `thread_id` mapped onto HFAO's `session_id`.

```bash
pip install -r examples/langgraph-rag/requirements.txt   # plus hfao from this repo
export OPENAI_API_KEY=sk-...
python examples/langgraph-rag/app.py "How long does HFAO keep raw events?"
```

The retriever is a keyword scorer over four passages hard-coded in `app.py`,
so only the generate node needs a key. It is a toy: it ranks by shared words
and returns the top two. Set `OPENAI_MODEL` to change the chat model (default
`gpt-4o-mini`).

Per SPEC §12.2 the wiring is `hfao.init()` (which auto-detects
`openinference-instrumentation-langchain`) plus `langgraph_extra.install()`
and `langgraph_extra.using_thread(thread_id)`.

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

- No LangGraph installed: exits 1 with
  `error: No module named 'langchain_core'.`
- LangGraph installed, no key: exits 1 with `error: OPENAI_API_KEY is not set.`
- Wiring check with langgraph 1.3.0, langchain-openai 1.8.8 and
  openinference-instrumentation-langchain 0.1.91, against a local stub that
  returns a canned chat completion and a local OTLP receiver built from
  `hfao.ingest.server.create_app`: the graph ran, and HFAO stored one trace of
  5 observations — `LangGraph`, `retrieve`, `RETRIEVAL` KeywordRetriever,
  `generate`, `GENERATION` ChatOpenAI — every one with
  `session_id = thread-rag-demo`.

## Not verified

- **No real OpenAI call was made** (no API key), so the answer text has never
  been produced by a model. The stub check exercises tracing and ingest only.
- Counterfactual replay needs a `LangGraphReplayDriver` wired with a
  `graph_factory`; this example does not register one, and replay against the
  real `InMemorySaver` checkpointer was not tried.
