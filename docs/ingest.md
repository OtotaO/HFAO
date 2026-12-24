# Ingest & wire protocol

HFAO accepts OTLP and nothing else (SPEC §5, §7). A span goes through four
steps before it is stored:

1. **Parse** — `hfao.ingest.otlp_http.parse_traces` turns an OTLP export
   request into flat `Span` structs, with the resource attributes copied onto
   each span.
2. **Normalize** — `hfao.ingest.normalize.normalize` maps the span onto a
   canonical [`Observation`](concepts/data-model.md#observation).
3. **Redact** — `hfao.ingest.redact.Redactor` scrubs `input`, `output` and
   `status_message`.
4. **Offload** — `hfao.ingest.body_offload.BodyOffloader` moves oversized
   bodies to the body store.

The result is put on a buffer; a background writer drains the buffer into the
storage backend.

!!! note "What was run"
    The mapping examples on this page were executed. The OTLP/HTTP endpoint was
    exercised with the OpenTelemetry SDK's protobuf exporter and with a
    hand-written JSON request, served by uvicorn as described in
    [Getting started](getting-started.md#send-real-spans-over-otlp). The Redis
    buffer, the ClickHouse backend and Presidio were not run.

## Endpoints

`hfao.ingest.server.create_app` builds a Starlette app with three routes:

| Route | Body | Response |
| :-- | :-- | :-- |
| `POST /v1/traces` | OTLP `ExportTraceServiceRequest` | OTLP `ExportTraceServiceResponse` |
| `POST /v1/logs` | OTLP `ExportLogsServiceRequest` | OTLP `ExportLogsServiceResponse` |
| `GET /health` | — | `{"status": "ok"}` |

The export responses use the request's encoding: protobuf for a protobuf
request, JSON for a JSON request. A fully accepted JSON request gets `{}`
back. When spans (or `gen_ai.evaluation.result` log records) fail processing,
the others are still stored and the response sets
`partialSuccess.rejectedSpans` (`rejectedLogRecords` for logs) and
`errorMessage`.

Content types:

- `application/x-protobuf` (also `application/protobuf`, or no content type) —
  binary protobuf. This is what the OpenTelemetry SDK exporters send and the
  path that is tested end to end.
- `application/json` — OTLP/JSON. Hex `traceId`, `spanId` and
  `parentSpanId` are decoded as the OTLP/JSON encoding specifies, so the
  stored ids are the ids your exporter logged; unknown fields are ignored.
- Anything else → HTTP 400.

`Content-Encoding: gzip` is accepted and inflated; any other encoding gets
HTTP 415.

Other responses: 413 when the body (after gzip inflation) exceeds
`HFAO_INGEST_MAX_BODY_BYTES` (4 MiB by default), 400 for a body that does not
parse, and 429 with `Retry-After: 1` under
[backpressure](#buffering-batching-and-backpressure).

There is **no authentication** on these routes. The SDK sends
`Authorization: Bearer <HFAO_API_KEY>` when a key is configured, but the ingest
app does not read the header. Put it behind a network boundary or an
authenticating proxy.

OTLP/gRPC on `:4317` is not implemented: `hfao/ingest/otlp_grpc.py` is an empty
file.

### Logs

`/v1/logs` keeps only log records whose event name starts with `gen_ai.`; all
other records are dropped. Of those, only `gen_ai.evaluation.result` produces
data: it becomes a [`Score`](concepts/data-model.md#score). Message events
(`gen_ai.user.message` and friends) are parsed and then discarded — they are
not merged into the parent span's `input` / `output`.

## Which mapping applies

`normalize` picks one branch per span, in this order:

1. any attribute key starting with `openinference.` → [OpenInference](#openinference-mapping)
2. else any attribute key starting with `gen_ai.` → [OTel GenAI](#otel-genai-mapping)
3. else → generic: `type="SPAN"`, name and timing only

So a span carrying both conventions is read as OpenInference. One span always
produces exactly one observation.

```python
from datetime import datetime, timezone

from hfao.ingest.normalize import normalize
from hfao.ingest.redact import RedactionConfig, Redactor
from hfao.schema.otlp import Span

now = datetime.now(timezone.utc)

genai = Span(
    trace_id="a" * 32,
    span_id="b" * 16,
    name="chat gpt-4o-mini",
    start_time=now,
    end_time=now,
    attributes={
        "gen_ai.operation.name": "chat",
        "gen_ai.request.model": "gpt-4o-mini",
        "gen_ai.request.temperature": 0.2,
        "gen_ai.usage.input_tokens": 12,
        "gen_ai.usage.output_tokens": 30,
        "gen_ai.conversation.id": "conv-1",
    },
)
[o] = normalize(genai, default_project_id="demo")
print(o.type, o.name, o.model, o.usage.total_tokens, o.session_id, o.model_parameters)

openinference = Span(
    trace_id="c" * 32,
    span_id="d" * 16,
    name="search_docs",
    start_time=now,
    end_time=now,
    attributes={
        "openinference.span.kind": "TOOL",
        "tool.name": "search_docs",
        "tool.parameters": '{"q": "refund policy"}',
        "session.id": "sess-9",
        "user.id": "alice",
        "metadata": '{"tenant": "acme"}',
    },
)
[o] = normalize(openinference, default_project_id="demo")
print(o.type, o.name, o.tool_call_names, o.session_id, o.user_id, o.metadata)

plain = Span(trace_id="e" * 32, span_id="f" * 16, name="db.query", start_time=now)
[o] = normalize(plain, default_project_id="demo")
print(o.type, o.name, o.project_id)
```

```text
GENERATION chat gpt-4o-mini 42 conv-1 {'temperature': '0.2'}
TOOL search_docs ['search_docs'] sess-9 alice {'tenant': 'acme'}
SPAN db.query demo
```

## Fields common to every span

Read before the convention-specific mapping. "Resource" means the OTLP resource
attributes; where both are listed, the first non-empty value wins.

| Canonical field | Read from |
| :-- | :-- |
| `project_id` | resource `hfao.project_id` → span `hfao.project_id` → the server's `HFAO_PROJECT` |
| `trace_id`, `observation_id`, `parent_observation_id` | OTLP trace id, span id, parent span id (hex) |
| `environment` | `deployment.environment` (resource, then span) → `hfao.environment` → `"production"` |
| `release` | `service.version` (resource, then span) → `hfao.release` |
| `session_id` | `session.id` → `gen_ai.conversation.id` → `a2a.context_id` → `hfao.session_id` (each: span, then resource) |
| `user_id` | span `user.id` → span `enduser.id` → resource `user.id` |
| `tags` | `tag.tags` → `hfao.tags` (a string becomes a one-element list) |
| `metadata` | the `metadata` attribute (JSON object or map; values stringified), plus `a2a.task_id` and `a2a.agent_card_url` when present |
| `start_time`, `end_time`, `duration_ms` | span timestamps; duration is computed in milliseconds |
| `status`, `status_message` | OTLP status code (`OK` → `ok`, `ERROR` → `error`, otherwise `unset`) and message |

### Project resolution

`service.name` is not used. To route spans to a project, set the
`hfao.project_id` resource attribute — `hfao.init(project=...)` does this — or
run an ingest process whose `HFAO_PROJECT` is the project you want as the
default.

## OTel GenAI mapping

| OTel GenAI attribute | Canonical field |
| :-- | :-- |
| `gen_ai.operation.name` | `name`, and `type` per the table below. Falls back to the span name. |
| `gen_ai.response.model` → `gen_ai.request.model` | `model` (response wins) |
| `gen_ai.system` | `model_parameters["system"]` |
| `gen_ai.request.temperature`, `top_p`, `top_k`, `max_tokens`, `stop_sequences`, `presence_penalty`, `frequency_penalty` | `model_parameters[...]`, values stringified |
| `gen_ai.usage.input_tokens` | `usage.prompt_tokens` |
| `gen_ai.usage.output_tokens` | `usage.completion_tokens` |
| `gen_ai.usage.cache_read.input_tokens` | `usage.cache_read_tokens` |
| `gen_ai.usage.cache_creation.input_tokens` | `usage.cache_creation_tokens` |
| `gen_ai.usage.total_tokens` | `usage.total_tokens`; if absent, prompt + completion |
| `gen_ai.input.messages` | `input` (JSON string) |
| `gen_ai.output.messages` | `output` (JSON string) |
| `gen_ai.tool.name` (+ `gen_ai.tool.call.id`, `.arguments`, `.result`, `.error`) | one `ToolCall` in `tool_calls`; name also in `tool_call_names` |
| `gen_ai.agent.id` / `gen_ai.agent.name` | `agent_id` / `agent_role` |
| `gen_ai.handoff.target_agent.id` | `handoff_target_agent_id` |
| span event `gen_ai.evaluation.result` | a row in `scores` — see [Scores](#scores-from-evaluation-events) |

| `gen_ai.operation.name` | `type` |
| :-- | :-- |
| `create_agent`, `invoke_agent` | `AGENT` |
| `chat`, `text_completion`, `generate_content` | `GENERATION` |
| `embeddings` | `EMBEDDING` |
| `execute_tool` | `TOOL` |
| anything else | `SPAN` |

The `OTEL_SEMCONV_STABILITY_OPT_IN` variable that SPEC §5.2 mentions is not
read anywhere in the code; the attribute names above are accepted regardless.

## OpenInference mapping

| OpenInference attribute | Canonical field |
| :-- | :-- |
| `openinference.span.kind` | `type` per the table below |
| span name | `name` |
| `input.value` | `input` |
| `output.value` | `output` |
| `llm.input_messages.{i}.message.{role,content,tool_calls}` | `input`, rebuilt as a JSON list, when `input.value` is absent |
| `llm.output_messages.{i}.message.{role,content,tool_calls}` | `output`, same rule |
| `llm.model_name` | `model` |
| `llm.invocation_parameters` (JSON string or map) | `model_parameters` |
| `llm.token_count.prompt` / `.completion` / `.total` | `usage.prompt_tokens` / `completion_tokens` / `total_tokens` |
| `llm.token_count.prompt_cache.read` / `.write` | `usage.cache_read_tokens` / `cache_creation_tokens` |
| `tool.name` (+ `tool.call.id`, `tool.parameters`, `tool.result`, `tool.error`) | a `ToolCall` |
| `llm.output_messages.{i}.message.tool_calls.{j}.tool_call.{id,function.name,function.arguments}` | further `ToolCall`s |
| `agent.id` → `gen_ai.agent.id` | `agent_id` |
| `agent.name` → `gen_ai.agent.name` | `agent_role` |
| `openinference.handoff.target` | `handoff_target_agent_id` |
| `session.id`, `user.id`, `tag.tags`, `metadata` | see [common fields](#fields-common-to-every-span) |

| `openinference.span.kind` | `type` |
| :-- | :-- |
| `LLM` | `GENERATION` |
| `CHAIN` | `SPAN` |
| `RETRIEVER`, `RERANKER` | `RETRIEVAL` |
| `EMBEDDING` | `EMBEDDING` |
| `AGENT` | `AGENT` |
| `TOOL` | `TOOL` |
| `EVALUATOR` | `EVAL` |
| `GUARDRAIL` | `GUARDRAIL` |
| anything else | `SPAN` |

A message with `message.contents` parts instead of `message.content` keeps the
text parts, joined by newlines; image parts are dropped.

Not mapped: `input.mime_type` / `output.mime_type` are ignored, and a
`RERANKER` span is not distinguished from a `RETRIEVER` once stored (SPEC §16
Q-45, pending).

## Prompt fields

`hfao.prompt.name`, `hfao.prompt.version` and `hfao.prompt.label` (written by
`hfao.prompt()`) are read from the span's attributes, falling back to the
resource attributes, into `prompt_name`, `prompt_version` and `prompt_label`.
A version that is not an integer, or does not fit the column, is stored as
`None`. Token counts outside 0 to 2,147,483,647 are stored as 0, and
`duration_ms` is `None` when the two timestamps give a negative or longer
duration than that column holds; the timestamps themselves are kept.

## Fields the normalizer never sets

`cost`, `tool_definitions` and `level` are left at their defaults by all three
branches. In particular HFAO does **not** derive cost from token counts.
Observations written directly through a storage backend can carry these
fields.

## Scores from evaluation events

A span event (or a `/v1/logs` record) named `gen_ai.evaluation.result` becomes
a `Score` on that span:

| Event attribute | Score field |
| :-- | :-- |
| `gen_ai.evaluation.name` | `name` (default `"evaluation"`) |
| `gen_ai.evaluation.score.value` → `gen_ai.evaluation.score` | `value` if numeric, else `string_value` |
| `gen_ai.evaluation.score.label` | `string_value` |
| `gen_ai.evaluation.explanation` | `comment` |
| `hfao.score.source` | `source` when it is `ANNOTATION`, `LLM_JUDGE`, `HEURISTIC` or `EXTERNAL`; otherwise `LLM_JUDGE` |
| `hfao.score.judge_model` → `gen_ai.response.model` → `gen_ai.request.model` | `judge_model` |

## MCP and A2A context

- **A2A** — `a2a.context_id` becomes `session_id`; `a2a.task_id` and
  `a2a.agent_card_url` are copied into `metadata`. The static causal stage uses
  a shared `a2a.task_id` to infer handoffs between agents.
- **MCP `_meta`** — HFAO does not inject or extract W3C `traceparent` in MCP
  `_meta` itself. `hfao.init()` enables `openinference-instrumentation-mcp`
  when that package is installed and otherwise logs a note; the fallback patch
  described in SPEC §5.4 is a stub that returns `mcp_patched=False`.

## Redaction

`Redactor` runs on every observation before it reaches the buffer: `input`,
`output`, `status_message`, tool-call arguments, results and errors, and the
values of `metadata`, `model_parameters` and `tool_definitions`. Score comments
and string values are scanned too.

| Kind | Matches | On by default |
| :-- | :-- | :-- |
| `anthropic_key` | `sk-ant-api03-…` | yes |
| `openai_key` | `sk-…` / `sk-proj-…` (20+ characters) | yes |
| `aws_key` | `AKIA` + 16 characters | yes |
| `email` | e-mail addresses | yes |
| `ssn` | `ddd-dd-dddd` | yes |
| `cc` | 13–19 digit runs that pass a Luhn check | yes |
| `phone` | E.164 numbers starting with `+` | yes |
| `ip` | dotted IPv4 | **no** |

A match is replaced by `[REDACTED:{kind}]`, or by `sha256:` plus the first 12
hex characters of the digest when `hash_only=True`.

```python
redactor = Redactor()
print(redactor.redact_text("mail bob@example.com or call +14155551212, key AKIAABCDEFGHIJKLMNOP"))
print(Redactor(RedactionConfig(hash_only=True)).redact_text("mail bob@example.com"))
print(redactor.redact_text("server at 10.0.0.12"))
```

```text
mail [REDACTED:email] or call [REDACTED:phone], key [REDACTED:aws_key]
mail sha256:5ff860bf1190
server at 10.0.0.12
```

(These lines continue the script above; `Redactor` and `RedactionConfig` are
imported there.)

Things to know:

- Everything else (`user_id`, `tags`, `name`, `session_id`, ids) is stored as
  sent (SPEC §16 Q-46, pending).
- The ingest app always uses the default `RedactionConfig`. There is no
  per-project redaction setting, and `HFAO_REDACTION_PROFILE` is parsed but has
  no effect. To change the kinds, pass your own `Redactor` to `create_app`.
- `use_presidio=True` adds a Microsoft Presidio pass when the `presidio` extra
  is installed, and falls back to regex-only with a logged warning when it is
  not. That path was not run for these docs.

## Buffering, batching and backpressure

`make_buffer(redis_url)` returns a `MemoryBuffer` when `HFAO_REDIS_URL` is
unset and a `RedisBuffer` (Redis Streams, stream `hfao:ingest`, consumer group
`hfao-writers`) when it is set.

`IngestWriter` is a daemon thread that:

- waits up to **2 seconds** for a batch, then drains whatever is queued, up to
  **10,000 observations** per flush;
- writes events and scores to the backend, retrying after **0.1 s, 0.5 s and
  2 s** on failure;
- after the last retry, dead-letters the whole batch: msgpack files under
  `dead-letter/` next to the DuckDB file for `MemoryBuffer`, or the Redis stream
  `hfao:dlq` for `RedisBuffer`. Nothing reads them back yet (SPEC §16 Q-44,
  pending).

`/v1/traces` and `/v1/logs` return **HTTP 429 with `Retry-After: 1`** when the
buffer is at least 80% full. There is no Prometheus counter for backpressure;
the 429 is the only signal.

With the in-memory buffer a batch that has been accepted (HTTP 200) but not yet
flushed is lost if the process dies. With `RedisBuffer` a drained batch is
acknowledged only after it has been written or dead-lettered; if the writer
dies first, the entries stay pending and another writer reclaims them after
they have been idle for 5 minutes. Delivery is at-least-once, and a re-written
event is deduplicated by `event_version`. Spans therefore become visible to readers
up to about two seconds after they are accepted.

## Running the endpoint

`python -m hfao.ingest.server` boots Granian on `HFAO_INGEST_HOST` /
`HFAO_INGEST_PORT` (default `0.0.0.0:4318`) and builds the backend, buffer and
writer inside its worker process. It runs as a process of its own; `hfao up`
does not start it ([Known limitations](known-limitations.md#ingest-server-is-a-separate-process)).
See [Getting started](getting-started.md#send-real-spans-over-otlp) for a
walkthrough.
