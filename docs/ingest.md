# Ingest & wire protocol

HFAO accepts OTLP and nothing else (SPEC §5, §7). A span goes through four
steps before it is stored:

1. **Parse** — `hfao.ingest.otlp_http.parse_traces` turns an OTLP export
   request into flat `Span` structs, with the resource attributes copied onto
   each span.
2. **Normalize** — `hfao.ingest.normalize.normalize` maps the span onto a
   canonical [`Observation`](concepts/data-model.md#observation).
3. **Redact** — `hfao.ingest.redact.Redactor` scrubs the
   [free-text fields](#redaction).
4. **Offload** — `hfao.ingest.body_offload.BodyOffloader` moves oversized
   bodies to the body store.

The result is put on a buffer; a background writer drains the buffer into the
storage backend.

!!! note "What was run"
    The mapping examples on this page were executed. The OTLP/HTTP endpoint was
    exercised with the OpenTelemetry SDK's protobuf exporter and with a
    hand-written JSON request, against the servers described in
    [Getting started](getting-started.md#send-spans-over-otlp). The
    acceptance tests also ran against ClickHouse, Postgres and Redis. Presidio was
    not run.

## Endpoints

`hfao.ingest.server.create_app` builds a Starlette app with four routes:

| Route | Body | Response |
| :-- | :-- | :-- |
| `POST /v1/traces` | OTLP `ExportTraceServiceRequest` | OTLP `ExportTraceServiceResponse` |
| `POST /v1/logs` | OTLP `ExportLogsServiceRequest` | OTLP `ExportLogsServiceResponse` |
| `GET /health` | — | `{"status": "ok"}` |
| `GET /metrics` | — | the [backpressure counter](#buffering-batching-and-backpressure), in Prometheus text format |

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
parse, 429 with `Retry-After: 1` under
[backpressure](#buffering-batching-and-backpressure), and 503 with
`Retry-After: 1` when [Redis](#when-redis-does-not-answer) or the control plane does
not answer.

### Authentication

`/v1/traces` and `/v1/logs` accept requests without credentials until the first
[API key](auth.md#api-keys) is issued, and require a key from then on
(SPEC §16 Q-22). The SDK sends `HFAO_API_KEY` as `Authorization: Bearer …`;
HTTP Basic with the workspace slug as user name and the key as password also
works. With another exporter, set
`OTEL_EXPORTER_OTLP_HEADERS=Authorization=Bearer%20<key>`.

| Request | Answer |
| :-- | :-- |
| No key, or an invalid or revoked one | 401. A `Bearer hfao_pat_…` value is checked even before keys are required. |
| Key with the `viewer` role | 403 |
| Every span is for a project that is unknown or in another workspace | 403. If only some are, the others are stored and `partialSuccess` reports the refused ones. |
| Control plane unreachable, or silent for 5 seconds | 503 with `Retry-After: 1` |

With a key, the project must already exist in the control plane, and
`hfao.project_id` must be its **id**, not its slug. The background workers register the
configured `HFAO_PROJECT` when they start and, while ingest is open, every project
they [find in events](storage.md#background-workers). After the first key, create
others from Python (`ControlPlane.create_project_with_id`).

Answers are cached for 5 seconds, so a revoked key works for up to that long.
Revoking the last live key makes ingest open again. Ingest reads the keys from
`HFAO_CONTROL_PLANE_DSN`: if that names a SQLite file that does not exist, it
takes it that no key was issued and stays open.

`/health` and `/metrics` never ask for a key.

OTLP/gRPC on `:4317` is not implemented: `hfao/ingest/otlp_grpc.py` is an empty
file.

### Logs

`/v1/logs` keeps only log records whose event name starts with `gen_ai.`; all
other records are dropped.

| Event | Effect |
| :-- | :-- |
| `gen_ai.evaluation.result` | becomes a [`Score`](concepts/data-model.md#score) |
| `gen_ai.system.message`, `gen_ai.user.message`, `gen_ai.tool.message` | added to the `input` of the span they name |
| `gen_ai.assistant.message`, `gen_ai.choice` | added to the `output` of the span they name |
| any other `gen_ai.*` | acknowledged, logged as a warning, not stored |

Merged messages form a JSON list, ordered by time but with system messages first.
Each item has the message's own fields, such as `role` and `content`, plus
`event_name` and `timestamp`. If the span itself carried an `input` or `output`, that
one is kept and the messages for it are ignored. A message may arrive before its span:
it is retried for about four minutes and then
[dead-lettered](#buffering-batching-and-backpressure). Records without a trace
id and span id are reported as rejected.

If a client sends a span again after its messages were merged, the messages are
copied to the new version, unless it carries an `input` or `output` of its own.

Messages that wait for their span have a limit of their own. When it is 80% full,
`/v1/logs` answers 429 and `/v1/traces` goes on. In memory the limit is 100,000
messages or 256 MiB, with Redis 256 MiB for the whole deployment. `/v1/logs` also
answers 429 when the span buffer is full. One client's messages without a span can
thus close `/v1/logs` for everyone for up to four minutes.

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
| `session_id` | `session.id` → `gen_ai.conversation.id` → `a2a.context_id` → `hfao.session_id` → `mcp._meta.hfao.session_id` (each: span, then resource) |
| `user_id` | span `user.id` → span `enduser.id` → resource `user.id` |
| `tags` | `tag.tags` → `hfao.tags` (a string becomes a one-element list) |
| `metadata` | the `metadata` attribute (JSON object or map; values stringified), plus `a2a.task_id`, `a2a.agent_card_url`, `mcp._meta.hfao.project_id` and the [replay keys](causal/index.md#stage-2-counterfactual-replay) when present |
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
| `gen_ai.provider.name` → `gen_ai.system` | `model_parameters["system"]` |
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

Older names are read when the current one is absent. The first one present wins, so an
explicit zero under the current name stays zero:

| Current name | Older names, in this order |
| :-- | :-- |
| `gen_ai.operation.name` | `llm.request.type`; `completion` and `embedding` mean `text_completion` and `embeddings` |
| `gen_ai.usage.input_tokens` | `gen_ai.usage.prompt_tokens`, `llm.usage.prompt_tokens` |
| `gen_ai.usage.output_tokens` | `gen_ai.usage.completion_tokens`, `llm.usage.completion_tokens` |
| `gen_ai.usage.total_tokens` | `llm.usage.total_tokens` |
| `gen_ai.input.messages` | `gen_ai.prompt`, `gen_ai.prompt.{i}.role` / `.content` / `.tool_calls`, span event `gen_ai.content.prompt` |
| `gen_ai.output.messages` | the same with `completion` |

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
| `llm.token_count.prompt_details.cache_read` / `.cache_write` → `llm.token_count.prompt_cache.read` / `.write` | `usage.cache_read_tokens` / `cache_creation_tokens` |
| `llm.cost.prompt` / `.completion` / `.total` | `cost.input_cost_usd` / `output_cost_usd` / `total_cost_usd` ([Cost](cost.md)) |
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

A `RERANKER` span carries `metadata["openinference.span.kind"] = "RERANKER"`,
which tells it apart from a `RETRIEVER`. `input.mime_type` and
`output.mime_type` are ignored.

## Prompt fields

`hfao.prompt.name`, `hfao.prompt.version` and `hfao.prompt.label` (written by
`hfao.prompt()`) are read from the span's attributes, falling back to the
resource attributes, into `prompt_name`, `prompt_version` and `prompt_label`.
A version that is not an integer, or does not fit the column, is stored as
`None`. Token counts outside 0 to 2,147,483,647 are stored as 0, and
`duration_ms` is `None` when the two timestamps give a negative or longer
duration than that column holds; the timestamps themselves are kept.

## Fields the normalizer never sets

`tool_definitions` and `level` are left at their defaults by all three
branches. Observations written directly through a storage backend can carry
them.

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
- **MCP `_meta`** — a tool call is traced across the client and the server by
  sending the caller's context in the call's `_meta` (SPEC §5.4). If
  `openinference-instrumentation-mcp` is installed, it does this. Otherwise
  `hfao.init()` patches the `mcp` package and returns `mcp_patched=True`.
  Spans of the tool handler become children of the caller's span. Call
  `hfao.init()` before you build the MCP server; one built earlier is not
  patched.

!!! warning "Every MCP server you call receives your session id and project name"
    With the patch on, each `call_tool` sends `traceparent`, `tracestate`,
    `hfao.session_id` and `hfao.project_id` to the server it calls, third-party
    servers included. The user id is not sent. Turn it off with
    `hfao.init(patch_mcp=False)`.

At ingest, a valid `mcp._meta.traceparent` attribute sets the trace and parent
only of a span that has no parent of its own. `mcp._meta.hfao.project_id` is
recorded in `metadata` and never decides the project.

## Redaction

`Redactor` runs on every observation before it reaches the buffer: `input`,
`output`, `status_message`, tool-call arguments, results and errors, and the
values of `metadata`, `model_parameters` and `tool_definitions`, and `tags`.
Score comments and string values are scanned too, and so are log messages
before they are merged.

`HFAO_REDACTION_PROFILE` chooses what is applied, for the ingest server and for
`hfao seed` and `hfao ingest send`. An unknown value stops the process at
start-up.

| Profile | Effect |
| :-- | :-- |
| `off` | everything is stored as sent |
| `standard` (default) | the patterns below except `ip`; `user_id` is kept as sent, because it is a cost and filter dimension |
| `strict` | also IPv4 addresses, and `user_id` is stored as `sha256:` plus 32 hex characters |

| Kind | Matches | In `standard` |
| :-- | :-- | :-- |
| `anthropic_key` | `sk-ant-api03-…` | yes |
| `openai_key` | `sk-…` / `sk-proj-…` (20+ characters) | yes |
| `aws_key` | `AKIA` + 16 characters | yes |
| `email` | e-mail addresses | yes |
| `ssn` | `ddd-dd-dddd` | yes |
| `cc` | 13–19 digit runs that pass a Luhn check, also next to other numbers | yes |
| `phone` | E.164 numbers starting with `+` | yes |
| `ip` | dotted IPv4 | **no** |

A match is replaced by `[REDACTED:{kind}]`, or by `sha256:` plus the first 12
hex characters of the digest when `hash_only=True`.

```python
redactor = Redactor()
print(redactor.redact_text("mail bob@example.com or call +14155551212, key AKIAABCDEFGHIJKLMNOP"))
print(Redactor(RedactionConfig(hash_only=True)).redact_text("mail bob@example.com"))
print(redactor.redact_text("server at 10.0.0.12"))

strict = Redactor(RedactionConfig.for_profile("strict"))
print(strict.redact_text("server at 10.0.0.12"))
[o] = normalize(openinference, default_project_id="demo")
print(strict.redact_observation(o).user_id)
```

```text
mail [REDACTED:email] or call [REDACTED:phone], key [REDACTED:aws_key]
mail sha256:5ff860bf1190
server at 10.0.0.12
server at [REDACTED:ip]
sha256:2bd806c97f0e00af1a1fc3328fa763a9
```

(These lines continue the script above; `Redactor` and `RedactionConfig` are
imported there.)

Things to know:

- **The `strict` hash hides a user id from a reader, not from a guesser.** It is
  unsalted, so that one user keeps one id. Anyone who can guess an id, such as
  an e-mail address, can hash the guess and compare.
- To filter by user under `strict`, use the hash. Rows stored before the switch
  keep the clear id, so such a user appears twice.
- `name`, `session_id`, `agent_id` and other ids are stored as sent in every
  profile. Do not use personal data as a session or thread id.
- There is no per-project setting. To choose the kinds yourself, pass your own
  `Redactor` to `create_app`.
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
- after the last retry, splits the batch and dead-letters only the rows the
  backend refuses. If the backend cannot be reached, or ClickHouse reports that it
  is overloaded, read-only or out of space, the batch is dead-lettered whole.

Dead letters are msgpack files under `dead-letter/` next to the DuckDB file for
`MemoryBuffer`, or the Redis stream `hfao:dlq` for `RedisBuffer`. Once the cause
is fixed, write them back:

```console
$ hfao ingest replay-dlq
/…/dead-letter/1798165545027127193-9ffe7f62bb944a869eb2ad80b92061f7.msgpack: 3 row(s) stored, 0 left
replayed 3 row(s); 0 row(s) and 0 unreadable batch(es) stay dead-lettered
```

Rows that fail again stay dead-lettered, and the command then exits 1. Two
replays at once do no harm. Run it with the same `HFAO_DUCKDB_PATH` and
`HFAO_REDIS_URL` as ingest. With DuckDB, stop `hfao up` first. With ClickHouse
and Redis it can run beside ingest; without Redis, stop ingest first, or merged
messages can be lost.

Splitting a batch has no time limit, because a limit would dead-letter good rows. On
DuckDB a few bad rows can hold the writer for minutes, during which clients may get
429. Every 30 seconds the log shows the progress:

```text
still splitting a refused batch after N s: X of Y row(s) stored, Z refused so far
```

`/v1/traces` and `/v1/logs` return **HTTP 429 with `Retry-After: 1`** when the
buffer is at least 80% full:

| Buffer | Full at |
| :-- | :-- |
| In memory | 100,000 rows |
| Redis | 256 MiB of Redis memory for the stream `hfao:ingest`, for the whole deployment |

With Redis each worker measures the stream at most once a second, so several busy
workers can pass 80% for a moment. Messages have the stream `hfao:messages` with the
same limit.

`GET /metrics` counts the 429 answers:

```console
$ curl -s http://localhost:4318/metrics
# HELP hfao_ingest_backpressure_total Requests refused with 429 because the ingest buffer was near full.
# TYPE hfao_ingest_backpressure_total counter
hfao_ingest_backpressure_total{project_id="demo"} 0
```

The label is the server's `HFAO_PROJECT`, not the project of the refused
request. The route needs no key, so it shows that name to anyone who can reach
the port. Each worker process has its own counter: with several, a scrape
reaches one of them and the value can go down.

On SIGTERM the server stops accepting requests and writes what it has accepted;
what it cannot write in time is dead-lettered, or stays in Redis for another
worker. Allow it 40 seconds, as the Compose file and the chart do.

With the in-memory buffer a batch that has been accepted (HTTP 200) but not yet
flushed is lost if the process is killed. With `RedisBuffer` a drained batch is
acknowledged only after it has been written or dead-lettered; if the writer
dies first, the entries stay pending and another writer reclaims them after
they have been idle for 5 minutes. Delivery is at-least-once, and a re-written
event is deduplicated by `event_version`. Spans therefore become visible to readers
up to about two seconds after they are accepted.

### When Redis does not answer

If Redis is unreachable or silent, `/v1/traces` and `/v1/logs` answer **503 with
`Retry-After: 1`**, which OTLP exporters retry. The first requests wait up to 5
seconds; later ones are refused at once until Redis answers again. The log says
`Redis does not answer; requests get 503 until it does` and then `Redis answers
again`. `/health` keeps answering 200. Ingest also starts while Redis is down.

If Redis replies, but so slowly that a request waits more than 5 seconds for its turn,
the answer is 503 too, with the text `Redis answers too slowly`. Nothing of such a
request is stored. If this goes on, Redis or the network to it is too slow for the load.

A batch stays with the worker that took it, however long it works on it. The work of a
worker that died is taken over by another one after about 5 minutes.

A client that repeats a request after a 503 may send a duplicate, which does no
harm. What was accepted before the outage survives if Redis kept its data.

A Redis that answers with an error, such as out of memory, is another case: the
request fails with 500, which exporters do not retry. Give Redis clearly more than
the 512 MiB of the two streams. The dead-letter stream `hfao:dlq` has no limit, so
watch its size and replay it.

## Running the endpoint

With DuckDB, `hfao up` serves the endpoint in its own process, because one
process must own the file. It listens on the cockpit's `--host` (`127.0.0.1` by
default) and `HFAO_INGEST_PORT`; `HFAO_INGEST_HOST`, if set, takes precedence
over `--host`.

With ClickHouse, run `python -m hfao.ingest.server`. It boots Granian on
`HFAO_INGEST_HOST` / `HFAO_INGEST_PORT` (default `0.0.0.0:4318`) and builds the
backend, buffer and writer inside its worker process. It runs one worker per CPU
when both `HFAO_REDIS_URL` and ClickHouse are configured, and one worker
otherwise. It also works alone with DuckDB, but then nothing else can read the
file while it runs.

See [Getting started](getting-started.md#send-spans-over-otlp) for a
walkthrough.
