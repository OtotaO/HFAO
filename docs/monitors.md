# Monitors

A monitor is a threshold you configure in advance: one SQL query that returns
one number, compared against a threshold, with webhooks to call when it is
breached (SPEC §8.4). For patterns you did *not* configure, see
[Insights & routing](insights.md).

!!! note "What was run"
    The example was executed on DuckDB with a capturing function in place of
    the HTTP webhook, so no network request was made. `LLMSQLGenerator` with a
    real model and the built-in `http_webhook` sender were not run.

## Anatomy

| Field | Meaning |
| :-- | :-- |
| `name` | Display name; also the `signal_name` when the alert is routed. |
| `nl_description` | What you asked for, in words. Kept for reference. |
| `sql_query` | Generated once from the description at creation, then **frozen**. |
| `threshold`, `operator` | `gt`, `lt`, `gte`, `lte` or `eq` against the query's value. |
| `window` | `<number><unit>` with unit `s`, `m`, `h`, `d` or `w`, for example `5m`, `1h`, `24h`. |
| `channels` | Webhook URLs; see [Channels](#channels). |
| `enabled` | Disabled monitors are skipped. |

## From description to SQL

`create_monitor` turns the description into SQL with a generator. Without an
explicit `generator=` it calls `default_sql_generator()`: an
`LLMSQLGenerator` when a judge is usable (its SDK is installed and its
credential is set; see [Causal attribution → Judges](causal/index.md#judges)),
otherwise `KeywordTemplateGenerator`. The keyword generator needs no model: it
looks for keywords in the description and fills in the window.

| Description contains | Template | Value |
| :-- | :-- | :-- |
| "error" and "rate" | `error_rate` | errored observations ÷ all observations |
| "latency" and "p95" | `latency_p95_ms` | 95th percentile of `duration_ms` |
| "token" and "usage" | `total_tokens` | sum of `total_tokens` |
| "cost" | `total_cost_usd` | sum of `total_cost_usd` |
| none of the above | `default_count` | number of observations |

The first matching row wins, in that order. Numbers in the description ("5%")
are ignored; the threshold comes from the `threshold` argument. Check the
generated SQL before relying on a monitor: a description the templates do not
recognise silently becomes an observation count.

The queries carry no project filter of their own. They run through
`execute_readonly_sql`, which scopes every table to the monitor's project
([Storage](storage.md#read-only-sql)). They run on DuckDB and on ClickHouse
with the same result. For ClickHouse, the backend translates `quantile_cont(x, p)`,
`percentile_cont(p) WITHIN GROUP (ORDER BY x)` and `count(*) FILTER (…)`; anything else
that only DuckDB understands fails when the monitor is evaluated.

`LLMSQLGenerator` is the model-backed generator that SPEC §8.4 describes. It
sends the description and window to the judge's `complete(system, user)`
method (the Anthropic, OpenAI and HF judges all have one) and keeps the reply
only if it is a single `SELECT`. On any failure, or with a judge that has no
`complete` method, it falls back to the keyword templates and labels the
result `llm_fallback:keyword_template`. To pin the behaviour, pass
`generator=KeywordTemplateGenerator()` or your own object with a
`generate(description=…, window=…)` method. The cockpit's "Preview SQL" button
always uses the keyword generator.

## Example

This continues the script from the [Cost](cost.md#example) page, which
created `backend` with ten observations, three of them errors. It was run with
no judge credentials set, so `create_monitor` used the keyword templates.

```python
control = ControlPlane("sqlite:///:memory:")
control.init_schema()
ws = control.create_workspace(slug="default", name="Default")
control.create_project_with_id(project_id="demo", workspace_id=ws["id"], slug="demo", name="demo")

print(KeywordTemplateGenerator().generate(description="error rate", window="1h").sql)

monitor = create_monitor(
    control,
    project_id="demo",
    name="error-rate",
    nl_description="alert when error rate > 5% over 1h",
    threshold=0.05,
    operator="gt",
    window="1h",
    channels=["https://hooks.example.com/hfao"],
)

sent: list[tuple[str, dict]] = []


def capture(url: str, payload: dict) -> tuple[bool, str | None]:
    sent.append((url, payload))
    return True, None


evaluation = MonitorEngine(backend, control, webhook=capture).evaluate(monitor)
print(evaluation.threshold_breached, evaluation.message)
print(sent[0][0], sent[0][1]["actual_value"])
print(len(control.list_alerts(project_id="demo")), "alert recorded")
```

```text
SELECT (count() FILTER (WHERE status = 'error') * 1.0) / NULLIF(count(), 0) AS value FROM events_current WHERE start_time >= now() - INTERVAL '1 HOUR'
True error-rate: value=0.3000 gt 0.0500 over 1h
https://hooks.example.com/hfao 0.3
1 alert recorded
```

## What happens on a breach

`MonitorEngine.evaluate(monitor)`:

1. runs the frozen SQL and reads the `value` column of the first row (or the
   first column if there is no `value` alias). If the query returns no rows,
   or the value is NULL, non-numeric or non-finite, the result is *no data*:
   the monitor is marked evaluated, `actual_value` is `None`, and no webhook or
   alert is sent. No data is never treated as 0;
2. compares the value with the threshold;
3. on a breach, POSTs a JSON payload to every channel, then records an alert
   in the control plane with the channels that accepted it and any delivery
   errors;
4. if the engine was built with a `router`, passes the alert to the
   [subscription router](insights.md#routing) as kind
   `threshold_breach_implicit`, severity `warning`, signal name = the monitor's
   name.

The webhook payload has the keys `monitor_id`, `monitor_name`, `project_id`,
`actual_value`, `threshold`, `operator`, `window`, `message` and
`nl_description`. The built-in sender `http_webhook` POSTs it
and treats any status other than 2xx, redirects included, as a failure. A
delivery is cut off after 10 seconds in total, or after 5 seconds without
progress; the response body is not read.
It does not use `HTTP_PROXY` or `HTTPS_PROXY`, so it needs a direct connection to
the receiver. A failed delivery is recorded on the alert; it is not retried.

If the process stops during a delivery, the worker sends it once more at its next
start, provided the alert is less than one hour old. Only channels without an
outcome get it. The payload is the same, so a receiver may see a duplicate. If that
is cut short too, the alert shows `delivery not finished, sent again after a
restart`. An older alert keeps `delivery not finished`. Subscriptions, which are
routed after the monitor's own channels, are not repeated.

### Channels

A channel is an `http://` or `https://` URL. Anything else, e-mail addresses
included, is refused when the monitor or subscription is created, and recorded
as `unsupported channel` on alerts of monitors that already hold one.

| Address of the receiver | Delivered to |
| :-- | :-- |
| Public | yes |
| Loopback, RFC 1918 and other non-public ranges | only with `HFAO_WEBHOOK_ALLOW_PRIVATE=true` |
| Link-local, `0.0.0.0`, multicast, cloud metadata | never |

The address is checked at creation and again at each delivery. A refused
delivery is recorded in the alert's `delivery_errors`, with the setting to
change. A name that does not resolve is accepted at creation. A receiver in your
own cluster or on the same machine needs the setting.

`evaluate()` itself has no de-duplication: every call that finds a breach
sends the webhooks and records an alert. The worker limits this by running
each monitor at most once per its `window` (see [Scheduling](#scheduling)), so
a monitor that stays breached alerts about once per window.

## Scheduling

The [background workers](storage.md#background-workers) evaluate monitors:
`hfao up` runs them with DuckDB, `hfao worker` with ClickHouse. Every 60 seconds
they go through all projects and evaluate the enabled monitors whose `window`
has elapsed since their `last_evaluated_at`, plus any never evaluated. A 24h
monitor therefore runs about once a day, not every minute.

Run one worker set per deployment. A second one sends every alert twice, and
nothing in the code prevents it.

To drive monitors yourself, call `MonitorEngine.evaluate_due(project_id=…)`,
which applies the same rule, or `evaluate_all_enabled(project_id=…)`, which
ignores the window.

## Managing monitors

- **Cockpit** — the Monitors tab lists monitors and their alert history,
  previews the SQL a description would generate, and creates monitors.
- **Python** — `create_monitor(...)` as above; `control.list_monitors(...)`,
  `control.list_alerts(...)`.
- **MCP** — there are no monitor tools in the
  [MCP tool list](reference/mcp-tools.md).
