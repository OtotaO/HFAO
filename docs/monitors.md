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
| `channels` | Webhook URLs. |
| `enabled` | Disabled monitors are skipped. |

## From description to SQL

`create_monitor` turns the description into SQL with a generator. The default,
`KeywordTemplateGenerator`, needs no model: it looks for keywords in the
description and fills in the window.

| Description contains | Template | Value |
| :-- | :-- | :-- |
| "error" and "rate" | `error_rate` | errored observations ÷ all observations |
| "cost" | `total_cost_usd` | sum of `total_cost_usd` |
| "latency" and "p95" | `latency_p95_ms` | 95th percentile of `duration_ms` |
| "token" and "usage" | `total_tokens` | sum of `total_tokens` |
| none of the above | `default_count` | number of observations |

The first matching row wins, in that order. Numbers in the description ("5%")
are ignored; the threshold comes from the `threshold` argument. Check the
generated SQL before relying on a monitor: a description the templates do not
recognise silently becomes an observation count.

The queries carry no project filter of their own. They run through
`execute_readonly_sql`, which scopes every table to the monitor's project
([Storage](storage.md#read-only-sql)). The templates are written in DuckDB's
dialect and were only run on DuckDB.

`LLMSQLGenerator` is the model-backed alternative that SPEC §8.4 describes. As
written it calls the judge with an empty trace and does not pass it the
description, so with the stock judges it falls back to the keyword templates.
Use the keyword generator, or pass your own object with a
`generate(description=…, window=…)` method.

## Example

This continues the script from the [Cost](cost.md#example) page, which
created `backend` with ten observations, three of them errors.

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

1. runs the frozen SQL and reads the `value` column of the first row (no rows
   counts as 0);
2. compares it with the threshold;
3. on a breach, POSTs a JSON payload to every channel, then records an alert
   in the control plane with the channels that accepted it and any delivery
   errors;
4. if the engine was built with a `router`, passes the alert to the
   [subscription router](insights.md#routing) as kind
   `threshold_breach_implicit`, severity `warning`, signal name = the monitor's
   name.

The webhook payload has the keys `monitor_id`, `monitor_name`, `project_id`,
`actual_value`, `threshold`, `operator`, `window`, `message` and
`nl_description`. The built-in sender `http_webhook` POSTs it with a 5-second
timeout and treats any status of 400 or above as a failure. A failed delivery
is recorded on the alert; it is not retried.

Channels are URLs. SPEC §8.4 mentions e-mail as a channel; there is no e-mail
sender: every entry in `channels` is treated as a URL to POST to.

There is no de-duplication or cool-down: every evaluation that finds the
threshold breached sends the webhooks and records another alert.

## Scheduling

`MonitorWorker(engine, project_id=…, interval_s=60)` evaluates every enabled
monitor of one project on a fixed interval (60 seconds by default, regardless
of each monitor's `window`). **No shipped entrypoint starts it** — the cockpit
does not, and there is no `hfao` subcommand for it. Until one exists, run the
worker in a process of your own, or call
`MonitorEngine.evaluate_all_enabled(project_id=…)` from a scheduler.

## Managing monitors

- **Cockpit** — the Monitors tab lists monitors, previews the SQL a
  description would generate, and creates monitors.
- **Python** — `create_monitor(...)` as above; `control.list_monitors(...)`,
  `control.list_alerts(...)`.
- **MCP** — there are no monitor tools in the
  [MCP tool list](reference/mcp-tools.md).
