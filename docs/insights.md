# Insights & routing

A [monitor](monitors.md) fires on a threshold you chose in advance. An
**insight** is something the anomaly engine noticed without being told what to
look for (SPEC §16 Q-18). **Routing** decides which subscribers each insight
or alert is sent to (SPEC §16 Q-19).

!!! note "What was run"
    The example on this page was executed on DuckDB with a capturing function
    in place of the HTTP webhook. See [Default probes](#default-probes) for a
    part of the stock configuration that does not run on DuckDB.

## Insights

An insight is an append-only row in the control plane:

| Field | Meaning |
| :-- | :-- |
| `kind` | see the table below |
| `severity` | `info` < `notice` < `warning` < `critical` |
| `signal_name` | the probe that produced the series, e.g. `error_rate_per_hour` |
| `baseline_value`, `current_value` | what the detector compared |
| `confidence` | 0–1, detector-specific |
| `summary` | one line for humans |
| `evidence_sql` | the read-only query that produced the series |
| `trace_id` | set only for replay-verified insights |

| `kind` | Emitted by |
| :-- | :-- |
| `trend_shift` | `RollingMeanZScore` |
| `threshold_breach_implicit` | `WesternElectricRules`; also the kind under which monitor alerts are routed |
| `distribution_drift` | `KSDistance` |
| `calibration_drift` | `CalibrationDrift` |
| `decisive_error_verified_by_replay` | `ReplayVerifiedScanner` |
| `cost_anomaly` | defined in the schema; nothing in the tree emits it |

## Detectors

Detectors are plain callables over a numeric series
(`detector(signal_name=…, series=…, baseline=…) -> list[Detection]`), with no
I/O of their own.

| Detector | Fires when |
| :-- | :-- |
| `RollingMeanZScore` | the latest point is at least 3 standard deviations from the mean of the earlier points. Severity: \|z\| ≥ 3 `notice`, ≥ 4 `warning`, ≥ 5 `critical`. Needs at least 6 points and a non-constant baseline. |
| `WesternElectricRules` | a control-chart rule trips: one point beyond 3σ; 2 of 3 beyond 2σ on one side; 4 of 5 beyond 1σ on one side; 8 in a row on one side. Needs at least 8 points. |
| `KSDistance` | a two-sided Kolmogorov–Smirnov test between the latest 50 points and the baseline gives p < 0.05. |
| `CalibrationDrift` | the recent judge-versus-human error exceeds 1.5× the baseline error (window of 20). |
| `ReplayVerifiedScanner` | a `COUNTERFACTUAL_REPLAY` [causal edge](causal/index.md#stage-2-counterfactual-replay) was stored in the last day. Always `critical`. |

These are standard statistical checks on a single series. They flag unusual
values; they do not explain them, and on short or noisy series they will
produce false alarms. An insight is a prompt to look, not a diagnosis.

## The engine

`AnomalyEngine.evaluate(project_id=…)`:

1. runs each `SignalProbe` — a named SQL query returning a `value` column —
   through `execute_readonly_sql`;
2. hands the resulting series to every detector;
3. persists each detection at or above `min_persist_severity`, once per
   `(project, signal_name, kind)` per UTC day, and again that day only if its
   severity rises;
4. passes each newly persisted insight to the router, when one is configured.

A probe or detector that raises is logged and skipped.

```python
from hfao.compute.anomaly import AnomalyEngine, RollingMeanZScore, SignalProbe
from hfao.compute.routing import InsightRouter
from hfao.storage.control_plane import ControlPlane
from hfao.storage.duckdb_backend import DuckDBBackend

# A detector is a pure function over a numeric series.
series = [0.02, 0.03, 0.02, 0.025, 0.03, 0.02, 0.028, 0.022, 0.03, 0.45]
for d in RollingMeanZScore()(signal_name="error_rate_per_hour", series=series, baseline=None):
    print(d.kind, d.severity, round(d.baseline_value, 4), d.current_value, round(d.confidence, 3))

backend = DuckDBBackend(":memory:")
backend.init_schema()
control = ControlPlane("sqlite:///:memory:")
control.init_schema()
ws = control.create_workspace(slug="default", name="Default")
control.create_project_with_id(project_id="demo", workspace_id=ws["id"], slug="demo", name="demo")

control.upsert_subscription(
    project_id="demo",
    subscriber_kind="user",
    subscriber_id="user:alice@example.com",
    match_kind="trend_shift",
    match_signal_name="error_rate_*",
    match_min_severity="warning",
    channels=["https://hooks.example.com/alice"],
)
control.upsert_subscription(
    project_id="demo",
    subscriber_kind="agent",
    subscriber_id="agent:on-call-bot",
    channels=[],
)

sent: list[str] = []


def capture(url: str, payload: dict) -> tuple[bool, str | None]:
    sent.append(url)
    return True, None


router = InsightRouter(control, webhook=capture)
values = ", ".join(f"({v})" for v in series)
engine = AnomalyEngine(
    backend=backend,
    control=control,
    detectors=[RollingMeanZScore()],
    probes=[SignalProbe(name="error_rate_per_hour", sql=f"SELECT * FROM (VALUES {values}) t(value)")],
    router=router,
)
persisted = engine.evaluate(project_id="demo")
print(len(persisted), "insight persisted;", "webhooks:", sent)
for row in control.list_insights(project_id="demo", min_severity="warning"):
    print(row["kind"], row["severity"], row["signal_name"], row["summary"])

result = router.route_insight(
    project_id="demo",
    kind="trend_shift",
    signal_name="error_rate_per_hour",
    severity="critical",
    payload={"note": "manual route"},
)
print([d.subscriber_id for d in result.deliveries])
print(result.agent_failures)
```

```text
trend_shift critical 0.025 0.45 1.0
1 insight persisted; webhooks: ['https://hooks.example.com/alice']
trend_shift critical error_rate_per_hour error_rate_per_hour: current=0.4500 vs baseline mean=0.0250 (z=+98.37, |z|≥3.0)
['user:alice@example.com', 'agent:on-call-bot']
['sub_73f3259b22c24c5d9139cae4:agent:on-call-bot: agent dispatcher is not configured; delivery not attempted']
```

The probe here is a literal list of values so that the example is
self-contained. The subscription id in the last line is random. The run also
logs the "agent dispatcher is not configured" warning to stderr.

### Default probes

`hfao.compute.anomaly.DEFAULT_PROBES` defines two hourly series over the last
14 days: `error_rate_per_hour` and `cost_per_hour`. They group by
`date_trunc('hour', start_time)` and leave out the current hour, which is still
filling. The cost
series stays at zero while calls are [unpriced](cost.md#where-cost-lives).

### Scheduling

The [background workers](storage.md#background-workers) run the engine every 5
minutes over all projects, with the default probes and detectors and with
routing. To add probes of your own, call `engine.evaluate` from a process of
yours.

## Routing

A **subscription** says who wants which insights:

| Field | Values |
| :-- | :-- |
| `subscriber_kind` | `role`, `user` or `agent` |
| `subscriber_id` | free-form, e.g. `role:owner`, `user:alice@example.com`, `agent:on-call-bot`, or `auto:prompt_owner:<prompt name>` |
| `match_kind` | `*` or one insight kind |
| `match_signal_name` | `*`, an exact name, or a case-sensitive glob with `*`, `?` and `[…]` (`error_rate_*`, `*_per_hour`) |
| `match_min_severity` | lowest severity to deliver; default `info` |
| `channels` | webhook URLs, [restricted by destination](monitors.md#channels) |
| `enabled` | default true |

`InsightRouter.route_insight(...)` loads the project's enabled subscriptions,
keeps those whose kind, signal and minimum severity match, and then:

- for `role` and `user` subscribers, POSTs the payload to each channel URL;
- for `agent` subscribers, calls the configured `AgentDispatcher`.

It returns a `RouteResult` with `deliveries` (the subscriptions that
**matched**), `webhook_failures` and `agent_failures`.

Things that are easy to misread:

- A `Delivery` records a match, not a successful send. Check the two failure
  lists.
- The default agent dispatcher sends nothing and reports a failure for every
  agent subscriber, as in the example. To deliver to agents, pass an object
  with `dispatch(agent_id=…, payload=…) -> (ok, error)` as `agent_dispatcher`.
- The router is rule-based. It does not know who is on call or who owns a
  service; a `role:` or `user:` id is a label attached to a webhook list, and
  is not checked against the workspace's users or roles.
- `auto:prompt_owner:<name>` resolves to the actor of the latest
  `create_prompt_version` audit entry for that prompt. The engines look up the
  project's workspace themselves; a direct `route_insight` call must pass
  `workspace_id`. If it cannot be resolved the subscription is skipped.
- Failed webhook deliveries are reported, not retried.

The background workers give both engines a router. An engine you construct
yourself needs one (`AnomalyEngine(router=…)`, `MonitorEngine(router=…)`).

## Reading and managing

| Surface | Insights | Subscriptions |
| :-- | :-- | :-- |
| MCP | `list_insights`, `get_insight` | `list_subscriptions`, `create_subscription` (blocked in read-only mode) |
| Cockpit | Insights tab (list, filter by age and severity, open one) | Settings tab (read-only table) |
| Python | `control.list_insights(...)` | `control.upsert_subscription(...)`, `control.list_subscriptions(...)` |

Tool arguments are in the [MCP tool reference](reference/mcp-tools.md).
