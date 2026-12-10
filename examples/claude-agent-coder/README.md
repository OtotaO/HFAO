# claude-agent-coder

A Claude Agent SDK coding agent writes one small Python module in a scratch
directory, traced by HFAO.

```bash
pip install -r examples/claude-agent-coder/requirements.txt   # plus hfao from this repo
export ANTHROPIC_API_KEY=sk-ant-...
python examples/claude-agent-coder/app.py
```

The agent is limited to the `Read`, `Write` and `Edit` tools with
`permission_mode="acceptEdits"`, and its working directory is a fresh temp
directory that `app.py` prints. It is given no shell tool. `app.py` checks
for `ANTHROPIC_API_KEY` specifically; other ways the SDK can authenticate are
not handled.

Per SPEC §12.2 the wiring is `hfao.init()` (which auto-detects
`openinference-instrumentation-claude-agent-sdk`) plus
`hooks=claude_agent_extra.build_hooks()` on `ClaudeAgentOptions`.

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

- No SDK installed: exits 1 with `error: No module named 'claude_agent_sdk'.`
- SDK installed, no key: exits 1 with `error: ANTHROPIC_API_KEY is not set.`
- With claude-agent-sdk 0.2.190: the `ClaudeAgentOptions(...)` call in
  `app.py` constructs, and `build_hooks()` returns `HookMatcher` entries for
  `PreToolUse`, `PostToolUse` and `SessionStart`.

## Not verified

**The agent was never run.** No Anthropic key was available, so no model call
was made, no file was written by an agent, and no Claude Agent SDK span was
ingested. Whether the hooks fire and what the instrumentor emits are untested
here. Counterfactual replay needs a `ClaudeAgentReplayDriver` wired to your
own resume function; this example does not register one.
