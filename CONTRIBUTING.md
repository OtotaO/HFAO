# Contributing to HFAO

Thanks for helping. Two things to know before you start:

1. [`SPEC.md`](SPEC.md) is the single source of truth for HFAO v1. Code
   follows the spec, not the other way round.
2. If the spec is silent or contradicts itself on something you need, you
   do not pick an answer — you file an open question in SPEC §16 and wait.
   See [Spec discipline](#spec-discipline).

## Dev setup

You need [uv](https://docs.astral.sh/uv/) and `make`. Python >= 3.10
(`pyproject.toml`).

```bash
git clone <your fork>
cd HFAO
make sync          # uv sync --extra dev
make ac            # lint + typecheck + acceptance tests
```

`uv sync` makes the virtualenv match the lockfile for the extras you name,
so `make sync` removes packages installed from other extras (for example
`presidio`). Add `--extra presidio` yourself if you need them.

Run everything through `uv run` (`uv run pytest ...`, `uv run ruff ...`,
`uv run pyright ...`, `uv run hfao ...`).

## Make targets

| Target | Runs |
| :--- | :--- |
| `make sync` | `uv sync --extra dev` |
| `make test` | `uv run pytest tests/acceptance -v` — the acceptance suite, the same command CI runs |
| `make lint` | `uv run ruff check .` |
| `make typecheck` | `uv run pyright packages/hfao` |
| `make ac` | `lint`, then `typecheck`, then `test` |
| `make perf` | `uv run pytest tests/perf -m perf -v` — the SPEC §14.3 performance gates; see [`tests/perf/README.md`](tests/perf/README.md) |
| `make cli-demo` | Ingests 5 synthetic traces into `.hfao-demo/` and shows them with `hfao query` and `hfao dashboard` |
| `make cli-screenshot` | Regenerates `docs/hfao-cli.png` |
| `make clean` | Removes `.hfao-demo/` and `__pycache__` directories |

`make help` prints the same list.

The perf gates are not part of `make test` or `make ac`, and a bare
`uv run pytest` deselects them. The ingest gate applies load for 60 s by
default; `HFAO_PERF_DURATION_S=10 make perf` shortens it for a local check.

`lefthook.yml` defines optional git hooks: `make lint` on pre-commit and
`make lint && make typecheck && make test` on pre-push. Enable them with
`lefthook install` if you have [lefthook](https://lefthook.dev/).

## Spec discipline

This is SPEC §15.3 rule 2, and [`CLAUDE.md`](CLAUDE.md) spells it out for
AI agents working in the repo. It applies to human contributors too.

**No spec deviation without a §16 entry first.** If part of your change is
genuinely ambiguous against SPEC.md — a silent gap, two sections that
disagree, a judgement call the document has not already made:

1. **Stop.** Do not write the code, and do not edit SPEC.md outside §16.
2. **Append** the question to the SPEC §16 table as a new row, with a
   proposed default and a decision deadline. Commit it as
   `docs(spec): open question — <short slug>`.
3. **Wait** for a maintainer to resolve it. Resolutions are appended to
   §16.1 with a date and a one-line rationale. The original question is
   never rewritten; §16 is an audit trail.
4. **Resume** once the answer is recorded.

These count as deviation:

- Changing a schema field name, type or nullability vs. §4.
- Choosing a different library than the ones named in §11.2, §12.2 or
  Appendix A.
- Skipping, reordering or merging commits from §15.2.
- Changing default values of Appendix A env vars.
- Adding a top-level dependency that the commit body does not justify.
- Adding a top-level directory beyond the §3 layout.
- Advancing to the next module's commit before its §14 acceptance tests
  pass.
- Labelling an `LLM_JUDGE`-only causal edge a "cause" rather than a
  "hypothesis" (§8.1, Appendix C rule 2).
- Emitting a proprietary wire format instead of OTel / OpenInference
  (Appendix C rule 1).
- Putting SQL anywhere outside `packages/hfao/storage/` (Appendix C rule 4).

When in doubt, treat it as deviation and file the §16 entry.

These do not:

- Internal refactors that leave a module's external contract unchanged.
- Comments, docstrings, typo fixes.
- Tests beyond the §14 minimum.
- Tightening types.

## Code rules (SPEC §15.3)

- Acceptance tests pass before the next commit. Never push red.
- Every PR runs the full acceptance suite. No squash-merging across module
  boundaries.
- `pyright --strict` clean for `packages/hfao/` (`make typecheck`).
- No `# type: ignore` without a comment explaining why. No `Any` outside
  the OTLP boundary.
- No new top-level dependencies without justification in the commit body.
  Prefer stdlib, msgspec, duckdb, httpx, opentelemetry-*, huggingface_hub
  and gradio.
- `ruff check .` clean (`make lint`).

## Commits

[Conventional Commits](https://www.conventionalcommits.org/), with the
prefixes and scopes of SPEC Appendix B:

```
<type>(<scope>): <summary>

<body — reference the SPEC section the change implements>
```

- **Types:** `feat`, `fix`, `refactor`, `perf`, `test`, `docs`, `chore`,
  `ci`, `build`.
- **Scopes:** `schema`, `storage`, `ingest`, `sdk`, `mcp`, `cockpit`,
  `console`, `compute`, `integrations`, `auth`, `cli`, `docker`, `helm`,
  `examples`, `docs`, `spec`.

Example: `fix(ingest): return 429 when the buffer is 80% full`, with a body
that cites SPEC §7.3.

## Adding a Tier 2 instrumentor sample

SPEC §16 Q-12 splits framework integrations into two tiers. Tier 1
(LangGraph, OpenAI Agents SDK, Claude Agent SDK, smolagents, raw LLM SDKs)
has per-framework acceptance tests in
`tests/acceptance/test_ac_12_integrations.py`. Tier 2 — CrewAI, AutoGen,
DSPy, LlamaIndex, Haystack, Pydantic AI, Google ADK, AWS Strands, LiteLLM,
MCP-as-instrumentation — is community-maintained and shares one generic
harness: [`tests/acceptance/test_ac_12_tier2_harness.py`](tests/acceptance/test_ac_12_tier2_harness.py).

The harness holds a catalog, `TIER2_CATALOG`, of example spans. For every
entry it checks that:

- `hfao.ingest.normalize.normalize` turns the span into exactly one
  `Observation` with the `type` you declared;
- that observation survives a write to and read from DuckDB with its id,
  type and name intact;
- the framework is listed in `REPLAY_UNSUPPORTED_FRAMEWORKS` and not in
  `REPLAY_SUPPORTED_FRAMEWORKS`
  (`packages/hfao/compute/causal/replay_support.py`), so HFAO never claims
  counterfactual replay for it.

The contract is "submit a span sample": the test functions stay the same,
and you only extend the catalog.

### Steps

1. Capture a span your instrumentor really emits — its name and its
   attributes. The attributes must be OTel GenAI (`gen_ai.*`) or
   OpenInference (`openinference.span.kind`, `input.value`,
   `llm.model_name`, ...); HFAO does not accept proprietary wire formats.
2. Append a `Tier2SpanSample` to `TIER2_CATALOG`:

   ```python
   Tier2SpanSample(
       framework="llama_index",          # one of the Q-12 Tier 2 names
       name="llama_index.query_engine.query",
       attributes={
           "openinference.span.kind": "CHAIN",
           "input.value": "q",
           "output.value": "a",
           "framework": "llama_index",
       },
       expected_type="SPAN",             # the Observation.type you expect
       replay_supported=False,
   ),
   ```

   `expected_type` is the canonical type the normalizer should produce:
   `openinference.span.kind` `LLM` -> `GENERATION`, `RETRIEVER` ->
   `RETRIEVAL`, `CHAIN` -> `SPAN`, `AGENT` -> `AGENT`, `TOOL` -> `TOOL`;
   `gen_ai.operation.name` `chat` -> `GENERATION`, `invoke_agent` ->
   `AGENT`, `execute_tool` -> `TOOL`. The existing catalog entries show
   each case.
3. Run the harness:

   ```bash
   uv run pytest tests/acceptance/test_ac_12_tier2_harness.py -v
   ```

4. If the normalizer produces a different type than your framework's spans
   should map to, that is a normalizer gap. Fix it in
   `packages/hfao/ingest/normalize.py` in the same PR only if SPEC §5
   already defines the mapping; otherwise it is a §16 question.
5. Run `make ac` and open the PR with a commit such as
   `test(integrations): add llama_index query-engine span sample`.

### Frameworks outside the Q-12 list

The harness currently accepts only the ten Tier 2 frameworks named in
SPEC §16 Q-12. A sample for any other framework fails two tests:
`test_tier2_replay_flag_is_honest` (the framework is not in
`REPLAY_UNSUPPORTED_FRAMEWORKS`) and `test_tier2_catalog_covers_q12_set`
(the catalog must equal the Q-12 set exactly). Extending the set of
supported frameworks changes the §12.2 matrix, so it starts with a §16
open question, not with a PR that edits the expected set.

## Reporting what you verified

In PR descriptions and docs, state only what you ran and saw work, and say
plainly what you did not run (for example, anything that needs an API key
or a service you did not start).
