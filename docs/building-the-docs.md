# Building the docs

The site is built with [MkDocs](https://www.mkdocs.org/) and the Material
theme (SPEC §16 Q-7). The configuration is `mkdocs.yml` in the repository
root; pages live under `docs/`.

There is no Makefile target for the docs. Run the commands below directly.

## Build

MkDocs Material is an optional dependency group named `docs`:

```console
$ uv run --extra docs mkdocs build --strict
```

`--strict` turns every warning (for example a broken link or a missing
anchor) into a failure. The output goes to `site/`, which is
git-ignored.

## Preview

```console
$ uv run --extra docs mkdocs serve
```

serves the site on `http://127.0.0.1:8000` and rebuilds on change.

## Regenerating the reference pages

Two pages are generated from the code and must not be edited by hand:

- `docs/reference/cli.md` — the `--help` output of `hfao` and every
  subcommand;
- `docs/reference/mcp-tools.md` — the tools, resource templates and prompts
  read back from the MCP server object.

Regenerate both after changing `packages/hfao/cli.py` or
`packages/hfao/mcp_server/tools.py`:

```console
$ uv run python docs/_gen/gen_reference.py
```

The generator lives in `docs/_gen/`, which `mkdocs.yml` excludes from the
site.

## Conventions used on this site

- **Run it or say so.** Code samples were executed and their output pasted,
  or are copies of code that was. Each page opens with a "What was run" note;
  anything not run (because it needs an API key, a framework package, Docker,
  or network access) is called out where it appears.
- **Describe the code, cite the spec.** Where behaviour differs from SPEC.md,
  the page says what the code does and
  [Known limitations](known-limitations.md) collects the differences.
- **Hypotheses, not verdicts.** Causal edges from the LLM judge are always
  described as hypotheses (SPEC §8.1, Appendix C).
- **No comparative claims** about other products (SPEC §16 Q-21).

## A note on `uv sync`

`uv run --extra docs …` installs the docs extra into the project environment
for that run. A later `uv sync --extra dev` (which is what `make sync` runs)
removes it again, and the next docs build reinstalls it. That is expected.
