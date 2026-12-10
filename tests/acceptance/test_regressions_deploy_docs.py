"""Regressions for the deployment artefacts, packaging metadata and docs.

Each test here failed against the tree it was written for and passes after
the matching fix. See the commit that introduced each test for the SPEC
section it cites.
"""

from __future__ import annotations

import ast
import importlib.util
import re
import sys
from functools import cache
from importlib.metadata import distributions
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PKG = REPO / "packages" / "hfao"


# --------------------------------------------------------------------------- #
# Packaging: every module-level third-party import is a declared dependency
# --------------------------------------------------------------------------- #


def _normalize(dist: str) -> str:
    return re.sub(r"[-_.]+", "-", dist).lower()


def _declared_runtime_dists() -> set[str]:
    # tomllib is 3.11+; requires-python is >=3.10, so read the array by hand.
    text = (REPO / "pyproject.toml").read_text()
    block = re.search(r"^dependencies = \[(.*?)^\]", text, re.MULTILINE | re.DOTALL)
    assert block is not None, "pyproject.toml: [project].dependencies not found"
    reqs = re.findall(r'^\s*"([A-Za-z0-9_.\-]+)', block.group(1), re.MULTILINE)
    assert reqs, "pyproject.toml: empty dependency list"
    return {_normalize(r) for r in reqs}


@cache
def _file_owner_index() -> dict[str, str]:
    """Absolute installed file path -> owning distribution name."""
    index: dict[str, str] = {}
    for dist in distributions():
        name = dist.metadata["Name"]
        for f in dist.files or ():
            index[str(Path(dist.locate_file(f)).resolve())] = _normalize(name)
    return index


def _owning_dist(module: str) -> str | None:
    """Distribution that ships ``module`` (handles namespace packages such as
    ``google.protobuf`` and ``opentelemetry.proto``)."""
    parts = module.split(".")
    for depth in range(len(parts), 0, -1):
        try:
            spec = importlib.util.find_spec(".".join(parts[:depth]))
        except ModuleNotFoundError:  # ``from pkg import attr``: attr is no module
            continue
        if spec is None or spec.origin in (None, "namespace"):
            continue
        return _file_owner_index().get(str(Path(spec.origin).resolve()))
    return None


def _module_level_imports(path: Path) -> set[str]:
    """Imports executed when the module is imported: top-level statements
    only (function bodies and ``try: ... except ImportError`` guards are
    lazy/optional by construction). ``from pkg import name`` yields
    ``pkg.name`` so namespace packages (``from opentelemetry import trace``)
    resolve to the distribution that ships the submodule."""
    tree = ast.parse(path.read_text())
    mods: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            mods.update(f"{node.module}.{a.name}" for a in node.names)
    return {
        m
        for m in mods
        if m.split(".")[0] not in sys.stdlib_module_names and m.split(".")[0] != "hfao"
    }


def test_every_module_level_import_is_a_declared_dependency() -> None:
    """A clean ``pip install hfao`` crashed on ``import zstandard``: the code
    imported zstandard, typer, rich, starlette, jwt and google.protobuf
    directly but pyproject only got them transitively (§15.3 rule 7)."""
    declared = _declared_runtime_dists()
    undeclared: list[str] = []
    for path in sorted(PKG.rglob("*.py")):
        for mod in sorted(_module_level_imports(path)):
            owner = _owning_dist(mod)
            assert owner is not None, f"{path}: cannot resolve installed module {mod!r}"
            if owner not in declared:
                undeclared.append(f"{path.relative_to(REPO)}: {mod} (from {owner})")
    assert not undeclared, (
        "imported at module level but not in [project.dependencies]:\n  "
        + "\n  ".join(undeclared)
    )
