"""The docs must list every CLI flag, and the guide must not list flags the CLI does not have.

A subcommand is documented in docs/PIPELINES.md unless ``UTILITY_PASSAGES`` says otherwise.
A docs-only pull request runs this file only when it changes a page named in ``TESTED_DOCS``
(.github/workflows/ci.yml): add a page there when a test starts to read it.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pytest

from ltx_pipelines_mlx.cli import _build_parser

DOCS = Path(__file__).resolve().parents[1] / "docs"
GUIDE = "PIPELINES.md"
CLI_REFERENCE = "reference/cli.md"
FLAG_RE = re.compile(r"`(--[a-z0-9][a-z0-9-]*)")

# Utilities share flag names with the pipelines (`--output`, `--height`), so finding a name
# somewhere in the guide proves nothing for them. Each one has its own passage: the page, and
# how the first line of the passage starts. It ends at a blank line or at the next bullet.
UTILITY_PASSAGES = {
    "enhance": (GUIDE, "- **`enhance`**"),
    "info": (GUIDE, "- **`info`**"),
    "slice": (GUIDE, "| `slice` flag |"),
    "train": (CLI_REFERENCE, "Flags for `train`:"),
    "preprocess": (CLI_REFERENCE, "Flags for `preprocess`:"),
}


def _subparsers_action() -> argparse._SubParsersAction:
    parser = _build_parser()
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return action
    raise AssertionError("no subparsers")


def _subparser(name: str) -> argparse.ArgumentParser:
    return _subparsers_action().choices[name]


def all_subcommand_names() -> set[str]:
    """Every subcommand the CLI defines, so that a new one has to be documented too."""
    return set(_subparsers_action().choices)


def parser_flags(subcommand: str) -> set[str]:
    """Long option names of one subcommand, ``--help`` excluded."""
    flags = set()
    for action in _subparser(subcommand)._actions:
        for opt in action.option_strings:
            if opt.startswith("--") and opt != "--help":
                flags.add(opt)
    return flags


def documented_flags(text: str) -> set[str]:
    return set(FLAG_RE.findall(text))


def passage(text: str, start: str) -> str:
    """The lines from the one that begins with ``start`` to a blank line or the next bullet."""
    lines = text.splitlines()
    first = next((i for i, line in enumerate(lines) if line.startswith(start)), None)
    if first is None:
        return ""
    end = first + 1
    while end < len(lines) and lines[end].strip() and not lines[end].startswith("- "):
        end += 1
    return "\n".join(lines[first:end])


@pytest.fixture(scope="module")
def doc_text() -> str:
    return (DOCS / GUIDE).read_text(encoding="utf-8")


@pytest.mark.parametrize("subcommand", sorted(all_subcommand_names()))
def test_every_cli_flag_is_documented(subcommand, doc_text):
    page, where, text = GUIDE, "", doc_text
    if subcommand in UTILITY_PASSAGES:
        page, start = UTILITY_PASSAGES[subcommand]
        where = f", in the passage that starts with {start!r}"
        text = passage((DOCS / page).read_text(encoding="utf-8"), start)
    missing = parser_flags(subcommand) - documented_flags(text)
    assert not missing, f"{subcommand}: flags missing from docs/{page}{where}: {sorted(missing)}"


def test_every_documented_flag_exists(doc_text):
    known = set().union(*(parser_flags(s) for s in all_subcommand_names()))
    unknown = documented_flags(doc_text) - known
    assert not unknown, f"docs/PIPELINES.md mentions flags the CLI does not have: {sorted(unknown)}"


def test_guide_has_the_required_sections(doc_text):
    for heading in ("## Which pipeline?", "## Pipelines", "## Common flags", "## Flags by pipeline"):
        assert heading in doc_text, heading
