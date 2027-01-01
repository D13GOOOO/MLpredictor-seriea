"""Tests for the documents: README.md and the ``docs`` folder.

Whether a text is clear is for people to say. But a link that leads nowhere, a
module missing from the map of the project or a command that no longer exists are
mistakes a test can find, and they creep in every time something changes name.
"""

import argparse
import re
from pathlib import Path

import pytest

from seriea import cli
from seriea.config import PROJECT_ROOT

README = PROJECT_ROOT / "README.md"
DOCUMENTS = [README, *sorted((PROJECT_ROOT / "docs").glob("*.md"))]
PACKAGE = PROJECT_ROOT / "src" / "seriea"


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _headings(path: Path) -> set[str]:
    """The addresses GitHub gives to the headings of a document."""
    text = re.sub(r"^```.*?^```", "", _text(path), flags=re.MULTILINE | re.DOTALL)
    titles = re.findall(r"^#+ (.+)$", text, flags=re.MULTILINE)
    return {re.sub(r"[^\w\- ]", "", title.lower()).strip().replace(" ", "-") for title in titles}


@pytest.mark.parametrize("path", DOCUMENTS, ids=lambda path: path.name)
def test_every_link_inside_the_project_leads_somewhere(path: Path) -> None:
    """To a file that exists and, after the ``#``, to one of its headings."""
    broken = []
    for target in re.findall(r"\]\(([^)\s]+)\)", _text(path)):
        if re.match(r"https?:|mailto:", target):
            continue
        name, _, heading = target.partition("#")
        found = (path.parent / name) if name else path
        if not found.exists() or (heading and heading not in _headings(found)):
            broken.append(target)
    assert broken == []


def _layout() -> str:
    """The map of the project in the README."""
    return _text(README).split("## Project layout")[1].split("## Results so far")[0]


def test_the_map_of_the_project_is_complete() -> None:
    """Every module and every document has its line in the README."""
    layout = _layout()
    modules = {path.name for path in PACKAGE.rglob("*.py")} - {"__init__.py", "__main__.py"}
    documents = {path.name for path in DOCUMENTS} - {"README.md"}
    assert sorted(name for name in modules | documents if f" {name} " not in layout) == []


def test_the_map_of_the_project_names_nothing_that_is_gone() -> None:
    """A module renamed or deleted leaves its old line behind."""
    existing = {path.name for path in [*PACKAGE.rglob("*.py"), *DOCUMENTS]}
    assert sorted(set(re.findall(r"[\w-]+\.(?:py|md)\b", _layout())) - existing) == []


def _commands() -> set[str]:
    """The commands ``seriea`` really has."""
    for action in cli.build_parser()._actions:
        if isinstance(action, argparse._SubParsersAction):
            return set(action.choices)
    raise AssertionError("no commands")


def test_every_command_in_the_documents_exists() -> None:
    """Nobody should type what a document says and be told it is not a command."""
    unknown = {
        (path.name, command)
        for path in DOCUMENTS
        for command in re.findall(r"(?:`|^)seriea ([a-z][a-z-]+)", _text(path), flags=re.MULTILINE)
        if command not in _commands()
    }
    assert unknown == set()
