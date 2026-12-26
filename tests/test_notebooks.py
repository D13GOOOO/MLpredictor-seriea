"""Tests for the guided analyses in ``notebooks/``.

A notebook is saved together with its results, so it can go wrong in ways
ordinary code cannot: cells run out of order show numbers the code above
them does not produce, a forgotten error stays on the page for everyone to
read, and a warning may give away the folders of the author's computer. The
tests here read the saved files and look for all of this, in no time.

Whether the notebooks still *run* is another matter: it takes the real data
and some minutes. That test is opt-in: ``pytest -m notebooks``.
"""

import json
from typing import Any

import pytest

from seriea.config import PROJECT_ROOT
from seriea.data.fixtures import CREDIT

FOLDER = PROJECT_ROOT / "notebooks"
NAMES = ["01_data.ipynb", "02_models.ipynb", "03_evaluation.ipynb", "04_simulation.ipynb"]

MAX_BYTES = 1_500_000
"""GitHub stops showing notebooks that are too heavy; these should be far lighter."""


def _read(name: str) -> dict[str, Any]:
    """A notebook as saved: a notebook file is JSON."""
    content: dict[str, Any] = json.loads((FOLDER / name).read_text(encoding="utf-8"))
    return content


def _code_cells(name: str) -> list[dict[str, Any]]:
    return [cell for cell in _read(name)["cells"] if cell["cell_type"] == "code"]


def test_every_notebook_is_known_and_introduced_in_the_readme() -> None:
    """No notebook is left out of these tests, nor out of sight of the visitors."""
    assert sorted(path.name for path in FOLDER.glob("*.ipynb")) == NAMES
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert [name for name in NAMES if f"notebooks/{name}" not in readme] == []


@pytest.mark.parametrize("name", NAMES)
def test_the_saved_results_come_from_one_run_from_top_to_bottom(name: str) -> None:
    """The cells are numbered 1, 2, 3...: what is shown is what the code gives."""
    counts = [cell["execution_count"] for cell in _code_cells(name)]
    assert counts == list(range(1, len(counts) + 1))


@pytest.mark.parametrize("name", NAMES)
def test_no_error_or_warning_is_left_on_the_page(name: str) -> None:
    """Neither a failed cell nor anything written to the error stream."""
    outputs = [output for cell in _code_cells(name) for output in cell["outputs"]]
    assert outputs, "a notebook saved without its results shows nothing on GitHub"
    assert [output for output in outputs if output["output_type"] == "error"] == []
    assert [output for output in outputs if output.get("name") == "stderr"] == []


@pytest.mark.parametrize("name", NAMES)
def test_nothing_personal_is_saved(name: str) -> None:
    """No path of the computer it was run on, and no more weight than needed."""
    path = FOLDER / name
    text = path.read_text(encoding="utf-8")
    leaks = [where for where in (":\\\\", "/home/", "/Users/") if where in text]
    assert leaks == []
    assert path.stat().st_size < MAX_BYTES


@pytest.mark.parametrize("name", NAMES)
def test_the_sealed_matches_stay_sealed(name: str) -> None:
    """Every notebook that reads the matches leaves out those of the final check.

    The commands do it by themselves (``seriea.evaluation.holdout``); a
    notebook has to remember, and this test remembers for it.
    """
    code = "\n".join("".join(cell["source"]) for cell in _code_cells(name))
    assert "load_matches()" in code
    assert "seal(load_matches())" in code


@pytest.mark.parametrize("name", NAMES)
def test_every_notebook_opens_with_its_author_and_a_summary(name: str) -> None:
    """Who wrote it, what it is about, how it works, what comes out: before anything else."""
    first = _read(name)["cells"][0]
    text = "".join(first["source"])
    assert first["cell_type"] == "markdown"
    assert "**Author:** Diego Guerini" in text
    parts = ["## In short", "**What it is about.**", "**How it works.**", "**What comes out.**"]
    assert [part for part in parts if part not in text] == []


@pytest.mark.parametrize("name", NAMES)
def test_every_notebook_closes_with_its_sources(name: str) -> None:
    """The last thing on the page is where data and methods come from, and whose work it is."""
    last = _read(name)["cells"][-1]
    text = "".join(last["source"])
    assert last["cell_type"] == "markdown"
    assert text.startswith("## Sources")
    parts = ["**Data**", "**Methods**", "**Software**", "football-data.co.uk", "Understat"]
    parts += ["Internet Archive", "Diego Guerini", "../LICENSE"]
    if "load_fixtures" in "".join("".join(cell["source"]) for cell in _code_cells(name)):
        parts.append(CREDIT)  # the wording football-data.org asks for
    assert [part for part in parts if part not in text] == []


@pytest.mark.notebooks
@pytest.mark.parametrize("name", NAMES)
def test_the_notebook_still_runs(name: str) -> None:
    """Run every cell on the real data; an error in any of them fails the test."""
    import nbformat
    from nbclient import NotebookClient

    notebook = nbformat.read(FOLDER / name, as_version=4)  # type: ignore[no-untyped-call]
    NotebookClient(notebook, timeout=900, kernel_name="python3").execute()
