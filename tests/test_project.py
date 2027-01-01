"""Tests for what surrounds the code: the lockfiles and the automatic checks.

Nobody runs these files by hand every day, so a mistake in them stays hidden
until a visitor tries the quick start on another computer, or until the checks on
GitHub quietly stop checking.
"""

import re

import pytest
from packaging.markers import Marker

from seriea.config import PROJECT_ROOT

WORKFLOWS = sorted((PROJECT_ROOT / ".github" / "workflows").glob("*.yml"))
LOCKFILES = ("requirements.txt", "requirements-dev.txt")


def _locked(name: str) -> dict[str, tuple[str, str]]:
    """The packages of a lockfile: the version of each, and on which systems it is needed."""
    text = (PROJECT_ROOT / name).read_text(encoding="utf-8")
    found = re.findall(r"^([\w.-]+)==([^\s;\\]+)(?: ; ([^\\\n]+?))? \\$", text, flags=re.MULTILINE)
    return {package: (version, marker) for package, version, marker in found}


def test_the_lockfiles_work_on_every_system() -> None:
    """A lockfile made for Windows alone cannot be installed elsewhere.

    Some packages are needed on one system only: the terminal of Jupyter is
    ``pywinpty`` on Windows and ``pexpect`` on Linux and macOS. A lockfile for
    everybody lists both, each with its condition.
    """
    locked = _locked("requirements-dev.txt")
    windows = {"sys_platform": "win32", "os_name": "nt"}
    linux = {"sys_platform": "linux", "os_name": "posix"}
    for package, on_windows in (("pywinpty", True), ("pexpect", False)):
        condition = Marker(locked[package][1])
        assert condition.evaluate(windows) is on_windows
        assert condition.evaluate(linux) is not on_windows


@pytest.mark.parametrize("name", LOCKFILES)
def test_every_locked_package_has_its_hashes(name: str) -> None:
    """Without one, ``--require-hashes`` refuses to install anything at all."""
    text = (PROJECT_ROOT / name).read_text(encoding="utf-8")
    entries = re.split(r"^(?=[\w.-]+==)", text, flags=re.MULTILINE)[1:]
    assert len(entries) == len(_locked(name))
    assert [entry.split()[0] for entry in entries if "--hash=sha256:" not in entry] == []


def test_the_two_lockfiles_agree() -> None:
    """Who only runs the project and who develops it use the same versions."""
    development = _locked("requirements-dev.txt")
    for package, (version, _) in _locked("requirements.txt").items():
        assert development[package][0] == version, package


def test_the_automatic_checks_run_everything_a_developer_runs() -> None:
    """The same four commands of docs/development.md, on every pull request."""
    text = (PROJECT_ROOT / ".github" / "workflows" / "checks.yml").read_text(encoding="utf-8")
    for command in ("pytest", "ruff check .", "ruff format --check .", "mypy", "pip-audit"):
        assert command in text, command
    assert "pull_request:" in text


def test_the_workflows_cannot_be_turned_against_the_project() -> None:
    """They may only read the repository, and use nothing that can change under them.

    An action is somebody else's program. Its tag (``v7``) can be moved to other
    code; the fingerprint of a commit cannot. ``pull_request_target`` would give
    the code of a stranger the permissions of the owner.
    """
    assert WORKFLOWS
    for path in WORKFLOWS:
        text = path.read_text(encoding="utf-8")
        assert re.search(r"^permissions:\n  contents: read$", text, flags=re.MULTILINE), path.name
        assert "pull_request_target" not in text
        assert "secrets." not in text
        for action in re.findall(r"uses: (\S+)", text):
            assert re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", action), action
