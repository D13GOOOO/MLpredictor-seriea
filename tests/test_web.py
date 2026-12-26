"""Tests for the web app (``seriea.web``).

Streamlit can run a page without a browser and hand back what it shows
(``AppTest``). The pages are given a small made-up league in place of the
real data, so these tests check what the app adds to the package: that every
page opens, shows the right match or team, says who made it and where the
data come from, and explains what to do when something is missing.
"""

import re
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from seriea import cli
from seriea.data.fixtures import CREDIT
from seriea.web import data, server
from tests.helpers import synthetic_league

PAGES = ["next_round", "season", "teams", "about"]

NOW = pd.Timestamp("2012-10-17 08:00", tz="UTC")
"""In the last season of the made-up league, with ten matches still to be played."""


@pytest.fixture(autouse=True)
def league(monkeypatch: pytest.MonkeyPatch) -> pd.DataFrame:
    """The made-up league in place of the real data, and a day of its last season as today."""
    whole = synthetic_league(seasons=3)
    played = whole[whole["date"] < NOW.tz_localize(None).normalize()]
    season = whole[whole["season"] == "2012-13"]
    fixtures = season[["season", "home_team", "away_team"]].assign(
        round=range(len(season)),
        kickoff=season["date"].dt.tz_localize("UTC") + pd.Timedelta(hours=18),
        confirmed=True,
    )
    fixtures["round"] //= 2
    fixtures["finished"] = fixtures["kickoff"] < NOW

    def no_lineups() -> pd.DataFrame:
        raise FileNotFoundError("no line-ups")

    monkeypatch.setattr(data, "load_matches", lambda: played)
    monkeypatch.setattr(data, "load_fixtures", lambda: fixtures.reset_index(drop=True))
    monkeypatch.setattr(data, "load_lineups", no_lineups)
    monkeypatch.setattr(data, "now", lambda: NOW)
    monkeypatch.setattr(data, "SIMULATIONS", 200)
    data.forget()
    return played


def _script(name: str) -> None:
    """The program Streamlit runs for one page: it may only use what it imports itself."""
    from seriea.web import pages

    getattr(pages, name)()


def _open(name: str) -> AppTest:
    """Open a page and make sure that it had nothing to complain about."""
    page = AppTest.from_function(_script, args=(name,), default_timeout=60).run()
    assert not page.exception
    return page


def _text(page: AppTest) -> str:
    """Everything the page says in words."""
    blocks: list[Any] = list(page.get("html"))
    words = [re.sub(r"<[^>]+>", " ", block.proto.body) for block in blocks]
    return re.sub(r"\s+", " ", " ".join(words))


def _titles(page: AppTest) -> list[str]:
    """The main headings: a page must have exactly one."""
    blocks: list[Any] = list(page.get("html"))
    found = [re.findall(r"<h1[^>]*>(.*?)</h1>", block.proto.body, re.DOTALL) for block in blocks]
    return [title for titles in found for title in titles]


@pytest.mark.parametrize("name", PAGES)
def test_every_page_explains_itself_and_names_author_and_sources(name: str) -> None:
    """Like the notebooks: a few words at the top, author and sources at the bottom."""
    page = _open(name)
    text = _text(page)
    assert len(_titles(page)) == 1
    assert "Diego Guerini" in text
    assert "football-data.co.uk" in text and CREDIT in text
    assert "betting advice" in text


def test_the_authors_of_the_figures_are_credited() -> None:
    """Their license asks for it. The page also says that the emblems are not the real crests."""
    text = _text(_open("about"))
    assert "Lorc" in text and "Delapouite" in text and "CC BY 3.0" in text
    assert "not the official crests" in text


def test_the_whole_app_opens_on_the_next_round() -> None:
    """The program that ``seriea web`` starts, with its menu."""
    page = AppTest.from_file(str(server.APP), default_timeout=60).run()
    assert not page.exception
    assert _titles(page) == ["Round 10"]


def test_the_next_round_shows_the_forecasts_and_the_scores_of_a_match() -> None:
    """Every match is a row; choosing one shows its scores beside the list."""
    page = _open("next_round")
    assert len(page.button) == 2
    assert _text(page).count("Goals expected") == 1

    before = _text(page)
    page.button[1].click().run()
    assert not page.exception
    assert _text(page) != before
    assert _text(page).count("Goals expected") == 1


def test_opening_a_page_records_nothing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Only ``seriea predict`` writes in the record: looking must leave no trace."""
    from seriea import record

    def forbidden(*args: object, **kwargs: object) -> int:
        raise AssertionError("the web app must not write forecasts")

    monkeypatch.setattr(record, "record_forecasts", forbidden)
    monkeypatch.setattr(record, "write_bytes_atomic", forbidden)
    for name in PAGES:
        _open(name)


def test_the_season_page_shows_every_team() -> None:
    """The six teams of the league, in the table and in the grid of the places."""
    text = _text(_open("season"))
    for team in "ABCDEF":
        assert text.count(f"Team {team}") >= 2
    assert "Relegation" in text


def test_at_most_four_teams_can_be_compared() -> None:
    """The chart has four colours, so the choice stops there."""
    page = _open("teams")
    choice = page.multiselect[0]
    assert choice.proto.max_selections == 4
    choice.set_value(["Team A", "Team F"]).run()
    assert not page.exception


def test_without_the_data_the_app_says_what_to_do(monkeypatch: pytest.MonkeyPatch) -> None:
    """Someone who has just installed the project sees a sentence, not a traceback."""

    def missing() -> pd.DataFrame:
        raise FileNotFoundError("run `seriea update` first")

    monkeypatch.setattr(data, "load_matches", missing)
    monkeypatch.setattr(data, "load_fixtures", missing)
    for name in ("next_round", "season", "teams"):
        page = _open(name)
        assert "seriea update" in _text(page)
        assert "Diego Guerini" in _text(page)


def test_a_finished_season_is_not_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """In summer there is nothing to forecast, and the pages say so."""
    whole = synthetic_league(seasons=3)
    monkeypatch.setattr(data, "load_matches", lambda: whole)
    fixtures = data.fixtures().assign(finished=True)
    monkeypatch.setattr(data, "load_fixtures", lambda: fixtures)
    data.forget()  # the tables read a moment ago
    for name in ("next_round", "season"):
        assert "The season is over" in _text(_open(name))


def test_missing_results_are_announced(monkeypatch: pytest.MonkeyPatch) -> None:
    """A match that is over but not in the table makes the forecasts older than they look."""
    fixtures = data.fixtures()
    late = fixtures.index[~fixtures["finished"]][0]
    fixtures.loc[late, "finished"] = True
    monkeypatch.setattr(data, "load_fixtures", lambda: fixtures)
    data.forget()  # the tables read a moment ago
    assert "1 match already played is not in the data yet" in _text(_open("next_round"))


def test_the_server_only_listens_to_this_computer(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Streamlit would listen to the whole network, report its use and ask for an email.

    On a computer with a coding assistant it would even offer, on the page, to
    install files for it in the user's folder. ``seriea web`` turns all of it
    off, whatever the user's own settings are. The welcome message goes too,
    so the command gives the address itself.
    """
    started: list[list[str]] = []
    monkeypatch.setattr(server, "_streamlit", started.append)
    assert cli.main(["web", "--port", "8600"]) == 0
    (options,) = started
    assert options[:2] == ["run", str(server.APP)]
    assert {
        "--server.address=127.0.0.1",
        "--server.port=8600",
        "--browser.gatherUsageStats=false",
        "--server.showEmailPrompt=false",
        "--logger.hideWelcomeMessage=true",
    } <= set(options)
    assert "http://127.0.0.1:8600" in capsys.readouterr().out


def test_without_streamlit_the_command_says_how_to_install_it(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Streamlit is an optional dependency: the command line works without it."""

    def absent(options: list[str]) -> None:
        raise ModuleNotFoundError("No module named 'streamlit'", name="streamlit")

    monkeypatch.setattr(server, "_streamlit", absent)
    assert cli.main(["web"]) == 1
    assert "requirements-dev.txt" in caplog.text
