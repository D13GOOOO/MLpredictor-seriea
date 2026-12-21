"""Tests for the table of Serie A clubs' matches in other competitions (``seriea.data.cups``).

A fake Wikipedia serves a handful of articles about the 2010-11 season: the
list of its European articles, a page of the Champions League, one of the
Europa League, the Coppa Italia and the Supercoppa. Every other article is
missing, as many are in reality.
"""

import json
from datetime import UTC, datetime

import pandas as pd
import pytest

from seriea.data.cups import (
    CUP_COLUMNS,
    check_coppa_italia,
    load_cup_matches,
    season_cup_matches,
    update_cup_matches,
    wikipedia_season,
)
from seriea.data.http import HttpClient
from seriea.data.validation import DataValidationError
from seriea.data.wikipedia import page_url, titles_url
from seriea.seasons import Season
from seriea.teams import UnknownTeamError
from tests.helpers import FakeResponse, FakeSession

NOW = datetime(2026, 12, 21, tzinfo=UTC)


def _box(day: str, home: str, score: str, away: str) -> str:
    """A football box as European articles write it, with flags (``Name|CODE``)."""
    (home_name, home_code), (away_name, away_code) = home.split("|"), away.split("|")
    return f"""
{{{{Football box
|date  = {{{{Start date|{day.replace("-", "|")}|df=y}}}}
|team1 = [[{home_name}]] {{{{fbaicon|{home_code}}}}}
|score = {score}
|team2 = {{{{fbaicon|{away_code}}}}} [[{away_name}]]
}}}}
"""


def _plain_box(day: str, home: str, score: str, away: str) -> str:
    """A football box of a domestic article: no flags."""
    return f"""
{{{{football box
|date={day}
|team1=[[{home}]]
|score={score}
|team2=[[{away}]]
}}}}
"""


def _listing(*titles: str) -> FakeResponse:
    body = {"query": {"allpages": [{"title": title} for title in titles]}}
    return FakeResponse(200, json.dumps(body).encode())


def _page(text: str) -> FakeResponse:
    return FakeResponse(200, text.encode())


def _wikipedia_2010() -> dict[str, FakeResponse]:
    """The articles of the fake Wikipedia about 2010-11."""
    champions_league = (
        _box("2010-9-14", "Twente|NED", "2–2", "Inter Milan|ITA")
        + _box("2010-9-15", "Bayern Munich|GER", "2–0", "Roma|ITA")
        + _box("2010-9-15", "Real Madrid|ESP", "2–0", "Ajax|NED")  # no Italian club
    )
    europa_league = _box("2010-9-16", "Napoli|ITA", "0–0", "Utrecht|NED")
    coppa = _plain_box("12 January 2011", "Lazio", "3–1", "Genoa") + _plain_box(
        "8 August 2010", "Virtus Lanciano", "2–1", "Pescina"
    )  # two clubs that never played in Serie A: left out
    supercoppa = _plain_box("21 August 2010", "Internazionale", "3–1", "Roma") + _plain_box(
        "8 August 2009", "Lazio", "2–1", "Inter Milan"
    )  # the previous edition: another season
    super_cup = _box("2010-8-27", "Inter Milan|ITA", "0–2", "Atlético Madrid|ESP")
    return {
        titles_url("2010 UEFA"): _listing("2010 UEFA Super Cup", "2010 UEFA Women's Cup final"),
        titles_url("2010 Supercoppa Italiana"): _listing(
            "2010 Supercoppa Italiana", "2010 Supercoppa Italiana (women)"
        ),
        page_url("2010 UEFA Super Cup"): _page(super_cup),
        # A final with an article of its own, titled by year:
        titles_url("2011 Coppa Italia"): _listing("2011 Coppa Italia final"),
        page_url("2011 Coppa Italia final"): _page(
            _plain_box("29 May 2011", "Inter Milan", "3–1", "Palermo")
        ),
        titles_url("2010–11 UEFA"): _listing(
            "2010–11 UEFA Champions League group stage",
            "2010–11 UEFA Europa League",
            "2010–11 UEFA Women's Champions League",
            "2010–11 UEFA Futsal Cup",
        ),
        page_url("2010–11 UEFA Champions League group stage"): _page(champions_league),
        page_url("2010–11 UEFA Europa League"): _page(europa_league),
        page_url("2010–11 Coppa Italia"): _page(coppa),
        page_url("2010 Supercoppa Italiana"): _page(supercoppa),
    }


def _client(session: FakeSession) -> HttpClient:
    return HttpClient(session=session, min_interval=0.0)  # type: ignore[arg-type]


def test_wikipedia_writes_seasons_with_an_en_dash() -> None:
    """Article titles use "2010–11", and the full year at the turn of the century."""
    assert wikipedia_season(Season(2010)) == "2010–11"
    assert wikipedia_season(Season(1999)) == "1999–2000"


def test_a_season_gives_the_matches_of_italian_clubs_in_every_competition(tmp_path: object) -> None:
    """European matches of Italian clubs, the Coppa and the Supercoppa, with canonical names.

    Articles titled by year are found through Wikipedia's list of titles,
    finals with an article of their own included; women's competitions are
    left out.
    """
    session = FakeSession(_wikipedia_2010())

    cups = season_cup_matches(Season(2010), _client(session), tmp_path, now=NOW)  # type: ignore[arg-type]

    assert list(cups.columns) == CUP_COLUMNS
    rows = cups[["date", "competition", "home_team", "away_team"]].astype(str).values.tolist()
    assert rows == [
        ["2010-08-21", "Supercoppa Italiana", "Inter", "Roma"],
        ["2010-08-27", "UEFA Super Cup", "Inter", "Atlético Madrid"],
        ["2010-09-14", "Champions League", "Twente", "Inter"],
        ["2010-09-15", "Champions League", "Bayern Munich", "Roma"],
        ["2010-09-16", "Europa League", "Napoli", "Utrecht"],
        ["2011-01-12", "Coppa Italia", "Lazio", "Genoa"],
        ["2011-05-29", "Coppa Italia", "Inter", "Palermo"],
    ]
    assert cups["home_goals"].tolist()[:3] == [3, 0, 2]
    asked = [url.lower() for url in session.requested]
    assert not any("women" in url or "futsal" in url for url in asked)


def test_a_season_s_own_articles_keep_matches_played_after_it(tmp_path: object) -> None:
    """COVID pushed the end of 2019-20 into August 2020: those matches stay in 2019-20.

    The date only decides the season of articles titled by year, which two
    seasons read.
    """
    pages = {
        titles_url("2019–20 UEFA"): _listing("2019–20 UEFA Champions League knockout phase"),
        page_url("2019–20 UEFA Champions League knockout phase"): _page(
            _box("2020-8-7", "Juventus|ITA", "2–1", "Lyon|FRA")
        ),
    }

    cups = season_cup_matches(Season(2019), _client(FakeSession(pages)), tmp_path, now=NOW)  # type: ignore[arg-type]

    assert cups[["home_team", "away_team"]].values.tolist() == [["Juventus", "Lyon"]]


def test_a_match_two_seasons_describe_is_kept_once(tmp_path: object) -> None:
    """The 2020 Europa League final is in 2019-20's article and in its own, read by 2020-21."""
    final = _box("2020-8-21", "Sevilla|ESP", "3–2", "Inter Milan|ITA")
    pages = {
        titles_url("2019–20 UEFA"): _listing("2019–20 UEFA Europa League knockout phase"),
        page_url("2019–20 UEFA Europa League knockout phase"): _page(final),
        titles_url("2020 UEFA"): _listing("2020 UEFA Europa League final"),
        page_url("2020 UEFA Europa League final"): _page(final),
    }

    cups = update_cup_matches(
        [Season(2019), Season(2020)],
        data_dir=tmp_path,  # type: ignore[arg-type]
        client=_client(FakeSession(pages)),
        now=NOW,
    )

    assert cups[["home_team", "away_team"]].values.tolist() == [["Sevilla", "Inter"]]


def test_an_unknown_italian_club_in_europe_stops_the_build(tmp_path: object) -> None:
    """Every Italian club in a European cup is a known club: an unknown name is an error."""
    pages = _wikipedia_2010()
    pages[page_url("2010–11 UEFA Europa League")] = _page(
        _box("2010-9-16", "Napoli FC Typo|ITA", "0–0", "Utrecht|NED")
    )

    with pytest.raises(UnknownTeamError, match="Napoli FC Typo"):
        season_cup_matches(Season(2010), _client(FakeSession(pages)), tmp_path, now=NOW)  # type: ignore[arg-type]


def test_italian_wikipedia_fills_a_coppa_italia_without_dates(tmp_path: object) -> None:
    """When the English article has no dated matches, the Italian one is read instead."""
    pages = _wikipedia_2010()
    pages[page_url("2010–11 Coppa Italia")] = _page("{{OneLegResult|Lazio||3–1|Genoa}}")
    pages[page_url("Coppa Italia 2010-2011", language="it")] = _page(
        """
{{Incontro di club
|Giornomese = 12 gennaio
|Anno = 2011
|Squadra 1 = Lazio
|Squadra 2 = Genoa
|Punteggio 1 = 3
|Punteggio 2 = 1
}}
"""
    )

    cups = season_cup_matches(Season(2010), _client(FakeSession(pages)), tmp_path, now=NOW)  # type: ignore[arg-type]

    coppa = cups[cups["competition"] == "Coppa Italia"]
    # Lazio-Genoa from the Italian article; the final from its own article, as before.
    assert coppa[["home_team", "away_team"]].values.tolist() == [
        ["Lazio", "Genoa"],
        ["Inter", "Palermo"],
    ]


def test_update_saves_every_season_and_load_reads_it_back(tmp_path: object) -> None:
    """The table of all seasons is saved once and read back without touching the internet."""
    session = FakeSession(_wikipedia_2010())

    saved = update_cup_matches(
        [Season(2010)],
        data_dir=tmp_path,  # type: ignore[arg-type]
        client=_client(session),
        now=NOW,
    )

    pd.testing.assert_frame_equal(load_cup_matches(tmp_path), saved)  # type: ignore[arg-type]


def test_update_checks_the_coppa_italia_before_saving(tmp_path: object) -> None:
    """Given the Serie A table, a finished season with a club missing from the Coppa fails.

    Nothing is saved then, so a failed build never replaces a good table.
    """
    matches = pd.DataFrame({"season": ["2010-11"], "home_team": ["Lazio"], "away_team": ["Chievo"]})

    with pytest.raises(DataValidationError, match="Chievo"):
        update_cup_matches(
            [Season(2010)],
            matches=matches,
            data_dir=tmp_path,  # type: ignore[arg-type]
            client=_client(FakeSession(_wikipedia_2010())),
            now=NOW,
        )
    with pytest.raises(FileNotFoundError):
        load_cup_matches(tmp_path)  # type: ignore[arg-type]


def test_load_without_an_update_explains_what_to_do(tmp_path: object) -> None:
    with pytest.raises(FileNotFoundError, match="seriea update"):
        load_cup_matches(tmp_path)  # type: ignore[arg-type]


def test_every_serie_a_club_plays_the_coppa_italia() -> None:
    """All Serie A clubs enter the Coppa Italia: one missing means a name or a page was missed."""
    matches = pd.DataFrame(
        {
            "season": ["2010-11"] * 2,
            "home_team": ["Lazio", "Chievo"],
            "away_team": ["Genoa", "Lazio"],
        }
    )
    cups = pd.DataFrame(
        {
            "date": pd.to_datetime(["2011-01-12"]),
            "competition": ["Coppa Italia"],
            "home_team": ["Lazio"],
            "away_team": ["Genoa"],
        }
    )

    with pytest.raises(DataValidationError, match="Chievo"):
        check_coppa_italia(cups, matches, [Season(2010)])

    chievo = pd.DataFrame(
        {
            "date": pd.to_datetime(["2010-11-24"]),
            "competition": ["Coppa Italia"],
            "home_team": ["Chievo"],
            "away_team": ["Pescina"],
        }
    )
    check_coppa_italia(pd.concat([cups, chievo]), matches, [Season(2010)])  # complete: no error
