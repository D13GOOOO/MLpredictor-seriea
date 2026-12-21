"""Tests for the table of summer squad changes (``seriea.data.squads``).

A fake Italian Wikipedia holds two seasons of a three-club league. In
2009-10 Genoa, Inter and Bari play one league match each against the others;
their articles carry the scorers, plus a cup match and a European match whose
goals must not count. In 2010-11 Bari is gone and Cesena is up from Serie B;
the articles carry the summer transfers:

======  ==============================================  =====================
Club    Summer 2010                                     2009-10 league goals
======  ==============================================  =====================
Genoa   lets Alfa (2 goals) and Beta (1) go, signs      Alfa 2, Beta 1
        Delta (1, from Bari); Zeta's co-ownership is
        renewed (not a move); Epsilon is both signed
        and let go (no move)
Inter   signs Alfa                                      Gamma 3
Cesena  signs Beta, lets Omega go                       (Serie B: unknown)
======  ==============================================  =====================
"""

from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest

from seriea.data import squads
from seriea.data.http import HttpClient
from seriea.data.squads import (
    SQUAD_COLUMNS,
    load_squads,
    navbox_title,
    parse_navbox,
    parse_summer_transfers,
    season_squad_changes,
    update_squads,
)
from seriea.data.validation import DataValidationError
from seriea.data.wikipedia import page_url
from seriea.seasons import Season
from tests.helpers import FakeResponse, FakeSession

NOW = datetime(2026, 12, 21, tzinfo=UTC)
PER_MATCH = squads.MATCHES_PER_SEASON


def _navbox(season: str, serie_a: dict[str, str]) -> str:
    """The navigation box of a season, with its Serie A and a Serie B that must be ignored."""
    clubs = "{{,}}\n".join(f"[[{title}|{label}]]" for label, title in serie_a.items())
    return f"""{{{{Navbox
|name = Calcio in Italia {season}
|group1 = Campionati
|list1 =
[[Serie A {season}|Serie A]]{{{{,}}}}
[[Serie B {season}|Serie B]]

|group4 = Stagioni dei club
|group5 = Serie A
|list5 =
{clubs}

|group6 = Serie B
|list6 =
[[Associazione Calcio Cesena {season}|Cesena]]
}}}}
"""


def _box(day: str, round_: str, home: str, away: str, score: str, scorers: str = "") -> str:
    """An ``{{Incontro di club}}`` box; ``scorers`` holds the ``|Marcatori`` lines."""
    day_month, year = day.rsplit(" ", 1)
    home_goals, away_goals = score.split("-")
    return f"""{{{{Incontro di club
|Giornomese = {day_month}
|Anno = {year}
|Turno = {round_}
|Squadra 1 = {home}
|Squadra 2 = {away}
|Punteggio 1 = {home_goals}
|Punteggio 2 = {away_goals}
{scorers}
}}}}
"""


GENOA_INTER = _box(
    "20 settembre 2009",
    "3ª giornata",
    "Genoa",
    "Inter",
    "2-1",
    "|Marcatori 1 = {{Goal|10}} [[Alfa]]<br/>{{Goal|50}} [[Beta]]\n"
    "|Marcatori 2 = {{Goal|70}} [[Gamma]]",
)
INTER_BARI = _box(
    "4 ottobre 2009",
    "5ª giornata",
    "Inter",
    "Bari",
    "3-0",
    "|Marcatori 1 = {{Goal|1|aut.}} [[Delta]]<br/>{{Goal|20||60}} [[Gamma]]",
)
BARI_GENOA = _box(
    "18 ottobre 2009",
    "7ª giornata",
    "Bari",
    "Genoa",
    "1-1",
    "|Marcatori 1 = {{Goal|5}} [[Delta]]\n|Marcatori 2 = {{Goal|80}} [[Alfa|A.]]",
)
GENOA_CUP = _box(  # a Coppa Italia match: not a league round
    "13 gennaio 2010",
    "Ottavi di finale",
    "Genoa",
    "Lazio",
    "1-0",
    "|Marcatori 1 = [[Alfa]] {{Goal|9}}",
)
GENOA_EUROPE = _box(  # a European group match: a round, but not against a Serie A club
    "17 settembre 2009",
    "1ª giornata",
    "Genoa",
    "Valencia",
    "2-0",
    "|Marcatori 1 = [[Alfa]] {{Goal|9||19}}",
)

MATCHES_2009 = pd.DataFrame(
    {
        "season": ["2009-10"] * 3,
        "home_team": ["Genoa", "Inter", "Bari"],
        "away_team": ["Inter", "Bari", "Genoa"],
        "home_goals": [2, 3, 1],
        "away_goals": [1, 0, 1],
    }
)


def _transfers(heading: str, arrivals: list[str], departures: list[str]) -> str:
    """A "Calciomercato" section: the summer tables, then a winter one that must be ignored."""

    def table(kind: str, rows: list[str]) -> str:
        cells = "".join(
            f"|-\n| A || {row} || {{{{Calcio Milan|N}}}} || ''definitivo''\n" for row in rows
        )
        header = '{| class="wikitable"\n! colspan="4" | ' + kind
        return f"{header}\n|-\n! R. !! Nome !! da !! Modalità\n{cells}|}}\n"

    return (
        "== Calciomercato ==\n"
        f"=== Sessione estiva {heading} ===\n"
        + table("Acquisti", arrivals)
        + table("Cessioni", departures)
        + "=== Sessione invernale ''(dal 3/1 al 31/1)'' ===\n"
        + table("Acquisti", ["[[Gamma]]"])
        + "\n== Risultati ==\n"
    )


def _article(*parts: str) -> str:
    return "{{Torna a|Club}}\n== Rosa ==\n" + "".join(parts)


TITLES_2009 = {
    "Genoa": "Genoa Cricket and Football Club 2009-2010",
    "Inter": "Football Club Internazionale Milano 2009-2010",
    "Bari": "Associazione Sportiva Bari 2009-2010",
}
TITLES_2010 = {
    "Genoa": "Genoa Cricket and Football Club 2010-2011",
    "Inter": "Football Club Internazionale Milano 2010-2011",
    "Cesena": "Associazione Calcio Cesena 2010-2011",
}


def _wikipedia() -> dict[str, FakeResponse]:
    """The fake Italian Wikipedia described at the top of this file."""
    pages = {
        navbox_title(Season(2009)): _navbox("2009-2010", TITLES_2009),
        navbox_title(Season(2010)): _navbox("2010-2011", TITLES_2010),
        TITLES_2009["Genoa"]: _article(GENOA_EUROPE, GENOA_INTER, BARI_GENOA, GENOA_CUP),
        TITLES_2009["Inter"]: _article(GENOA_INTER, INTER_BARI),
        TITLES_2009["Bari"]: _article(INTER_BARI, BARI_GENOA),
        TITLES_2010["Genoa"]: _article(
            _transfers(
                "''(dal 1º/7 al 31/8)''",
                ["[[Delta]]", "[[Zeta]] || x || ''rinnovo compartecipazione''", "[[Epsilon]]"],
                ["[[Alfa]]", "[[Beta|B.]]", "[[Epsilon]]"],
            )
        ),
        TITLES_2010["Inter"]: _article(_transfers("''(dall'1/7 all'1/9)''", ["[[Alfa]]"], [])),
        TITLES_2010["Cesena"]: _article(
            _transfers("(dal 1/7 al 31/8)", ["[[Beta]]"], ["[[Omega]]"])
        ),
    }
    return {
        page_url(title, "it"): FakeResponse(200, text.encode()) for title, text in pages.items()
    }


def _client(pages: dict[str, FakeResponse]) -> HttpClient:
    return HttpClient(session=FakeSession(pages), min_interval=0.0)  # type: ignore[arg-type]


# --- Reading the articles -------------------------------------------------------------------


def test_the_navigation_box_lists_the_serie_a_articles_of_a_season() -> None:
    """The box of each season links every Serie A club's article, under the club's short name."""
    assert navbox_title(Season(2010)) == "Template:Calcio in Italia 2010-2011"
    assert parse_navbox(_navbox("2010-2011", TITLES_2010)) == TITLES_2010


def test_the_summer_tables_give_who_arrived_and_who_left() -> None:
    """Links name the players; renewals of a co-ownership are not moves; winter is ignored."""
    text = _transfers(
        "''(dal 1º/7 al 31/8)''",
        ["[[Delta]]", "[[Zeta]] || x || ''rinnovo compartecipazione''"],
        ["[[Beta|B.]]"],
    )

    found = parse_summer_transfers(text, Season(2010))

    assert found is not None
    assert found.arrivals == frozenset({"Delta"})
    assert found.departures == frozenset({"Beta"})
    assert found.closes == date(2010, 8, 31)


@pytest.mark.parametrize(
    ("heading", "closes"),
    [
        ("''(dall'1/7 all'1/9)''", date(2010, 9, 1)),
        ("''(dal 01/09 al 05/10)''", date(2010, 10, 5)),
        ("(dal 1º luglio al 31 agosto)", date(2010, 8, 31)),
        ("", None),
    ],
)
def test_the_window_s_last_day_is_read_from_its_heading(heading: str, closes: date | None) -> None:
    found = parse_summer_transfers(_transfers(heading, [], []), Season(2010))

    assert found is not None
    assert found.closes == closes


def test_an_article_without_summer_tables_gives_nothing() -> None:
    """No market section, a winter one alone, or one without windows: the summer moves are unknown.

    A section with no subsection may cover the winter too, so it cannot be
    read as the summer's.
    """
    winter_only = (
        "== Calciomercato ==\n=== Sessione invernale ===\n{|\n! colspan=4 | Acquisti\n|}\n"
    )
    no_windows = "== Calciomercato ==\n{|\n! colspan=4 | Acquisti\n|-\n| A || [[Alfa]]\n|}\n"

    assert parse_summer_transfers("== Rosa ==\n== Risultati ==\n", Season(2010)) is None
    assert parse_summer_transfers(winter_only, Season(2010)) is None
    assert parse_summer_transfers(no_windows, Season(2010)) is None


# --- Building the table ---------------------------------------------------------------------


def test_a_season_gives_the_goals_lost_and_brought_by_each_club(tmp_path: Path) -> None:
    """The example at the top of this file, in goals per match."""
    table = season_squad_changes(
        Season(2010),
        _client(_wikipedia()),
        tmp_path,
        matches=MATCHES_2009,
        now=NOW,
    )

    assert list(table.columns) == SQUAD_COLUMNS
    table = table.set_index("team")
    assert table.loc["Genoa", "squad_lost"] == pytest.approx(3 / PER_MATCH)
    assert table.loc["Genoa", "squad_new"] == pytest.approx(1 / PER_MATCH)
    assert table.loc["Inter", "squad_lost"] == 0.0
    assert table.loc["Inter", "squad_new"] == pytest.approx(2 / PER_MATCH)
    assert pd.isna(table.loc["Cesena", "squad_lost"])  # promoted: its scorers played in Serie B
    assert table.loc["Cesena", "squad_new"] == pytest.approx(1 / PER_MATCH)
    assert (table["season"] == "2010-11").all()
    # The most common last day across the clubs (31/8, 1/9, 31/8):
    assert (table["window_closes"] == pd.Timestamp("2010-08-31")).all()


def test_buyouts_count_by_where_the_goals_were_scored(tmp_path: Path) -> None:
    """A club buying out a player it already had gains nothing; selling him on loses his goals.

    Torino bought out Immobile's co-ownership in 2014 and sold him to
    Dortmund in the same summer: he is in both tables, and Torino lost his
    goals. Napoli bought out Cavani's loan in 2011: he was already there, so
    his goals are not new. Here Genoa buys out and sells Alfa (2 goals for
    Genoa) and Inter buys out Gamma (3 goals for Inter).
    """
    pages = _wikipedia()
    pages[page_url(TITLES_2010["Genoa"], "it")] = FakeResponse(
        200,
        _article(
            _transfers(
                "''(dal 1º/7 al 31/8)''", ["[[Delta]]", "[[Alfa]]"], ["[[Alfa]]", "[[Beta]]"]
            )
        ).encode(),
    )
    pages[page_url(TITLES_2010["Inter"], "it")] = FakeResponse(
        200, _article(_transfers("", ["[[Alfa]]", "[[Gamma]]"], [])).encode()
    )

    table = season_squad_changes(
        Season(2010), _client(pages), tmp_path, matches=MATCHES_2009, now=NOW
    ).set_index("team")

    assert table.loc["Genoa", "squad_lost"] == pytest.approx(3 / PER_MATCH)
    assert table.loc["Genoa", "squad_new"] == pytest.approx(1 / PER_MATCH)
    assert table.loc["Inter", "squad_new"] == pytest.approx(2 / PER_MATCH)


def test_a_club_without_summer_tables_is_unknown(tmp_path: Path) -> None:
    pages = _wikipedia()
    pages[page_url(TITLES_2010["Inter"], "it")] = FakeResponse(200, b"== Rosa ==\n")

    table = season_squad_changes(
        Season(2010),
        _client(pages),
        tmp_path,
        matches=MATCHES_2009,
        now=NOW,
    ).set_index("team")

    assert table.loc["Inter", ["squad_lost", "squad_new"]].isna().all()


def test_a_club_whose_scorers_do_not_add_up_loses_its_squad_lost(tmp_path: Path) -> None:
    """Genoa scored 3 goals by our table, 9 by this one: its scorers are incomplete."""
    matches = MATCHES_2009.assign(home_goals=[8, 3, 1])

    table = season_squad_changes(
        Season(2010),
        _client(_wikipedia()),
        tmp_path,
        matches=matches,
        now=NOW,
    ).set_index("team")

    assert pd.isna(table.loc["Genoa", "squad_lost"])
    assert table.loc["Genoa", "squad_new"] == pytest.approx(1 / PER_MATCH)


def test_too_many_clubs_that_do_not_add_up_stop_the_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Many incomplete clubs in one season mean the articles are no longer read correctly."""
    monkeypatch.setattr(squads, "MAX_INCOMPLETE_CLUBS", 0)
    matches = MATCHES_2009.assign(home_goals=[8, 3, 1])

    with pytest.raises(DataValidationError, match="Genoa"):
        season_squad_changes(
            Season(2010),
            _client(_wikipedia()),
            tmp_path,
            matches=matches,
            now=NOW,
        )


def test_update_saves_every_season_and_load_reads_it_back(tmp_path: Path) -> None:
    saved = update_squads(
        [Season(2010)],
        matches=MATCHES_2009,
        data_dir=tmp_path,
        client=_client(_wikipedia()),
        now=NOW,
    )

    pd.testing.assert_frame_equal(load_squads(tmp_path), saved)
    assert len(saved) == 3


def test_load_without_an_update_explains_what_to_do(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="seriea update"):
        load_squads(tmp_path)
