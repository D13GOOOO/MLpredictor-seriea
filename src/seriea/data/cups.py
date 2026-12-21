"""The matches Serie A clubs play outside Serie A: European cups, Coppa Italia, Supercoppa.

A Serie A club also plays in Europe, in the Coppa Italia and sometimes in
the Supercoppa Italiana or a world club cup. Those matches tire its players
and make its coach rotate them, so their dates are what the fatigue
features of :mod:`seriea.context.fixtures` need. This module builds the table
of them, season by season, from Wikipedia (see :mod:`seriea.data.wikipedia`
and ``docs/cups.md``).

**Which articles.** For each season:

* every English article on that season of the European cups (Champions
  League, UEFA Cup and Europa League, Conference League, Cup Winners' Cup),
  found through Wikipedia's own list of titles, since their titles changed
  over the years; women's, futsal and youth competitions are left out;
* the articles named after a year, for the competitions titled that way
  (Supercoppa Italiana, UEFA Super Cup, Intertoto Cup, the world club cups);
* the English article on the Coppa Italia or, when it gives no dates, the
  Italian one, which has the oldest editions match by match.

Each match is assigned to the season its date falls in, so a match that two
articles describe (a final also shown on the competition's main page) is
kept once.

**Which clubs.** In European articles every club carries a flag; a club
flagged as Italian must be one the project knows (see
:mod:`seriea.teams`), and an unknown name stops the build with the usual
message on how to teach it. Domestic articles have no flags: their clubs keep
the canonical name when they have one and their own name otherwise, and only
matches with at least one known club are kept. As a check that no club was
missed, :func:`check_coppa_italia` verifies that every Serie A club appears
in its season's Coppa Italia, which all of them enter.

The table is saved as ``data/processed/cup_matches.parquet``, one row per
match, and read back with :func:`load_cup_matches`.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from seriea import config
from seriea.data.http import HttpClient
from seriea.data.storage import write_parquet_atomic
from seriea.data.validation import DataValidationError
from seriea.data.wikipedia import (
    fetch_page,
    list_titles,
    parse_italian_match_boxes,
    parse_match_boxes,
)
from seriea.seasons import Season
from seriea.teams import ALIASES, CANONICAL_TEAMS, canonical_teams

log = logging.getLogger(__name__)

FIRST_SEASON = Season(1995)
"""The first season with every competition match by match on Wikipedia.

Before 1995-96 neither edition of Wikipedia dates the Coppa Italia's
matches (see ``docs/cups.md``)."""

COPPA_ITALIA_GAPS = frozenset({Season(2002)})
"""Seasons whose Coppa Italia neither edition of Wikipedia dates match by match.

Their Coppa matches are missing from the table (see ``docs/cups.md``), so
:func:`check_coppa_italia` is not run on them."""

CUP_COLUMNS = ["date", "competition", "home_team", "away_team", "home_goals", "away_goals"]
"""The columns of the table of cup matches."""

CUPS_FILE_NAME = "cup_matches.parquet"

EUROPEAN_COMPETITIONS: dict[str, str] = {
    "UEFA Champions League": "Champions League",
    "UEFA Cup Winners' Cup": "Cup Winners' Cup",
    "UEFA Cup": "UEFA Cup",
    "UEFA Europa League": "Europa League",
    "UEFA Europa Conference League": "Conference League",
    "UEFA Conference League": "Conference League",
}
"""The start of the title of each European cup's articles, and the cup's name in the table.

The order matters: "UEFA Cup Winners' Cup" must be tried before "UEFA Cup"."""

YEAR_COMPETITIONS: dict[str, str] = {
    "Supercoppa Italiana": "Supercoppa Italiana",
    "UEFA Super Cup": "UEFA Super Cup",
    "UEFA Intertoto Cup": "Intertoto Cup",
    "Intercontinental Cup": "Club World Cup",
    "FIFA Club World Cup": "Club World Cup",
}
"""Competitions whose articles are named after a year ("2010 Supercoppa Italiana").

An edition can be played in the calendar year the season starts or ends
in (the Supercoppa has moved between August, December and January), so both
years are read. The Supercoppa's recent articles are named after the season
instead, and that title is read too."""

_LEFT_OUT = re.compile(r"Women|Futsal|Youth|Regions|U-1\d|U-2\d")
"""European articles about other competitions with a similar title."""


def wikipedia_season(season: Season) -> str:
    """The season as Wikipedia's titles write it: "2010–11", but "1999–2000"."""
    end = season.end_year
    short = f"{end % 100:02d}" if end // 100 == season.start_year // 100 else str(end)
    return f"{season.start_year}–{short}"


def cups_path(data_dir: Path = config.DATA_DIR) -> Path:
    """Where the table of cup matches is saved."""
    return config.processed_dir(data_dir) / CUPS_FILE_NAME


def season_cup_matches(
    season: Season,
    client: HttpClient,
    raw_dir: Path,
    *,
    refresh: bool = False,
    now: datetime | None = None,
) -> pd.DataFrame:
    """Every match of a Serie A club outside Serie A in ``season``, from Wikipedia.

    Args:
        season: The season.
        client: The HTTP client to download with.
        raw_dir: The folder of raw downloads, where the articles are cached.
        refresh: If true, download every article again.
        now: The current time (tests use it to simulate a given date).

    Returns:
        One row per match, sorted by date, with the columns of
        :data:`CUP_COLUMNS`. Goals are missing for matches not played yet.

    Raises:
        UnknownTeamError: If a club flagged as Italian in a European article
            is not a known club.
        DownloadError: If Wikipedia cannot be reached.
    """
    label = wikipedia_season(season)

    def read(title: str, language: str = "en") -> str:
        return fetch_page(
            title, season, client, raw_dir, language=language, refresh=refresh, now=now
        )

    parts = []
    for title in list_titles(f"{label} UEFA", season, client, raw_dir, refresh=refresh, now=now):
        competition = _european_competition(title[len(label) + 1 :])
        if competition is not None:
            parts.append(_european(parse_match_boxes(read(title)), competition))

    years = (season.start_year, season.end_year)
    for name, competition in YEAR_COMPETITIONS.items():
        titles = [f"{year} {name}" for year in years]
        if name == "Supercoppa Italiana":
            titles.append(f"{label} {name}")
        for title in titles:
            parts.append(_domestic_or_world(parse_match_boxes(read(title)), competition))

    coppa = parse_match_boxes(read(f"{label} Coppa Italia"))
    if coppa.empty:
        italian_title = f"Coppa Italia {season.start_year}-{season.end_year}"
        coppa = parse_italian_match_boxes(read(italian_title, language="it"))
    parts.append(_domestic_or_world(coppa, "Coppa Italia"))

    table = pd.concat(parts, ignore_index=True)
    in_season = table["date"].map(lambda day: Season.containing(day.date()) == season)
    table = table[in_season.astype(bool)]
    table = table.drop_duplicates(["date", "home_team", "away_team"])
    return table.sort_values(["date", "home_team"], kind="stable").reset_index(drop=True)


def _european_competition(rest_of_title: str) -> str | None:
    """The European cup an article is about, or ``None`` for articles not wanted."""
    if _LEFT_OUT.search(rest_of_title):
        return None
    for start, competition in EUROPEAN_COMPETITIONS.items():
        if rest_of_title == start or rest_of_title.startswith(start + " "):
            return competition
    return None


def _european(boxes: pd.DataFrame, competition: str) -> pd.DataFrame:
    """The matches of Italian clubs in a European article, under their canonical names.

    Raises:
        UnknownTeamError: If a club flagged as Italian is not known.
    """
    table = boxes.copy()
    for side in ("home", "away"):
        italian = (table[f"{side}_country"] == "ITA").fillna(False).astype(bool)
        table.loc[italian, f"{side}_team"] = canonical_teams(table.loc[italian, f"{side}_team"])
    involved = (table["home_country"] == "ITA") | (table["away_country"] == "ITA")
    table = table[involved.fillna(False).astype(bool)]
    return _with_competition(table, competition)


def _domestic_or_world(boxes: pd.DataFrame, competition: str) -> pd.DataFrame:
    """The matches of known clubs in an article without (or with) flags.

    Clubs keep their canonical name when they have one and their own name
    otherwise; a match without any known club is left out.
    """
    table = boxes.copy()
    known = pd.Series(False, index=table.index)
    for side in ("home", "away"):
        names = table[f"{side}_team"].map(_canonical_or_none)
        known |= names.notna()
        table[f"{side}_team"] = names.fillna(table[f"{side}_team"])
    return _with_competition(table[known], competition)


def _canonical_or_none(name: str) -> str | None:
    """The canonical name of a known club, or ``None``."""
    name = name.strip()
    return name if name in CANONICAL_TEAMS else ALIASES.get(name)


def _with_competition(table: pd.DataFrame, competition: str) -> pd.DataFrame:
    """The table in the layout of :data:`CUP_COLUMNS`."""
    table = table.assign(competition=competition)[CUP_COLUMNS]
    # Plain text columns, as they read back from the saved file.
    return table.astype({"competition": str, "home_team": str, "away_team": str})


def update_cup_matches(
    seasons: Iterable[Season],
    *,
    matches: pd.DataFrame | None = None,
    data_dir: Path = config.DATA_DIR,
    client: HttpClient | None = None,
    refresh: bool = False,
    now: datetime | None = None,
) -> pd.DataFrame:
    """Build the table of cup matches of ``seasons``, check it, save it and return it.

    Args:
        seasons: The seasons to include.
        matches: The Serie A match table. When given, the Coppa Italia of
            every finished season (except the known gaps,
            :data:`COPPA_ITALIA_GAPS`) is checked with
            :func:`check_coppa_italia` before anything is saved, so a failed
            build never replaces a good table.
        data_dir: The root data folder (tests use a temporary folder).
        client: The HTTP client to download with (tests pass a fake one).
        refresh: If true, download every article again.
        now: The current time (tests use it to simulate a given date).

    Raises:
        UnknownTeamError, DownloadError: See :func:`season_cup_matches`.
        DataValidationError: If the check fails.
    """
    now = now or datetime.now(tz=UTC)
    seasons = list(seasons)
    client = client or HttpClient()
    raw_dir = config.raw_dir(data_dir)
    parts = [
        season_cup_matches(season, client, raw_dir, refresh=refresh, now=now) for season in seasons
    ]
    table = pd.concat(parts, ignore_index=True)
    if matches is not None:
        current = Season.containing(now.date())
        finished = [s for s in seasons if s < current and s not in COPPA_ITALIA_GAPS]
        check_coppa_italia(table, matches, finished)
    write_parquet_atomic(table, cups_path(data_dir))
    log.info("Saved %d cup matches to %s", len(table), cups_path(data_dir))
    return table


def load_cup_matches(data_dir: Path = config.DATA_DIR) -> pd.DataFrame:
    """Read the table saved by :func:`update_cup_matches`.

    Raises:
        FileNotFoundError: If it has not been built yet.
    """
    path = cups_path(data_dir)
    if not path.exists():
        raise FileNotFoundError(f"No cup matches at {path}: run `seriea update` first")
    return pd.read_parquet(path)


def check_coppa_italia(
    cups: pd.DataFrame, matches: pd.DataFrame, seasons: Iterable[Season]
) -> None:
    """Check that every Serie A club of each of ``seasons`` played in its Coppa Italia.

    All Serie A clubs enter the Coppa Italia, so a club without any match
    there means that its name was not recognised or that an article was
    missed: the check guards the table against both.

    Args:
        cups: The table of cup matches.
        matches: The match table of Serie A.
        seasons: The seasons to check (finished ones: the Coppa of the
            running season may not have reached every club yet).

    Raises:
        DataValidationError: Listing, season by season, the clubs missing.
    """
    coppa = cups[cups["competition"] == "Coppa Italia"]
    coppa_season = coppa["date"].map(lambda day: str(Season.containing(day.date())))
    problems = []
    for season in seasons:
        label = str(season)
        league = matches[matches["season"] == label]
        clubs = set(league["home_team"]) | set(league["away_team"])
        played = coppa[coppa_season == label]
        found = set(played["home_team"]) | set(played["away_team"])
        missing = sorted(clubs - found)
        if missing:
            problems.append(f"{label}: no Coppa Italia match for {', '.join(missing)}")
    if problems:
        raise DataValidationError(problems)
