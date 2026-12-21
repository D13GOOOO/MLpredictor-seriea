"""The matches Serie A clubs play outside Serie A: European cups, Coppa Italia, Supercoppa.

A Serie A club also plays in Europe, in the Coppa Italia and sometimes in
the Supercoppa Italiana or a world club cup. Those matches tire its players
and make its coach rotate them, so their dates are what the fatigue
features of :mod:`seriea.context.fixtures` need. This module builds the table
of them, season by season, from Wikipedia (see :mod:`seriea.data.wikipedia`
and ``docs/cups.md``).

**Which articles.** Titles changed over the years ("knockout stage" became
"knockout phase", qualifying rounds were split over several articles, finals
got articles of their own), so instead of guessing them the module asks
Wikipedia for the list of titles starting with the season ("2010–11 UEFA")
and with each of its two years ("2010 UEFA", "2011 Coppa Italia": the
Supercoppa, the UEFA Super Cup, the world club cups and the finals are
titled by year), and reads every article of the competitions in
:data:`COMPETITIONS`, leaving out women's, youth and lower-league ones. The
season's own article on the Coppa Italia is read in English or, when that
gives no dates, in Italian, which has the oldest editions match by match.

Each match is assigned to the season its date falls in, so a match that two
articles describe (a final also shown on the competition's main page) is
kept once.

**Which clubs.** European articles flag every club with its country. A
club flagged as Italian must be one the project knows (see
:mod:`seriea.teams`), and an unknown name stops the build with the usual
message on how to teach it. Clubs without a flag (domestic articles) keep
the canonical name when they have one and their own name otherwise; clubs
flagged as foreign keep their own name. Only matches with at least one
Italian or known club are kept. As a check that no club was missed,
:func:`check_coppa_italia` verifies that every Serie A club appears in its
season's Coppa Italia, which all of them enter.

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

COPPA_ITALIA_GAP_SEASONS = frozenset({Season(2002)})
"""Seasons whose Coppa Italia neither edition of Wikipedia dates match by match.

Their Coppa matches are missing from the table (see ``docs/cups.md``), so
:func:`check_coppa_italia` is not run on them."""

COPPA_ITALIA_GAP_CLUBS: dict[Season, frozenset[str]] = {Season(2005): frozenset({"Messina"})}
"""Clubs whose Coppa Italia match neither edition of Wikipedia describes, by season."""

CUP_COLUMNS = ["date", "competition", "home_team", "away_team", "home_goals", "away_goals"]
"""The columns of the table of cup matches."""

CUPS_FILE_NAME = "cup_matches.parquet"

COMPETITIONS: dict[str, str] = {
    "UEFA Champions League": "Champions League",
    "UEFA Cup Winners' Cup": "Cup Winners' Cup",
    "UEFA Cup": "UEFA Cup",
    "UEFA Europa League": "Europa League",
    "UEFA Europa Conference League": "Conference League",
    "UEFA Conference League": "Conference League",
    "UEFA Super Cup": "UEFA Super Cup",
    "UEFA Intertoto Cup": "Intertoto Cup",
    "Supercoppa Italiana": "Supercoppa Italiana",
    "Coppa Italia": "Coppa Italia",
    "Intercontinental Cup": "Club World Cup",
    "FIFA Club World Cup": "Club World Cup",
}
"""The start of the title of each competition's articles (after the season
or the year), and the competition's name in the table.

The order matters: "UEFA Cup Winners' Cup" must be tried before "UEFA Cup"."""

SEASON_PREFIXES = ("UEFA", "Supercoppa Italiana")
"""The titles listed after the season ("2010–11 UEFA ..."); the Coppa Italia's
own article is read apart (see the module's description)."""

YEAR_PREFIXES = (
    "UEFA",
    "Supercoppa Italiana",
    "Coppa Italia",
    "Intercontinental Cup",
    "FIFA Club World Cup",
)
"""The titles listed after each of the season's two years ("2011 Coppa Italia final")."""

_LEFT_OUT = re.compile(
    r"women|futsal|youth|regions|primavera|serie c|serie d|lega pro|dilettanti"
    r"|u-\d\d|under-\d\d",
    re.IGNORECASE,
)
"""Articles about other competitions with a similar title."""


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

    heads = [label] * len(SEASON_PREFIXES) + [
        str(year) for year in (season.start_year, season.end_year) for _ in YEAR_PREFIXES
    ]
    prefixes = [*SEASON_PREFIXES, *YEAR_PREFIXES, *YEAR_PREFIXES]
    # Matches of the season's own articles belong to it whatever their date
    # (COVID pushed the end of 2019-20 into August 2020); those of articles
    # titled by year, which two seasons read, belong to it only if their date
    # falls in it.
    own = [_empty_table()]
    by_year = [_empty_table()]
    for head, prefix in zip(heads, prefixes, strict=True):
        listed = list_titles(f"{head} {prefix}", season, client, raw_dir, refresh=refresh, now=now)
        for title in listed:
            competition = _competition(title[len(head) + 1 :])
            if competition is not None:
                found = _known_clubs(parse_match_boxes(read(title)), competition)
                (own if head == label else by_year).append(found)

    coppa = parse_match_boxes(read(f"{label} Coppa Italia"))
    if coppa.empty:
        italian_title = f"Coppa Italia {season.start_year}-{season.end_year}"
        coppa = parse_italian_match_boxes(read(italian_title, language="it"))
    own.append(_known_clubs(coppa, "Coppa Italia"))

    dated = pd.concat(by_year, ignore_index=True)
    in_season = dated["date"].map(lambda day: Season.containing(day.date()) == season)
    table = pd.concat([*own, dated[in_season.astype(bool)]], ignore_index=True)
    table = table.drop_duplicates(["date", "home_team", "away_team"])
    return table.sort_values(["date", "home_team"], kind="stable").reset_index(drop=True)


def _empty_table() -> pd.DataFrame:
    """A table of cup matches without rows, with the columns and types of a full one."""
    return _known_clubs(parse_match_boxes(""), "")


def _competition(rest_of_title: str) -> str | None:
    """The competition an article is about, or ``None`` for articles not wanted."""
    if _LEFT_OUT.search(rest_of_title):
        return None
    for start, competition in COMPETITIONS.items():
        if rest_of_title == start or rest_of_title.startswith(start + " "):
            return competition
    return None


def _known_clubs(boxes: pd.DataFrame, competition: str) -> pd.DataFrame:
    """The matches of Italian or known clubs in an article, under their canonical names.

    A club flagged as Italian must be known; a club without a flag takes its
    canonical name if it has one; a club flagged as foreign keeps its name.

    Raises:
        UnknownTeamError: If a club flagged as Italian is not known.
    """
    table = boxes.copy()
    involved = pd.Series(False, index=table.index)
    for side in ("home", "away"):
        country = table[f"{side}_country"]
        italian = (country == "ITA").fillna(False).astype(bool)
        unflagged = country.isna().to_numpy()
        table.loc[italian, f"{side}_team"] = canonical_teams(table.loc[italian, f"{side}_team"])
        known = table[f"{side}_team"].map(_canonical_or_none).where(unflagged)
        table[f"{side}_team"] = known.fillna(table[f"{side}_team"])
        involved |= italian | known.notna()
    return _with_competition(table[involved], competition)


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
            :data:`COPPA_ITALIA_GAP_SEASONS`) is checked with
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
    # A match two seasons describe (a final played in August, in the season's
    # article and in its own, titled by year) is kept once.
    table = table.drop_duplicates(["date", "home_team", "away_team"], ignore_index=True)
    if matches is not None:
        current = Season.containing(now.date())
        finished = [s for s in seasons if s < current and s not in COPPA_ITALIA_GAP_SEASONS]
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
    missed: the check guards the table against both. The clubs of
    :data:`COPPA_ITALIA_GAP_CLUBS`, known to be missing, are excused.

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
        missing = sorted(clubs - found - COPPA_ITALIA_GAP_CLUBS.get(season, frozenset()))
        if missing:
            problems.append(f"{label}: no Coppa Italia match for {', '.join(missing)}")
    if problems:
        raise DataValidationError(problems)
