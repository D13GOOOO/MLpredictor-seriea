"""Who left each Serie A club in the summer, who joined it, and the goals they took or brought.

The models judge a team by its results, so at the start of a season they
still see last season's team. This module measures what the summer transfer
market changed, from the only free source of player information that covers
every season: Italian Wikipedia's article on each club's season (see
``docs/squads.md``).

**The articles.** Each season's navigation box (``Template:Calcio in Italia
2010-2011``) links the article of every Serie A club. An article describes
every match of the club in an ``{{Incontro di club}}`` box, with its scorers
(read by :func:`seriea.data.wikipedia.parse_italian_goals`), and the summer
transfer window in a "Calciomercato" section, with a table of arrivals
(*Acquisti*) and one of departures (*Cessioni*); the section's heading gives
the window's dates.

**The measures**, for each club of a season, in goals per match:

``squad_lost``
    The league goals scored last season for the club by the players it let
    go in the summer.
``squad_new``
    The league goals scored last season in Serie A, for other clubs, by the
    players it signed in the summer and kept.

A player is named by the article his name links to, which is the same in
every article whatever label is shown. Goals count by where they were
scored: a club that buys out a player it already had (Napoli and Cavani in
2011) gains nothing, and one that buys him out and sells him on in the same
summer (Torino and Immobile in 2014) loses his goals. The renewal of a
co-ownership (*rinnovo*) is not a move. A measure that cannot be known is missing: both
when the article has no summer tables, ``squad_lost`` when the club was not
in Serie A last season or its scorers do not add up (see below).

**Checks.** The goals of each club's scorers, plus the own goals in its
favour, must add up to the goals in our match table. A club more than
:data:`GOALS_TOLERANCE` off is incomplete; more than
:data:`MAX_INCOMPLETE_CLUBS` in a season means the articles are no longer
read correctly, and the build stops.

The table is saved as ``data/processed/squad_changes.parquet``, one row per
club and season, and read back with :func:`load_squads`.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from collections.abc import Callable, Iterable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import NamedTuple

import pandas as pd

from seriea import config
from seriea.data.football_data import DataFormatError
from seriea.data.http import HttpClient
from seriea.data.storage import write_parquet_atomic
from seriea.data.validation import DataValidationError
from seriea.data.wikipedia import fetch_page, parse_italian_goals
from seriea.seasons import Season
from seriea.teams import canonical_teams, find_team

log = logging.getLogger(__name__)

FIRST_SEASON = Season(2005)
"""The first season with squad changes: its scorers of the season before
(2004-05) are the first the articles give for every club."""

MATCHES_PER_SEASON = 38
"""Goals are divided by the matches of a 20-club season, to read as goals per match."""

GOALS_TOLERANCE = 0.10
"""How far, as a share of the true goals, a club's scorers may add up to and
still count as complete (a goal or two in a season)."""

MAX_INCOMPLETE_CLUBS = 3
"""How many incomplete clubs a season may have before the build stops."""

SQUAD_COLUMNS = ["season", "team", "squad_lost", "squad_new", "window_closes"]
"""The columns of the table of squad changes."""

SQUADS_FILE_NAME = "squad_changes.parquet"

_MONTHS = {
    "gennaio": 1, "febbraio": 2, "marzo": 3, "aprile": 4, "maggio": 5, "giugno": 6,
    "luglio": 7, "agosto": 8, "settembre": 9, "ottobre": 10, "novembre": 11, "dicembre": 12,
}  # fmt: skip
_DAY = re.compile(r"(\d{1,2})º?\s*(?:/\s*(\d{1,2})|\s+(" + "|".join(_MONTHS) + r"))", re.IGNORECASE)
_REFERENCE = re.compile(r"<ref[^>/]*/>|<ref[^>]*>.*?</ref>", re.DOTALL)
_LINK = re.compile(r"\[\[([^\]|#]+)(?:\|[^\]]*)?\]\]")
_TABLE = re.compile(
    r"!\s*colspan\s*=\s*\"?\d+\"?\s*\|\s*(Acquisti|Cessioni)\b(.*?)\n\|\}", re.DOTALL
)


class SummerTransfers(NamedTuple):
    """The moves of a club's summer window, as its article gives them."""

    arrivals: frozenset[str]
    """The players signed and not let go in the same summer (named by their articles)."""
    departures: frozenset[str]
    """The players let go, including any signed in the same summer."""
    closes: date | None
    """The window's last day, if the heading gives it."""


def navbox_title(season: Season) -> str:
    """The title of the season's navigation box: ``Template:Calcio in Italia 2010-2011``."""
    return f"Template:Calcio in Italia {season.start_year}-{season.end_year}"


def squads_path(data_dir: Path = config.DATA_DIR) -> Path:
    """Where the table of squad changes is saved."""
    return config.processed_dir(data_dir) / SQUADS_FILE_NAME


# --- Reading the articles ------------------------------------------------------------------


def parse_navbox(text: str, group: str = "Serie A") -> dict[str, str]:
    """The articles a navigation box lists in ``group``, by the label they are shown with.

    The box lists the clubs' articles as links (``[[Juventus Football Club
    2010-2011|Juventus]]``) in a numbered ``list``, after a ``group`` of the
    same number that names the league.
    """
    head = re.search(rf"\|\s*group(\d+)\s*=\s*{re.escape(group)}\s*\n", text)
    if head is None:
        return {}
    body = re.search(
        rf"\|\s*list{head.group(1)}\s*=(.*?)(?=\n\s*\|\s*\w+\s*=|\n\}}\}})", text, re.DOTALL
    )
    if body is None:
        return {}
    return {
        label.strip(): title.strip()
        for title, label in re.findall(r"\[\[([^\]|]+)\|([^\]]+)\]\]", body.group(1))
    }


def parse_summer_transfers(text: str, season: Season) -> SummerTransfers | None:
    """The arrivals and departures of a club's summer window, from its season's article.

    Args:
        text: The article's wikitext.
        season: The season, whose first year is the window's.

    Returns:
        The moves and the window's last day; ``None`` if the article has no
        summer subsection with both tables (the moves are then unknown).
    """
    market = _section(text, r"==\s*Calciomercato", level=2)
    if market is None:
        return None
    for heading, body in _subsections(market):
        if not heading.lower().startswith("sessione estiva"):
            continue
        tables: dict[str, set[str]] = {}
        for kind, rows in _TABLE.findall(body):
            tables.setdefault(kind, set()).update(_players(rows))
        if set(tables) != {"Acquisti", "Cessioni"}:
            return None
        arrivals, departures = tables["Acquisti"], tables["Cessioni"]
        return SummerTransfers(
            arrivals=frozenset(arrivals - departures),
            departures=frozenset(departures),
            closes=_last_day(heading, season),
        )
    return None


def _section(text: str, heading: str, level: int) -> str | None:
    """The text under the first heading matching ``heading``, up to the next of its level."""
    start = re.search(rf"^{heading}.*$", text, re.MULTILINE)
    if start is None:
        return None
    end = re.compile(rf"^={{2,{level}}}[^=]", re.MULTILINE).search(text, start.end())
    return text[start.start() : end.start() if end else len(text)]


def _subsections(section: str) -> list[tuple[str, str]]:
    """The level-3 subsections of a section: their heading's text and their body."""
    found = list(re.finditer(r"^===\s*([^=].*?)\s*===\s*$", section, re.MULTILINE))
    ends = [*(match.start() for match in found[1:]), len(section)] if found else []
    return [
        (_REFERENCE.sub("", match.group(1)).strip(), section[match.end() : end])
        for match, end in zip(found, ends, strict=True)
    ]


def _players(rows: str) -> set[str]:
    """The players of a transfer table's rows, leaving out renewals of a co-ownership."""
    players = set()
    # A row starts at each "|-" line (which may carry a style); its cells
    # follow on one line ("| A || [[Player]] || ...") or one per line.
    for row in re.split(r"\n\|-[^\n]*", rows):
        row = row.strip()
        if not row.startswith("|") or "rinnovo" in row.lower():
            continue
        link = _LINK.search(_REFERENCE.sub("", row))
        if link:
            players.add(link.group(1).strip())
    return players


def _last_day(heading: str, season: Season) -> date | None:
    """The last date in a window's heading ("dal 1º/7 al 31/8" gives 31 August)."""
    days = _DAY.findall(heading)
    if not days:
        return None
    day, month, month_name = days[-1]
    number = int(month) if month else _MONTHS[month_name.lower()]
    try:
        return date(season.start_year, number, int(day))
    except ValueError:  # an impossible date (a typo): unknown
        return None


# --- Building the table --------------------------------------------------------------------


def season_squad_changes(
    season: Season,
    client: HttpClient,
    raw_dir: Path,
    *,
    matches: pd.DataFrame,
    refresh: bool = False,
    now: datetime | None = None,
) -> pd.DataFrame:
    """The squad changes of every Serie A club of ``season``, from Italian Wikipedia.

    Args:
        season: The season.
        client: The HTTP client to download with.
        raw_dir: The folder of raw downloads, where the articles are cached.
        matches: The Serie A match table, with goals, to check last season's
            scorers against.
        refresh: If true, download every article again.
        now: The current time (tests use it to simulate a given date).

    Returns:
        One row per club, with the columns of :data:`SQUAD_COLUMNS`; a
        measure that cannot be known is missing. ``window_closes`` is the
        most common last day of the window in the clubs' articles, or
        1 September when none gives it.

    Raises:
        DataValidationError: If too many clubs' scorers do not add up.
        UnknownTeamError: If a club of a navigation box is not a known club.
        DownloadError: If Wikipedia cannot be reached.
    """
    previous = Season(season.start_year - 1)

    def read(title: str, about: Season) -> str:
        return fetch_page(title, about, client, raw_dir, language="it", refresh=refresh, now=now)

    before = {team: read(title, previous) for team, title in _club_pages(previous, read).items()}
    goals = _league_goals(before)
    incomplete = _incomplete_clubs(goals, matches, previous, clubs=before)
    scored = goals[~goals["own_goal"]]
    for_club = scored.groupby(["team", "player"])["goals"].sum()
    in_serie_a = scored.groupby("player")["goals"].sum()

    rows = []
    last_days: Counter[date] = Counter()
    for team, title in _club_pages(season, read).items():
        moves = parse_summer_transfers(read(title, season), season)
        lost = new = float("nan")
        if moves is not None:
            new = sum(
                float(in_serie_a.get(player, 0) - for_club.get((team, player), 0))
                for player in moves.arrivals
            )
            if team in before and team not in incomplete:
                lost = sum(float(for_club.get((team, player), 0)) for player in moves.departures)
            if moves.closes is not None:
                last_days[moves.closes] += 1
        rows.append(
            {
                "season": str(season),
                "team": team,
                "squad_lost": lost / MATCHES_PER_SEASON,
                "squad_new": new / MATCHES_PER_SEASON,
            }
        )
    closes = last_days.most_common(1)[0][0] if last_days else date(season.start_year, 9, 1)
    table = pd.DataFrame(rows, columns=SQUAD_COLUMNS[:-1])
    table["window_closes"] = pd.Timestamp(closes)
    # The types the table reads back with from its file.
    return table.astype(
        {
            "season": str,
            "team": str,
            "squad_lost": float,
            "squad_new": float,
            "window_closes": "datetime64[ns]",
        }
    )


def _club_pages(season: Season, read: Callable[[str, Season], str]) -> dict[str, str]:
    """The article of each Serie A club of ``season``, by the club's canonical name.

    Raises:
        DataFormatError: If the navigation box lists no Serie A clubs.
        UnknownTeamError: If one of its clubs is not a known club.
    """
    listed = parse_navbox(read(navbox_title(season), season))
    if not listed:
        raise DataFormatError(f"No Serie A clubs in {navbox_title(season)!r}")
    return dict(zip(canonical_teams(listed), listed.values(), strict=True))


def _league_goals(articles: dict[str, str]) -> pd.DataFrame:
    """Every league goal of the clubs whose articles are given, by club and scorer.

    A box is a league match when its round is a *giornata* and both teams are
    clubs of that Serie A (a European group match has rounds too, against a
    foreign club). Each club's own goals come from its own article.
    """
    parts = [pd.DataFrame(columns=["team", "player", "goals", "own_goal"])]
    for team, text in articles.items():
        goals = parse_italian_goals(text)
        home = goals["home_team"].map(find_team)
        away = goals["away_team"].map(find_team)
        league = (
            goals["round"].str.contains("giornata", case=False)
            & home.isin(articles)
            & away.isin(articles)
            & (home.where(goals["side"] == "home", away) == team)
        )
        parts.append(goals[league].assign(team=team)[["team", "player", "goals", "own_goal"]])
    return pd.concat(parts, ignore_index=True).astype({"goals": int, "own_goal": bool})


def _incomplete_clubs(
    goals: pd.DataFrame, matches: pd.DataFrame, season: Season, clubs: Iterable[str]
) -> set[str]:
    """The ``clubs`` whose scorers (own goals included) do not add up to their goals in ``matches``.

    A club without any scorer read counts too: its article was not read.

    Raises:
        DataValidationError: If more than :data:`MAX_INCOMPLETE_CLUBS` do not.
    """
    league = matches[matches["season"] == str(season)]
    true_goals = (
        pd.concat(
            [
                league.groupby("home_team")["home_goals"].sum(),
                league.groupby("away_team")["away_goals"].sum(),
            ]
        )
        .groupby(level=0)
        .sum()
    )
    parsed = goals.groupby("team")["goals"].sum()
    incomplete = set()
    for team in clubs:
        truth, found = float(true_goals.get(team, 0)), float(parsed.get(team, 0))
        if truth == 0 or abs(found - truth) > GOALS_TOLERANCE * truth:
            log.info("%s %s: scorers give %d goals, not %d", season, team, found, truth)
            incomplete.add(str(team))
    if len(incomplete) > MAX_INCOMPLETE_CLUBS:
        raise DataValidationError(
            [
                f"{season}: the scorers on Wikipedia do not add up for "
                + ", ".join(sorted(incomplete))
            ]
        )
    return incomplete


def update_squads(
    seasons: Iterable[Season],
    *,
    matches: pd.DataFrame,
    data_dir: Path = config.DATA_DIR,
    client: HttpClient | None = None,
    refresh: bool = False,
    now: datetime | None = None,
) -> pd.DataFrame:
    """Build the table of squad changes of ``seasons``, save it and return it.

    Args:
        seasons: The seasons to include (from :data:`FIRST_SEASON`); the
            match table must hold the season before each.
        matches: The Serie A match table, to check the scorers against.
        data_dir: The root data folder (tests use a temporary folder).
        client: The HTTP client to download with (tests pass a fake one).
        refresh: If true, download every article again.
        now: The current time (tests use it to simulate a given date).

    Raises:
        DataValidationError, UnknownTeamError, DownloadError: See
            :func:`season_squad_changes`. Nothing is saved then.
    """
    now = now or datetime.now(tz=UTC)
    client = client or HttpClient()
    raw_dir = config.raw_dir(data_dir)
    parts = [
        season_squad_changes(season, client, raw_dir, matches=matches, refresh=refresh, now=now)
        for season in seasons
    ]
    table = pd.concat(parts, ignore_index=True)
    write_parquet_atomic(table, squads_path(data_dir))
    log.info("Saved the squad changes of %d club-seasons to %s", len(table), squads_path(data_dir))
    return table


def load_squads(data_dir: Path = config.DATA_DIR) -> pd.DataFrame:
    """Read the table saved by :func:`update_squads`.

    Raises:
        FileNotFoundError: If it has not been built yet.
    """
    path = squads_path(data_dir)
    if not path.exists():
        raise FileNotFoundError(f"No squad changes at {path}: run `seriea update` first")
    return pd.read_parquet(path)
