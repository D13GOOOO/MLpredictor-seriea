"""The fixture list: every match of the season, those still to be played included.

The match table (:mod:`seriea.data.pipeline`) only knows matches that are over.
To forecast the next round, or to simulate the rest of the season, we need
the others too. They come from two free sources:

* **football-data.org** lists the 380 matches of the season with their exact
  kick-off, and tells those whose time is settled from those that only have a
  provisional date. (Despite the name it has nothing to do with
  football-data.co.uk, our main source.) Each user needs a key of their own,
  free after registering, in the ``FOOTBALL_DATA_ORG_KEY`` environment
  variable. Its terms ask for the credit in :data:`CREDIT` wherever the data
  is shown.
* **football-data.co.uk** publishes the bookmakers' odds of the coming matches
  a few days before them, in one file for all its leagues. No key is needed.

How the source was chosen and checked is in ``docs/fixtures.md``. The table is
saved as ``data/processed/fixtures.parquet``, one row per match::

    season, round, kickoff, confirmed, finished, home_team, away_team, odds_...

``kickoff`` is a moment in universal time (UTC), so nobody has to wonder
which clock it follows; ``confirmed`` is false while the date is provisional.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from seriea import config
from seriea.data.football_data import DataFormatError, parse_upcoming_odds
from seriea.data.http import DownloadError, HttpClient
from seriea.data.storage import write_parquet_atomic
from seriea.seasons import Season
from seriea.teams import canonical_teams

log = logging.getLogger(__name__)

KEY_VARIABLE = "FOOTBALL_DATA_ORG_KEY"
"""The environment variable holding the user's own key for football-data.org."""

CREDIT = "Football data provided by the Football-Data.org API"
"""To be printed wherever the fixtures are shown: the source's terms ask for it."""

BASE_URL = "https://api.football-data.org/v4/competitions/SA/matches"

ODDS_URL = "https://www.football-data.co.uk/fixtures.csv"
"""The odds of the coming matches of every league football-data.co.uk covers."""

FIXTURE_COLUMNS = (
    "season",
    "round",
    "kickoff",
    "confirmed",
    "finished",
    "home_team",
    "away_team",
)

_PROVISIONAL = frozenset({"SCHEDULED", "POSTPONED", "SUSPENDED", "CANCELLED"})
"""The states of a match whose kick-off is not settled, or no longer valid."""

_FINISHED = frozenset({"FINISHED", "AWARDED"})
"""The states of a match with a final result (``AWARDED``: decided by the judges)."""


def fixtures_url(season: Season) -> str:
    """The address listing every match of ``season``."""
    return f"{BASE_URL}?season={season.start_year}"


def fixtures_path(data_dir: Path = config.DATA_DIR) -> Path:
    """Where the table is saved."""
    return config.processed_dir(data_dir) / "fixtures.parquet"


def load_fixtures(data_dir: Path = config.DATA_DIR) -> pd.DataFrame:
    """Read the fixture list saved by :func:`update_fixtures`.

    Raises:
        FileNotFoundError: If it was never downloaded.
    """
    path = fixtures_path(data_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} does not exist yet: get a free key from football-data.org, put it in the "
            f"{KEY_VARIABLE} environment variable and run `seriea update`"
        )
    return pd.read_parquet(path)


def update_fixtures(
    season: Season,
    key: str,
    *,
    data_dir: Path = config.DATA_DIR,
    client: HttpClient | None = None,
) -> pd.DataFrame:
    """Download the fixtures of ``season`` and the odds of the coming matches, and save them.

    The whole list is downloaded every time: dates change during the season,
    as television picks its matches and bad weather postpones others.

    Args:
        season: The season in progress.
        key: The user's key for football-data.org.
        data_dir: The root data folder (tests use a temporary one).
        client: The HTTP client to download with (tests pass a fake one).

    Returns:
        The table, as saved.

    Raises:
        DownloadError: If the fixtures cannot be downloaded. Missing odds
            are only reported: the forecasts do not need them.
        DataFormatError: If the list is not a complete calendar.
    """
    client = client or HttpClient()
    answer = client.get_bytes(fixtures_url(season), headers={"X-Auth-Token": key})
    fixtures = parse_fixtures(json.loads(answer), season)
    try:
        odds = parse_upcoming_odds(client.get_bytes(ODDS_URL), season)
    except DownloadError as error:
        log.warning("No odds for the coming matches: %s", error)
        odds = parse_upcoming_odds(b"Div\n", season)
    fixtures = fixtures.merge(odds, on=["home_team", "away_team"], how="left", validate="1:1")
    write_parquet_atomic(fixtures, fixtures_path(data_dir))
    return load_fixtures(data_dir)


def parse_fixtures(answer: dict[str, Any], season: Season) -> pd.DataFrame:
    """Turn football-data.org's answer into the fixture list, sorted by kick-off.

    Raises:
        DataFormatError: If the matches are not exactly a double round robin,
            in which every team hosts every other once.
        UnknownTeamError: If a team name is not in the list of known clubs.
    """
    matches = answer["matches"]
    table = pd.DataFrame(
        {
            "season": str(season),
            "round": [int(match["matchday"]) for match in matches],
            "kickoff": pd.to_datetime([match["utcDate"] for match in matches], utc=True),
            "confirmed": [match["status"] not in _PROVISIONAL for match in matches],
            "finished": [match["status"] in _FINISHED for match in matches],
            "home_team": canonical_teams([match["homeTeam"]["name"] for match in matches]),
            "away_team": canonical_teams([match["awayTeam"]["name"] for match in matches]),
        },
        columns=list(FIXTURE_COLUMNS),
    )
    teams = set(table["home_team"]) | set(table["away_team"])
    expected = len(teams) * (len(teams) - 1)
    pairs = table[["home_team", "away_team"]].drop_duplicates()
    if not (len(table) == len(pairs) == expected > 0):
        raise DataFormatError(
            f"{season}: the fixture list has {len(table)} matches, {len(pairs)} of them "
            f"different, but {len(teams)} teams play {expected}"
        )
    return table.sort_values(["kickoff", "home_team"], ignore_index=True)
