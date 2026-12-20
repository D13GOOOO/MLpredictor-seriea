"""Building the match table and reading it back.

This module ties together the pieces of the data layer. It offers two
functions, and the rest of the project only needs these:

* :func:`update_matches` builds the table: it gathers every season from
  football-data.co.uk, adds Understat's historical xG, validates everything
  together and saves the result as ``data/processed/matches.parquet``.
  This is what ``seriea update`` runs.
* :func:`load_matches` reads that saved table back. Models, notebooks and the
  dashboard all start from here, without ever touching the internet.

Splitting "build" from "load" keeps everyday work fast and offline: the slow
downloading part only happens when you explicitly ask for fresh data.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from seriea import config
from seriea.data import football_data, understat
from seriea.data.http import DownloadError, HttpClient, NotFoundError
from seriea.data.storage import write_parquet_atomic
from seriea.data.validation import validate_matches
from seriea.seasons import Season

log = logging.getLogger(__name__)

MATCHES_FILE_NAME = "matches.parquet"


def matches_path(data_dir: Path = config.DATA_DIR) -> Path:
    """Return the location of the saved match table."""
    return config.processed_dir(data_dir) / MATCHES_FILE_NAME


def update_matches(
    first: Season = football_data.FIRST_SEASON,
    last: Season | None = None,
    *,
    refresh: bool = False,
    data_dir: Path = config.DATA_DIR,
    client: HttpClient | None = None,
    now: datetime | None = None,
) -> pd.DataFrame:
    """Download, clean, validate and save every match from ``first`` to ``last``.

    The work happens in four stages:

    1. **Matches.** For each season, get its football-data.co.uk file (reusing
       the cached copy when it is still valid) and parse it into a clean table.
    2. **Historical xG.** For each finished season that Understat covered, get
       its xG from the Internet Archive (cached once found) and attach it to
       the matches, checking that the two sources agree.
    3. **Validate.** Run every check in :mod:`seriea.data.validation` on the
       combined table. Seasons that are already over are also checked for
       completeness.
    4. **Save.** Only if validation passed, write the table to disk. A failed
       run therefore never replaces a good table with a bad one.

    Args:
        first: The first season to include (default: 1993-94, the oldest).
        last: The last season to include (default: the current season).
        refresh: If true, download every file again, ignoring the cache.
        data_dir: The root data folder (tests use a temporary folder).
        client: The HTTP client to download with (tests pass a fake one).
        now: The current time (tests use it to simulate a given date).

    Returns:
        The table that was saved, one row per match.

    Raises:
        DownloadError: A file could not be downloaded, or no season had data.
        NotFoundError: The file of a past season is missing from the website.
        DataFormatError, UnknownTeamError: A file could not be parsed.
        DataValidationError: The data failed one or more checks.
    """
    now = now or datetime.now(tz=UTC)
    current = Season.containing(now.date())
    last = last or current
    client = client or HttpClient()
    raw_dir = config.raw_dir(data_dir)
    seasons = Season.span(first, last)

    matches = _collect_matches(seasons, current, client, raw_dir, refresh=refresh, now=now)
    matches = _add_understat_xg(matches, seasons, current, client, raw_dir, refresh=refresh)

    finished = [str(season) for season in seasons if season < current]
    validate_matches(matches, complete_seasons=finished)

    write_parquet_atomic(matches, matches_path(data_dir))
    log.info("Saved %d matches to %s", len(matches), matches_path(data_dir))
    return matches


def _collect_matches(
    seasons: list[Season],
    current: Season,
    client: HttpClient,
    raw_dir: Path,
    *,
    refresh: bool,
    now: datetime,
) -> pd.DataFrame:
    """Stage 1: read every season from football-data.co.uk into one table, sorted by date."""
    frames = []
    for season in seasons:
        try:
            path = football_data.fetch_season(season, client, raw_dir, refresh=refresh, now=now)
        except NotFoundError:
            # A missing file is normal for the current season in summer, when
            # it has not started and the website has not published it yet. For
            # a past season, instead, it means something is really wrong.
            if season < current:
                raise
            log.warning("No data published yet for %s: skipping it", season)
            continue
        frames.append(football_data.parse_season_csv(path.read_bytes(), season))

    if not frames:
        raise DownloadError(f"No match data published between {seasons[0]} and {seasons[-1]}")

    # Within the same day we sort by kick-off time (missing in older seasons,
    # which is why missing times go first) and then by home team, so the order
    # is always the same from one run to the next.
    matches = pd.concat(frames, ignore_index=True)
    matches = matches.sort_values(["date", "time", "home_team"], na_position="first")
    return matches.reset_index(drop=True)


def _add_understat_xg(
    matches: pd.DataFrame,
    seasons: list[Season],
    current: Season,
    client: HttpClient,
    raw_dir: Path,
    *,
    refresh: bool,
) -> pd.DataFrame:
    """Stage 2: attach Understat's historical xG to the seasons that have it.

    Only finished seasons are searched: Understat is offline, so the Archive
    cannot hold anything useful about the season in progress (for which
    football-data.co.uk provides its own xG anyway). Seasons with partial or
    no data are reported with a warning, so the gap is visible but does not
    stop the update.
    """
    frames = []
    for season in seasons:
        if season < understat.FIRST_SEASON or season >= current:
            continue
        found = understat.fetch_season(season, client, raw_dir, refresh=refresh)
        if found.source_url is None:
            log.warning("No archived Understat xG for %s", season)
        elif not found.complete:
            log.warning("Archived Understat xG for %s is partial: %d matches", season, found.played)
        frames.append(understat.records_to_table(found.records, season))

    xg = pd.concat(frames, ignore_index=True) if frames else understat.empty_table()
    return understat.attach_xg(matches, xg)


def load_matches(data_dir: Path = config.DATA_DIR) -> pd.DataFrame:
    """Read the match table saved by :func:`update_matches`.

    The columns are described in ``docs/data.md``.

    Raises:
        FileNotFoundError: If the table has never been built. The message
            suggests running ``seriea update``.
    """
    path = matches_path(data_dir)
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist yet: run `seriea update` first")
    return pd.read_parquet(path)
