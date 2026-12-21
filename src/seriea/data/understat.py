"""Historical expected goals (xG) from Understat, recovered through the Internet Archive.

**What xG is, and why we want it.** A goal is a rare event, so the final score
is a noisy measure of how well a team played: a side can dominate and lose
1-0. *Expected goals* (xG) measure the quality of the chances instead: every
shot is given the probability that an average player scores from that
position and situation, and a team's xG is the sum over its shots. Over a few
matches, xG describes a team's real strength better than goals do, which is
why it is valuable for predictions.

**Where it comes from.** Understat (https://understat.com) published free xG
for every Serie A match since 2014-15. Its season page, for example
``understat.com/league/Serie_A/2023``, embedded all the season's matches in
the page itself, as a block of JSON data assigned to a JavaScript variable
called ``datesData``. Since November 2026 the site only shows a maintenance
message, but the Internet Archive kept copies of those pages (see
:mod:`seriea.data.wayback`), and that is where we read them from.

**Choosing the right copy.** For each season we look at two kinds of saved
pages: the season's own page (``.../Serie_A/2023``), and the league's main
page (``.../Serie_A``), which always showed the season in progress, so a copy
taken just after the last match day holds the complete season. Many copies
are useless: some were taken mid-season, some belong to a different season,
and those taken after early 2026 use a new page layout that no longer embeds
the data. Rather than trusting dates, we look at the *content*: we open the
most promising copies, keep only those whose matches all fall inside the
season, and choose the one with the most matches played, stopping as soon as
we find a complete season.

**Consistency with our main source.** Understat's matches are then attached
to the football-data.co.uk table (:func:`attach_xg`). Every Understat match
must correspond to exactly one match there, with the same final score: two
independent sources agreeing is strong evidence that both are right.

The xG values are stored in their own columns, ``home_xg_understat`` and
``away_xg_understat``, separate from the ``home_xg``/``away_xg`` that
football-data.co.uk provides for recent matches. Different providers compute
xG with different models, so their numbers are similar but not
interchangeable.
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from seriea.data import wayback
from seriea.data.football_data import DataFormatError
from seriea.data.http import HttpClient, NotFoundError
from seriea.data.storage import write_bytes_atomic
from seriea.data.validation import DataValidationError
from seriea.seasons import Season
from seriea.teams import canonical_teams

log = logging.getLogger(__name__)

FIRST_SEASON = Season(2014)
"""The first season Understat covered: 2014-15."""

LEAGUE_PAGE = "understat.com/league/Serie_A"
"""Understat's Serie A page; add ``/<start year>`` for a given season."""

MIN_SNAPSHOT_LENGTH = 20_000
"""Archived copies smaller than this (in stored bytes) are skipped without opening them.

A page with a season's data weighs over 100,000 stored bytes; the page layout
Understat adopted in 2026, which carries no data, and its maintenance page
weigh about 5,000. The threshold sits safely between the two and saves us
from downloading copies that cannot help.
"""

MAX_SNAPSHOTS_TRIED = 5
"""How many archived copies we open per season at most, to keep downloads bounded."""

XG_COLUMNS = ["home_xg_understat", "away_xg_understat"]
"""The columns that :func:`attach_xg` adds to the match table."""

KNOWN_SCORE_DIFFERENCES: dict[str, str] = {
    "1617-sassuolo-pescara": (
        "Won 2-1 on the pitch by Sassuolo (Understat's score), awarded 0-3 to Pescara by "
        "the sports judge (football-data.co.uk's score) because Sassuolo fielded Antonino "
        "Ragusa, whose registration in the squad list had not reached the league in time."
    ),
}
"""Matches whose score is allowed to differ between the two sources, and why.

A difference is added here only after checking its real-world cause. The
typical case is a match *awarded* by a sports judge: football-data.co.uk
records the official result, Understat the one played on the pitch.
"""

# The data sits in the page as:   var datesData = JSON.parse('...escaped JSON...')
# "[^']*" captures everything up to the closing quote: inside the string every
# quote is escaped as \x27, so the first bare quote really is the end.
_DATES_DATA = re.compile(r"datesData\s*=\s*JSON\.parse\('([^']*)'\)")

_TABLE_DTYPES = {
    "season": "string",
    "understat_id": "string",
    "date": "datetime64[ns]",
    "home_team": "string",
    "away_team": "string",
    "home_goals": "Int64",
    "away_goals": "Int64",
    "home_xg": "float64",
    "away_xg": "float64",
}


@dataclass(frozen=True)
class SeasonXg:
    """The Understat data found for one season.

    Attributes:
        season: The season.
        source_url: The address of the archived copy the data comes from, or
            ``None`` if no usable copy exists.
        records: The matches exactly as Understat published them (played and
            not yet played), as a list of dictionaries.
    """

    season: Season
    source_url: str | None
    records: list[dict[str, Any]]

    @property
    def played(self) -> int:
        """How many of the matches had been played when the copy was taken."""
        return sum(1 for record in self.records if record.get("isResult") is True)

    @property
    def complete(self) -> bool:
        """True when the copy holds the whole season with every match played.

        In a league of *n* teams there are *n * (n - 1)* matches. This runs
        before the records are fully checked, so it reads them defensively.
        """
        teams = {
            str(record["h"].get("title"))
            for record in self.records
            if isinstance(record.get("h"), dict)
        }
        return bool(self.records) and self.played == len(teams) * (len(teams) - 1)


# --- Reading a page ---------------------------------------------------------------------


def parse_dates_data(page: bytes) -> list[dict[str, Any]]:
    """Extract the list of matches embedded in an Understat league page.

    The JSON is not written in the page as-is: Understat escaped every special
    character as ``\\xNN``, the hexadecimal code of one byte (so ``{`` appears
    as ``\\x7B``). Decoding takes three steps: turn the ``\\xNN`` codes back
    into bytes (``unicode_escape`` followed by ``latin-1``), read those bytes
    as UTF-8 text, then parse the JSON.

    Raises:
        DataFormatError: If the page has no match data (for instance the
            maintenance page or the 2026 layout) or the data is malformed.
    """
    match = _DATES_DATA.search(page.decode("utf-8", errors="replace"))
    if match is None:
        raise DataFormatError("The page contains no Understat match data (datesData)")
    escaped = match.group(1)
    if not escaped.isascii():
        raise DataFormatError("Understat match data is not in the expected escaped form")
    try:
        text = escaped.encode("ascii").decode("unicode_escape").encode("latin-1").decode("utf-8")
        records = json.loads(text)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise DataFormatError(f"Understat match data could not be decoded: {exc}") from exc
    if not (isinstance(records, list) and all(isinstance(r, dict) for r in records)):
        raise DataFormatError("Understat match data is not a list of matches")
    return records


def _belongs_to(records: list[dict[str, Any]], season: Season) -> bool:
    """True if the matches in ``records`` are those of ``season``.

    This is how we recognise which season an archived copy shows, whatever its
    address or the day it was taken. Two conditions must hold:

    * the *earliest* match falls in ``season`` by the usual July boundary. The
      opening match day is always in August or September, so this identifies
      the season without ambiguity;
    * every match is dated inside the season's window.

    Checking the window alone would not be enough: it runs until the end of
    August of the following year (because of the 2019-20 season, see
    :class:`seriea.seasons.Season`), so the first matches of the *next* season
    would fit in it too.
    """
    try:
        dates = [_parse_datetime(record).date() for record in records]
    except DataFormatError:
        return False
    if not dates or Season.containing(min(dates)) != season:
        return False
    return all(season.first_possible_date <= day <= season.last_possible_date for day in dates)


def _parse_datetime(record: dict[str, Any]) -> datetime:
    """Read the kick-off time of an Understat match, written as ``"2023-08-19 16:30:00"``."""
    try:
        return datetime.strptime(str(record["datetime"]), "%Y-%m-%d %H:%M:%S")
    except (KeyError, ValueError) as exc:
        raise DataFormatError(f"Understat match {record.get('id')!r} has no valid date") from exc


def empty_table() -> pd.DataFrame:
    """A table with the columns of :func:`records_to_table` and no rows."""
    return pd.DataFrame(columns=list(_TABLE_DTYPES)).astype(_TABLE_DTYPES)


def records_to_table(records: list[dict[str, Any]], season: Season) -> pd.DataFrame:
    """Turn Understat's match records into a clean table, one row per played match.

    Matches not yet played are skipped. Every value is checked: a missing field,
    a goal count that is not a whole number, or an xG that is negative or not a
    number makes the whole season fail, instead of producing a half-correct
    table. Team names are translated to their canonical spelling.

    Returns:
        A table with the columns of ``_TABLE_DTYPES`` (possibly empty).

    Raises:
        DataFormatError: If a record is malformed.
        UnknownTeamError: If a team name is not recognised.
    """
    rows = []
    for record in records:
        if record.get("isResult") is not True:
            continue
        try:
            home_xg, away_xg = float(record["xG"]["h"]), float(record["xG"]["a"])
            row = {
                "season": season.label,
                "understat_id": str(record["id"]),
                "date": _parse_datetime(record),
                "home_team": str(record["h"]["title"]),
                "away_team": str(record["a"]["title"]),
                "home_goals": int(record["goals"]["h"]),
                "away_goals": int(record["goals"]["a"]),
                "home_xg": home_xg,
                "away_xg": away_xg,
            }
        except (KeyError, TypeError, ValueError) as exc:
            raise DataFormatError(
                f"{season}: Understat match {record.get('id')!r} is malformed ({exc!r})"
            ) from exc
        # float() happily reads "nan" and "inf", so we check the values explicitly.
        if not all(math.isfinite(value) and value >= 0 for value in (home_xg, away_xg)):
            raise DataFormatError(
                f"{season}: Understat match {row['understat_id']} has invalid xG "
                f"{home_xg}-{away_xg}"
            )
        rows.append(row)

    table = pd.DataFrame(rows, columns=list(_TABLE_DTYPES))
    table["home_team"] = canonical_teams(table["home_team"])
    table["away_team"] = canonical_teams(table["away_team"])
    return table.astype(_TABLE_DTYPES)


# --- Finding the best archived copy ---------------------------------------------------------


def _candidate_snapshots(season: Season, client: HttpClient) -> list[wayback.Snapshot]:
    """List the archived copies that may contain ``season``, most promising first.

    Two kinds of copies qualify (see the module description): copies of the
    season's own page taken after the season began, and copies of the main
    league page taken while the season was the current one. Copies too small
    to hold data are dropped, duplicates removed, and the rest sorted newest
    first, because a later copy has more matches played.
    """
    season_page = wayback.list_snapshots(
        f"{LEAGUE_PAGE}/{season.start_year}", client, since=season.first_possible_date
    )
    main_page = wayback.list_snapshots(
        LEAGUE_PAGE, client, since=season.first_possible_date, until=season.last_possible_date
    )
    unique = {(s.timestamp, s.original_url): s for s in season_page + main_page}
    usable = [s for s in unique.values() if s.length >= MIN_SNAPSHOT_LENGTH]
    return sorted(usable, key=lambda s: s.timestamp, reverse=True)


def find_season(season: Season, client: HttpClient) -> SeasonXg:
    """Search the Archive for the best copy of ``season``'s Understat data.

    Opens up to :data:`MAX_SNAPSHOTS_TRIED` candidate copies, keeps the one
    with the most matches played among those that really show this season, and
    stops early at the first complete one.

    Returns:
        The best data found; ``source_url`` is ``None`` if nothing usable exists.

    Raises:
        DownloadError: If the Archive cannot be reached. (A single copy that
            turns out to be missing or unreadable is just skipped.)
    """
    best = SeasonXg(season, None, [])
    for snapshot in _candidate_snapshots(season, client)[:MAX_SNAPSHOTS_TRIED]:
        try:
            records = parse_dates_data(wayback.fetch_snapshot(snapshot, client))
        except (DataFormatError, NotFoundError) as exc:
            log.debug("Skipping %s: %s", snapshot.raw_url, exc)
            continue
        if not _belongs_to(records, season):
            log.debug("Skipping %s: it shows another season", snapshot.raw_url)
            continue
        found = SeasonXg(season, snapshot.raw_url, records)
        if found.played > best.played:
            best = found
        if found.complete:
            break
    return best


# --- Cache -------------------------------------------------------------------------------


def cached_path(season: Season, raw_dir: Path) -> Path:
    """Where the Understat data of ``season`` is kept, e.g. ``understat/Serie_A_2324.json``."""
    return raw_dir / "understat" / f"Serie_A_{season.code}.json"


def fetch_season(
    season: Season, client: HttpClient, raw_dir: Path, *, refresh: bool = False
) -> SeasonXg:
    """Return the Understat data of ``season``, searching the Archive only if needed.

    The search result is saved as a small JSON file holding the address of the
    copy used and the match records exactly as published, so the original
    data can always be inspected. Archived copies never change, so the saved
    result is reused forever, even when it is partial or empty; pass
    ``refresh=True`` to search again (for example if the Archive gained new
    copies).

    Raises:
        DownloadError: If the Archive cannot be reached.
        DataFormatError: If the saved file is damaged (delete it, or refresh).
    """
    path = cached_path(season, raw_dir)
    if path.exists() and not refresh:
        return _read_cache(path, season)

    log.info("Searching the Internet Archive for Understat xG of %s", season)
    found = find_season(season, client)
    payload = {"season": season.label, "source_url": found.source_url, "records": found.records}
    write_bytes_atomic(path, json.dumps(payload, ensure_ascii=False, indent=1).encode("utf-8"))
    return found


def _read_cache(path: Path, season: Season) -> SeasonXg:
    """Read a file written by :func:`fetch_season`, checking its structure."""
    try:
        payload = json.loads(path.read_bytes())
        source_url, records = payload["source_url"], payload["records"]
    except (ValueError, KeyError, TypeError) as exc:
        raise DataFormatError(f"{path} is damaged; delete it or run with --refresh") from exc
    if not (source_url is None or isinstance(source_url, str)) or not isinstance(records, list):
        raise DataFormatError(f"{path} is damaged; delete it or run with --refresh")
    return SeasonXg(season, source_url, records)


# --- Joining with the main table -------------------------------------------------------------


def attach_xg(matches: pd.DataFrame, xg: pd.DataFrame) -> pd.DataFrame:
    """Add Understat's xG to the match table, after checking the two sources agree.

    Matches are paired by season, home team and away team, which identify a
    league match uniquely (dates are not used because postponed matches can be
    dated differently by different sources). Before attaching anything we
    check that:

    * no match appears twice in the Understat table;
    * every Understat match has a partner in the main table;
    * the two sources report the same final score, apart from the documented
      exceptions in :data:`KNOWN_SCORE_DIFFERENCES`.

    Matches without Understat data get empty values in the new columns.

    Args:
        matches: The main match table (from football-data.co.uk).
        xg: Understat matches, as returned by :func:`records_to_table`.

    Returns:
        A copy of ``matches`` with the :data:`XG_COLUMNS` added, same row order.

    Raises:
        DataValidationError: Listing every disagreement found.
    """
    keys = ["season", "home_team", "away_team"]
    main = matches[[*keys, "match_id", "home_goals", "away_goals"]]
    joined = xg.merge(main, on=keys, how="left", suffixes=("_understat", ""))

    def examples(mask: pd.Series) -> str:
        """Describe the rows selected by ``mask``: how many, and a few of them."""
        sample = joined.loc[mask, keys].head(5).to_dict("records")
        return f"{int(mask.sum())} matches, e.g. {sample}"

    problems = []
    duplicated = xg.duplicated(subset=keys, keep=False)
    if duplicated.any():
        problems.append(f"Understat lists the same fixture twice: {int(duplicated.sum())} rows")
    unmatched = joined["match_id"].isna()
    if unmatched.any():
        problems.append(f"Understat matches missing from football-data: {examples(unmatched)}")
    score_differs = (
        ~unmatched
        & (
            (joined["home_goals_understat"] != joined["home_goals"])
            | (joined["away_goals_understat"] != joined["away_goals"])
        )
        & ~joined["match_id"].isin(list(KNOWN_SCORE_DIFFERENCES))
    )
    if score_differs.any():
        sample = joined.loc[score_differs, "match_id"].head(5).tolist()
        problems.append(
            f"Understat and football-data disagree on the score: "
            f"{int(score_differs.sum())} matches, e.g. {sample}"
        )
    if problems:
        raise DataValidationError(problems)

    # One row per match id, with the two xG values under their final names.
    xg_by_id = joined.set_index("match_id")[["home_xg", "away_xg"]]
    xg_by_id.columns = pd.Index(XG_COLUMNS)
    result = matches.drop(columns=XG_COLUMNS, errors="ignore")
    return result.join(xg_by_id, on="match_id")
