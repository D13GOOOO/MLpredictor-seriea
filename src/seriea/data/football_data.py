"""Reading Serie A data from football-data.co.uk.

football-data.co.uk is a free website that has been collecting football
results since the early 1990s. For every league and season it publishes a
single CSV file (a plain-text spreadsheet) with one row per match. For Serie A,
which the site calls ``I1``, the file of the 2025-26 season lives at::

    https://football-data.co.uk/mmz4281/2526/I1.csv

Besides the score, each row can contain match statistics (shots, corners,
cards...) and the odds offered by many bookmakers, which are valuable because
they summarise what the betting market expected before kick-off.

This module does two jobs:

1. **Downloading** a season's file and keeping a copy on disk, so we do not
   download the same file again every time (see :func:`fetch_season`).
2. **Parsing** the file into a clean, predictable table (see
   :func:`parse_season_csv`).

The second job is the harder one, because the files have changed a lot over
thirty years: columns were added, removed and renamed, dates switched from
``dd/mm/yy`` to ``dd/mm/yyyy``, and older files contain stray empty cells. The
parser hides all of that: whatever season you give it, it returns a table with
exactly the same columns, names and types, described in ``docs/data.md``.
"""

from __future__ import annotations

import csv
import io
import logging
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

import pandas as pd

from seriea.data.http import HttpClient
from seriea.data.storage import cache_is_fresh, write_bytes_atomic
from seriea.seasons import Season
from seriea.teams import canonical_teams

log = logging.getLogger(__name__)

BASE_URL = "https://football-data.co.uk/mmz4281"
"""Address of the folder that contains one subfolder per season."""

LEAGUE_CODE = "I1"
"""The name football-data.co.uk gives to Serie A files (``I2`` would be Serie B)."""

FIRST_SEASON = Season(1993)
"""The oldest Serie A season available on the site: 1993-94."""

MAX_CACHE_AGE = timedelta(hours=6)
"""How long we trust a downloaded file of a season that is still being played.

While a season is running, the site adds new results after every match day, so
a copy saved on disk slowly goes out of date. After six hours we download it
again. Files of finished seasons never change and are kept forever (see
:func:`fetch_season`).
"""


class DataFormatError(ValueError):
    """Raised when a downloaded file does not look like we expect.

    For example: a required column is missing, a goal count is not a number,
    or a row has more values than the header. We stop instead of guessing,
    because a silently misread file would corrupt every result built on it.
    """


# --- Column mapping ------------------------------------------------------------
#
# The heart of the parser is the list ``COLUMNS`` below. Each entry describes
# one column of our clean table: its name, the column(s) of the original file
# it is read from, and the type of value it holds. Keeping this as a simple
# declarative list (instead of code scattered around) means that supporting a
# new column, or a renamed one, is a one-line change.


@dataclass(frozen=True)
class Column:
    """Describes one column of the clean table and where its values come from.

    Attributes:
        name: The column name in our clean table, e.g. ``"home_goals"``.
        sources: The names this column has had in the original files, newest
            first. The site renamed some columns over the years (for instance
            average odds were called ``BbAvH`` and are now ``AvgH``); the first
            name found in a file is the one used.
        kind: The type of value: ``"str"`` for text, ``"int"`` for whole
            numbers such as goals, ``"float"`` for decimals such as odds.
        required: Whether a file without this column must be rejected. Only the
            essentials (teams, score, result) are required; everything else is
            simply left empty in seasons that did not record it.
    """

    name: str
    sources: tuple[str, ...]
    kind: Literal["str", "int", "float"]
    required: bool = False


def _odds(
    name: str, home: tuple[str, ...], draw: tuple[str, ...], away: tuple[str, ...]
) -> list[Column]:
    """Build the three columns of one set of match-result odds.

    Bookmakers quote three prices for every match: home win, draw and away win.
    This helper saves us from writing the same three lines for every
    bookmaker: ``_odds("b365", ("B365H",), ("B365D",), ("B365A",))`` produces
    the columns ``odds_b365_home``, ``odds_b365_draw`` and ``odds_b365_away``.
    """
    return [
        Column(f"odds_{name}_home", home, "float"),
        Column(f"odds_{name}_draw", draw, "float"),
        Column(f"odds_{name}_away", away, "float"),
    ]


COLUMNS: tuple[Column, ...] = (
    # Who played, and how it ended. "FT" in the original names means full time.
    Column("time", ("Time",), "str"),
    Column("home_team", ("HomeTeam",), "str", required=True),
    Column("away_team", ("AwayTeam",), "str", required=True),
    Column("home_goals", ("FTHG",), "int", required=True),
    Column("away_goals", ("FTAG",), "int", required=True),
    Column("result", ("FTR",), "str", required=True),
    Column("home_goals_half_time", ("HTHG",), "int"),
    Column("away_goals_half_time", ("HTAG",), "int"),
    # Expected goals: how many goals the chances created were "worth".
    Column("home_xg", ("HxG",), "float"),
    Column("away_xg", ("AxG",), "float"),
    # Match statistics.
    Column("home_shots", ("HS",), "int"),
    Column("away_shots", ("AS",), "int"),
    Column("home_shots_on_target", ("HST",), "int"),
    Column("away_shots_on_target", ("AST",), "int"),
    Column("home_corners", ("HC",), "int"),
    Column("away_corners", ("AC",), "int"),
    Column("home_fouls", ("HF",), "int"),
    Column("away_fouls", ("AF",), "int"),
    Column("home_yellow_cards", ("HY",), "int"),
    Column("away_yellow_cards", ("AY",), "int"),
    Column("home_red_cards", ("HR",), "int"),
    Column("away_red_cards", ("AR",), "int"),
    # Bookmaker odds, in decimal format (a price of 2.50 pays back 2.50 for
    # every 1 staked). "avg" and "max" are the average and the best price across
    # all the bookmakers the site follows. "close" means the price at kick-off,
    # the most informed one; the others were collected a few days earlier.
    *_odds("avg", ("AvgH", "BbAvH"), ("AvgD", "BbAvD"), ("AvgA", "BbAvA")),
    *_odds("max", ("MaxH", "BbMxH"), ("MaxD", "BbMxD"), ("MaxA", "BbMxA")),
    *_odds("avg_close", ("AvgCH",), ("AvgCD",), ("AvgCA",)),
    *_odds("max_close", ("MaxCH",), ("MaxCD",), ("MaxCA",)),
    *_odds("pinnacle", ("PSH",), ("PSD",), ("PSA",)),
    *_odds("pinnacle_close", ("PSCH",), ("PSCD",), ("PSCA",)),
    *_odds("b365", ("B365H",), ("B365D",), ("B365A",)),
    *_odds("b365_close", ("B365CH",), ("B365CD",), ("B365CA",)),
    # Odds on the total number of goals being above or below 2.5.
    Column("odds_avg_over_2_5", ("Avg>2.5", "BbAv>2.5"), "float"),
    Column("odds_avg_under_2_5", ("Avg<2.5", "BbAv<2.5"), "float"),
    Column("odds_avg_close_over_2_5", ("AvgC>2.5",), "float"),
    Column("odds_avg_close_under_2_5", ("AvgC<2.5",), "float"),
)

# How each kind of value is stored in pandas. "Int64" (capital I) and "string"
# are pandas' nullable types: unlike plain integers they can hold a missing
# value, which we need because older seasons lack many statistics.
_DTYPES = {"str": "string", "int": "Int64", "float": "float64"}

SCHEMA: dict[str, str] = {
    "match_id": "string",
    "season": "string",
    "date": "datetime64[ns]",
    **{column.name: _DTYPES[column.kind] for column in COLUMNS},
}
"""The exact column names and types of the clean table, in their final order.

Every table returned by :func:`parse_season_csv` matches this schema, whatever
the season. The three columns at the top are not read from a single source
column: ``match_id`` and ``season`` are built by us, ``date`` needs its own
parsing.
"""


# --- Download -------------------------------------------------------------------


def season_url(season: Season) -> str:
    """Return the web address of the CSV file of ``season``.

    Example: ``season_url(Season(2025))`` gives
    ``"https://football-data.co.uk/mmz4281/2526/I1.csv"``.
    """
    return f"{BASE_URL}/{season.code}/{LEAGUE_CODE}.csv"


def cached_path(season: Season, raw_dir: Path) -> Path:
    """Return where the downloaded file of ``season`` is kept on disk.

    Files are stored under ``<raw_dir>/football_data/``, named after the league
    and the season, e.g. ``I1_2526.csv``.
    """
    return raw_dir / "football_data" / f"{LEAGUE_CODE}_{season.code}.csv"


def fetch_season(
    season: Season,
    client: HttpClient,
    raw_dir: Path,
    *,
    refresh: bool = False,
    now: datetime | None = None,
) -> Path:
    """Make sure the CSV file of ``season`` is on disk, and return its path.

    Downloading every file at every run would be slow and impolite towards a
    free website, so we keep a local copy (a *cache*) and reuse it when we can
    be sure it is still up to date. A copy is reused when either:

    * it was downloaded after the season had ended: the file cannot change any
      more, so the copy is good forever; or
    * it is younger than :data:`MAX_CACHE_AGE`: the season may still be running,
      but the copy is recent enough.

    Otherwise the file is downloaded again and the copy replaced.

    Args:
        season: The season to fetch.
        client: The HTTP client used to download (see :mod:`seriea.data.http`).
        raw_dir: The folder where raw downloads are kept.
        refresh: If true, ignore the cache and always download.
        now: The current time. Only tests pass it, to simulate a given moment;
            normally it is left empty and the real clock is used.

    Returns:
        The path of the CSV file on disk.

    Raises:
        NotFoundError: The site has no file for this season (yet).
        DownloadError: The download failed for any other reason.
    """
    now = now or datetime.now(tz=UTC)
    path = cached_path(season, raw_dir)
    if path.exists() and not refresh and cache_is_fresh(path, season, now, MAX_CACHE_AGE):
        log.debug("Using cached %s", path)
        return path

    log.info("Downloading %s from football-data.co.uk", season)
    write_bytes_atomic(path, client.get_bytes(season_url(season)))
    return path


# --- Parsing ---------------------------------------------------------------------


def parse_season_csv(content: bytes, season: Season) -> pd.DataFrame:
    """Turn the raw CSV file of a season into the clean match table.

    This is the main entry point of the parser. It works in four steps:

    1. read the file into a table of text cells, coping with the quirks of old
       files (:func:`_read_raw_table`);
    2. check that the essential columns (date, teams, score, result) exist;
    3. build each column of :data:`COLUMNS`, converting text to numbers and
       leaving a column empty when this season's file does not have it;
    4. replace team names with their canonical spelling (see
       :mod:`seriea.teams`) and give every match a readable unique id.

    Args:
        content: The file exactly as downloaded, as bytes.
        season: The season the file belongs to. It is used to fill the
            ``season`` column, to build match ids and in error messages.

    Returns:
        A table with one row per match and the columns of :data:`SCHEMA`.

    Raises:
        DataFormatError: The file is malformed (see the class description).
        UnknownTeamError: A team name is not in the list of known clubs.
    """
    raw = _read_raw_table(content, season)

    # Step 2: the essential columns. We report all missing ones at once, using
    # their current names, so the error message is immediately actionable.
    missing = [c.sources[0] for c in COLUMNS if c.required and _find_source(raw, c) is None]
    if "Date" not in raw.columns:
        missing.insert(0, "Date")
    if missing:
        raise DataFormatError(f"{season}: missing required columns {missing}")

    # Step 3: build the clean table column by column, keeping the row order of
    # the original file.
    table = pd.DataFrame(index=raw.index)
    table["season"] = pd.Series(season.label, index=raw.index, dtype="string")
    table["date"] = pd.to_datetime(raw["Date"].map(lambda text: _parse_date(text, season)))
    for column in COLUMNS:
        source = _find_source(raw, column)
        if source is None:
            # The column did not exist in this season: create it empty, so all
            # seasons share the same columns. Decimal columns mark "missing"
            # with NaN (not a number), the nullable types with pd.NA.
            missing_value = float("nan") if column.kind == "float" else pd.NA
            table[column.name] = pd.Series(
                missing_value, index=raw.index, dtype=_DTYPES[column.kind]
            )
        else:
            table[column.name] = _convert(raw[source], column, source, season)

    # Step 4: canonical team names, then an id such as "2526-inter-milan".
    # A club hosts each opponent exactly once per season, so season + home team
    # + away team identifies a match uniquely, and stays readable for humans.
    for side in ("home_team", "away_team"):
        table[side] = pd.Series(canonical_teams(table[side]), index=table.index, dtype="string")
    table["match_id"] = (
        season.code + "-" + table["home_team"].map(_slug) + "-" + table["away_team"].map(_slug)
    ).astype("string")

    # Put the columns in the documented order and enforce the documented types,
    # so the output never depends on how pandas guessed them.
    return table[list(SCHEMA)].astype(SCHEMA)


def parse_upcoming_odds(content: bytes, season: Season) -> pd.DataFrame:
    """Read the odds of Serie A's coming matches from the site's ``fixtures.csv``.

    The file lists the matches of the next few days of every league, with the
    same column names as the season files but, of course, no results. Only
    Serie A's rows are used: often there are none, between two rounds.

    Args:
        content: The file exactly as downloaded, as bytes.
        season: The season in progress, used in error messages.

    Returns:
        A table with ``home_team``, ``away_team`` and every ``odds_*`` column
        of :data:`SCHEMA`, one row per match.

    Raises:
        DataFormatError: The file is malformed.
        UnknownTeamError: A team name is not in the list of known clubs.
    """
    raw = _read_raw_table(content, season)
    raw = raw[raw["Div"] == LEAGUE_CODE] if "Div" in raw.columns else raw.iloc[:0]
    raw = raw.reset_index(drop=True)
    table = pd.DataFrame(index=raw.index)
    for side, source in (("home_team", "HomeTeam"), ("away_team", "AwayTeam")):
        names = raw[source] if source in raw.columns else pd.Series(dtype=str)
        table[side] = pd.Series(canonical_teams(names), index=raw.index, dtype="string")
    for column in COLUMNS:
        if column.name.startswith("odds_"):
            found = _find_source(raw, column)
            table[column.name] = (
                pd.Series(float("nan"), index=raw.index)
                if found is None
                else _convert(raw[found], column, found, season)
            )
    return table


def _read_raw_table(content: bytes, season: Season) -> pd.DataFrame:
    """Read the CSV file into a table where every cell is still plain text.

    We deliberately do not let pandas interpret the file directly: its
    automatic guessing would hide problems (it would, for instance, silently
    turn a malformed number into an empty cell). Instead we use Python's own
    ``csv`` reader, look at every row ourselves, and only then build the table.

    Quirks handled here:

    * **Text encoding.** Recent files start with an invisible "byte-order
      mark", which the ``utf-8-sig`` decoder removes. If the file is not valid
      UTF-8 we fall back to Latin-1, the usual encoding of older European files.
    * **Blank lines** are skipped.
    * **Unnamed columns.** Some old headers end with empty column names; the
      cells under them are dropped.
    * **Rows longer than the header.** Some old rows end with extra empty
      cells, which are harmless and ignored. A *non-empty* extra cell, though,
      means the values have shifted and no longer line up with their columns:
      that is an error.
    """
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = content.decode("latin-1")

    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        raise DataFormatError(f"{season}: the file is empty")
    header = [name.strip() for name in rows[0]]
    named = [name for name in header if name]
    if len(set(named)) != len(named):
        raise DataFormatError(f"{season}: duplicated column names in the header")

    records = []
    # Line numbers start at 2 because line 1 is the header; they are only used
    # to point at the right line in error messages.
    for line_number, row in enumerate(rows[1:], start=2):
        cells = [cell.strip() for cell in row]
        if not any(cells):
            continue
        if any(cells[len(header) :]):
            raise DataFormatError(f"{season}: line {line_number} has more values than columns")
        # Pair each cell with its column name, skipping unnamed columns.
        records.append({name: cell for name, cell in zip(header, cells, strict=False) if name})

    # A row shorter than the header lacks some keys; fill them with "" so every
    # cell of the table is text, like the others.
    return pd.DataFrame.from_records(records).fillna("")


def _find_source(raw: pd.DataFrame, column: Column) -> str | None:
    """Return which of ``column.sources`` exists in this file, or ``None`` if none does."""
    return next((source for source in column.sources if source in raw.columns), None)


def _parse_date(text: str, season: Season) -> datetime:
    """Read a date such as ``"27/08/05"`` or ``"22/08/2026"``.

    Files up to 2017-18 use two-digit years, later ones four-digit years. We
    tell them apart by length (8 or 10 characters). For two-digit years Python
    maps 69-99 to the 1900s and 00-68 to the 2000s, which is right for our
    1993-2026 range.
    """
    date_format = "%d/%m/%Y" if len(text) == 10 else "%d/%m/%y"
    try:
        return datetime.strptime(text, date_format)
    except ValueError as exc:
        raise DataFormatError(f"{season}: invalid date {text!r}") from exc


def _convert(values: pd.Series, column: Column, source: str, season: Season) -> pd.Series:
    """Convert a column of text cells to the type declared in ``column.kind``.

    Empty cells always become missing values. For numeric columns we are
    strict: any non-empty cell that is not a valid number (or, for whole-number
    columns, that has a fractional part) raises an error naming the column and
    showing a few bad values. Turning such cells into "missing" would be easier
    but would hide real problems in the data.

    Args:
        values: The text cells of the original column.
        column: The description of the target column.
        source: The original column name, used in error messages.
        season: The season being parsed, used in error messages.
    """
    text = values.astype("string")
    cells = text.where(text != "")  # every empty cell becomes a missing value
    if column.kind == "str":
        return cells

    # errors="coerce" turns unreadable cells into missing values; comparing
    # with the original cells then tells us which ones were unreadable.
    numbers: pd.Series = pd.to_numeric(cells, errors="coerce")
    invalid = cells.notna() & numbers.isna()
    if invalid.any():
        examples = cells[invalid].unique()[:3].tolist()
        raise DataFormatError(f"{season}: column {source!r} has non-numeric values {examples}")
    if column.kind == "float":
        return numbers.astype("float64")

    not_whole = numbers.notna() & (numbers % 1 != 0)
    if not_whole.any():
        raise DataFormatError(f"{season}: column {source!r} has non-integer values")
    return numbers.astype("Int64")


def _slug(name: str) -> str:
    """Turn a team name into a lowercase, URL-friendly word: ``"AC Milan"`` -> ``"ac-milan"``."""
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
