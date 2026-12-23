"""The record of our forecasts, written down before the matches are played.

A backtest can be honest and still leave a doubt: whoever built the model
knew how those seasons had ended. A forecast written before the match leaves
none. So every time ``seriea predict`` makes a forecast, it adds a line per
match to ``data/forecasts.csv``, under three rules:

* **only before kick-off**: a match already started is never written;
* **lines are added, never changed**: a second forecast of the same match,
  for instance once the squads are out, is one more line, and ``made_at`` tells
  them apart;
* **everything needed to judge it later is there**: the probabilities in full,
  the bookmakers' at that moment, and what was known of the squads.

The file is plain text, so anybody can read it. Unlike the rest of the
``data`` folder it **cannot be rebuilt**: keep a copy if you clean the folder.

Nothing here scores the forecasts. The matches from 1 January 2027 are sealed
for the final check (:mod:`seriea.evaluation.holdout`), and counting how we are
doing along the way would be a way of peeking.
"""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from seriea import __version__, config
from seriea.data.storage import write_bytes_atomic
from seriea.forecasts import PROBABILITY_COLUMNS
from seriea.upcoming import BOOKMAKER_COLUMNS

RECORD_COLUMNS = (
    "made_at",
    "version",
    "season",
    "round",
    "kickoff",
    "home_team",
    "away_team",
    *PROBABILITY_COLUMNS,
    *BOOKMAKER_COLUMNS,
    "home_missing",
    "away_missing",
    "squads",
)
"""The columns of the record; ``version`` is that of this package."""

_MOMENTS = ["made_at", "kickoff"]


class RecordError(ValueError):
    """The record cannot be read or written; what it holds is left as it is."""


def record_path(data_dir: Path = config.DATA_DIR) -> Path:
    """Where the record is kept."""
    return data_dir / "forecasts.csv"


def load_record(data_dir: Path = config.DATA_DIR) -> pd.DataFrame:
    """Read the record, oldest forecast first; an empty table if there is none yet.

    Raises:
        RecordError: If the file does not have the expected columns.
    """
    path = record_path(data_dir)
    if not path.exists():
        return pd.DataFrame(columns=list(RECORD_COLUMNS))
    record = pd.read_csv(path)
    if list(record.columns) != list(RECORD_COLUMNS):
        raise RecordError(f"{path} does not have the expected columns: was it edited?")
    for column in _MOMENTS:
        record[column] = pd.to_datetime(record[column], utc=True, format="ISO8601")
    return record


def record_forecasts(
    forecast: pd.DataFrame, made_at: pd.Timestamp, *, data_dir: Path = config.DATA_DIR
) -> int:
    """Add to the record the forecasts of the matches that have not started.

    Args:
        forecast: The table of :func:`seriea.upcoming.forecast_round`.
        made_at: When the forecast was ready, with its time zone.
        data_dir: The root data folder (tests use a temporary one).

    Returns:
        How many lines were added.

    Raises:
        ValueError: If ``made_at`` has no time zone.
        RecordError: If the record on disk is not readable, or cannot be
            written, for instance because it is open in Excel.
    """
    if made_at.tzinfo is None:
        raise ValueError("The moment of a forecast needs its time zone")
    load_record(data_dir)  # only to be sure that it is what we think it is
    lines = forecast[forecast["kickoff"] > made_at].assign(
        made_at=made_at.tz_convert("UTC").isoformat(),
        version=__version__,
        kickoff=lambda table: table["kickoff"].map(lambda moment: moment.isoformat()),
    )[list(RECORD_COLUMNS)]
    if lines.empty:
        return 0
    path = record_path(data_dir)
    old = path.read_bytes() if path.exists() else b""
    text = io.StringIO()
    lines.to_csv(text, index=False, header=not old, lineterminator="\n")
    # The old lines are copied as they are, byte by byte.
    try:
        write_bytes_atomic(path, old + text.getvalue().encode())
    except PermissionError as error:
        raise RecordError(
            f"These forecasts were NOT recorded: {path} is in use. "
            "Close the program that has it open and run the command again"
        ) from error
    return len(lines)
