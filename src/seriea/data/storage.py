"""Writing files to disk safely.

Writing a file takes time. If the program is interrupted halfway (an error, a
closed terminal, a power cut) the file is left half-written, and the next run
might read that broken file as if it were good.

The functions here avoid that with a standard technique called an *atomic
write*: the content is first written to a temporary file next to the target,
and only when that is complete is the temporary file renamed over the target.
Renaming is a single, instantaneous operation (``os.replace``), so anyone
reading the target sees either the complete old version or the complete new
one, never something in between.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

from seriea.seasons import Season


def write_bytes_atomic(path: Path, content: bytes) -> None:
    """Write ``content`` to ``path`` atomically, creating missing folders.

    Used for downloaded files, which are stored exactly as received.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(content)
    os.replace(tmp, path)


def write_parquet_atomic(frame: pd.DataFrame, path: Path) -> None:
    """Save the table ``frame`` to ``path`` in Parquet format, atomically.

    Parquet is a compact file format designed for tables. Unlike CSV it keeps
    the type of every column (dates stay dates, whole numbers stay whole
    numbers, missing values stay missing), so a table reads back exactly as it
    was saved. The row index is not saved: it is just the row number and is
    recreated when reading.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    frame.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def modified_at(path: Path) -> datetime:
    """Return when the file at ``path`` was last written.

    The time comes from the file system and is returned in UTC with its time
    zone attached, so it can be safely compared with other UTC times
    regardless of the computer's local time zone or daylight saving.
    """
    return datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)


def cache_is_fresh(path: Path, season: Season, now: datetime, max_age: timedelta) -> bool:
    """Decide whether a downloaded copy of a file about ``season`` can be reused.

    The rule every downloader in the project follows: a copy is good forever
    if it was downloaded after the season had ended, since the file cannot
    change any more; otherwise it is good while it is younger than
    ``max_age``, because the season may still be running.

    The download time is read from the file's "last modified" timestamp, which
    the operating system updates every time we write the file.
    """
    downloaded = modified_at(path)
    downloaded_after_season = downloaded.date() > season.last_possible_date
    return downloaded_after_season or now - downloaded < max_age
