"""Tests for reading football-data.co.uk files (``seriea.data.football_data``).

Two groups of tests:

* **Parsing**: the old and the new file formats must both produce the same,
  documented table, and malformed files must be rejected with a clear error
  instead of being half-read.
* **Download cache**: a file is downloaded only when needed. The tests control
  "now" and the files' timestamps to simulate different moments in time.
"""

import os
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

from seriea.data import football_data as fd
from seriea.data.http import HttpClient
from seriea.seasons import Season
from seriea.teams import UnknownTeamError
from tests.helpers import NEW_FORMAT_CSV, OLD_FORMAT_CSV, FakeResponse, FakeSession

# --- Parsing ---------------------------------------------------------------------


def test_parses_old_format() -> None:
    """An old file is read correctly despite its quirks, and columns it lacks are empty."""
    table = fd.parse_season_csv(OLD_FORMAT_CSV, Season(2005))

    assert list(table.columns) == list(fd.SCHEMA)
    assert len(table) == 2  # the blank last line is not a match
    first = table.iloc[0]
    assert first["match_id"] == "0506-fiorentina-sampdoria"
    assert first["season"] == "2005-06"
    assert first["date"] == pd.Timestamp("2005-08-27")
    assert (first["home_goals"], first["away_goals"], first["result"]) == (2, 1, "H")
    assert first["odds_avg_home"] == pytest.approx(2.21)  # read from the old "BbAvH" column
    assert table["time"].isna().all()
    assert table["home_xg"].isna().all()
    assert table["odds_avg_close_home"].isna().all()


def test_parses_new_format() -> None:
    """A recent file is read correctly, byte-order mark, times, xG and closing odds included."""
    table = fd.parse_season_csv(NEW_FORMAT_CSV, Season(2026))

    first = table.iloc[0]
    assert first["date"] == pd.Timestamp("2026-08-22")
    assert first["time"] == "17:30"
    assert first["home_xg"] == pytest.approx(1.05)
    assert first["odds_avg_close_away"] == pytest.approx(17.22)


def test_dtypes_follow_the_schema() -> None:
    """Whatever the format, every column has exactly the type declared in SCHEMA."""
    for content, season in [(OLD_FORMAT_CSV, Season(2005)), (NEW_FORMAT_CSV, Season(2026))]:
        table = fd.parse_season_csv(content, season)
        assert {name: str(dtype) for name, dtype in table.dtypes.items()} == fd.SCHEMA


def test_rejects_non_numeric_goals() -> None:
    """A score that is not a number stops parsing, and the error names the column."""
    content = NEW_FORMAT_CSV.replace(b",4,1,H,", b",four,1,H,")
    with pytest.raises(fd.DataFormatError, match="FTHG"):
        fd.parse_season_csv(content, Season(2026))


def test_rejects_rows_longer_than_the_header() -> None:
    """A non-empty value beyond the last column means a shifted row: it is rejected."""
    content = OLD_FORMAT_CSV.replace(b"12.00,,,,", b"12.00,,,,surprise")
    with pytest.raises(fd.DataFormatError, match="more values than columns"):
        fd.parse_season_csv(content, Season(2005))


def test_rejects_missing_required_column() -> None:
    """A file without an essential column (here the result) is rejected."""
    content = OLD_FORMAT_CSV.replace(b"FTR,", b"XYZ,")
    with pytest.raises(fd.DataFormatError, match="FTR"):
        fd.parse_season_csv(content, Season(2005))


def test_rejects_unknown_team() -> None:
    """A team name the project does not know stops parsing instead of creating a new team."""
    content = NEW_FORMAT_CSV.replace(b"Monza", b"Atletico Mars")
    with pytest.raises(UnknownTeamError, match="Atletico Mars"):
        fd.parse_season_csv(content, Season(2026))


# --- Download cache ------------------------------------------------------------------


def make_client(season: Season) -> tuple[HttpClient, FakeSession]:
    """A client whose fake session serves the sample file at the address of ``season``."""
    session = FakeSession({fd.season_url(season): FakeResponse(200, NEW_FORMAT_CSV)})
    return HttpClient(session=session, min_interval=0), session  # type: ignore[arg-type]


def set_mtime(path: Path, when: datetime) -> None:
    """Pretend the file at ``path`` was downloaded at ``when``, by changing its timestamp."""
    os.utime(path, (when.timestamp(), when.timestamp()))


def test_downloads_once_then_uses_cache(tmp_path: Path) -> None:
    """Fetching the same season twice in a row downloads it only once."""
    season = Season(2026)
    client, session = make_client(season)
    now = datetime(2026, 12, 17, 12, tzinfo=UTC)

    path = fd.fetch_season(season, client, tmp_path, now=now)
    fd.fetch_season(season, client, tmp_path, now=now)

    assert path.read_bytes() == NEW_FORMAT_CSV
    assert len(session.requested) == 1


def test_refreshes_stale_file_of_running_season(tmp_path: Path) -> None:
    """A copy of a running season downloaded long ago is downloaded again."""
    season = Season(2026)
    client, session = make_client(season)
    path = fd.fetch_season(season, client, tmp_path)
    set_mtime(path, datetime(2026, 12, 1, tzinfo=UTC))  # 16 days before "now"

    fd.fetch_season(season, client, tmp_path, now=datetime(2026, 12, 17, tzinfo=UTC))

    assert len(session.requested) == 2


def test_never_refreshes_file_downloaded_after_season_end(tmp_path: Path) -> None:
    """A copy taken after the season ended is final, unless a refresh is explicitly requested."""
    season = Season(2024)
    client, session = make_client(season)
    path = fd.fetch_season(season, client, tmp_path)
    set_mtime(path, datetime(2025, 9, 15, tzinfo=UTC))  # after 2024-25 was over

    fd.fetch_season(season, client, tmp_path, now=datetime(2026, 12, 17, tzinfo=UTC))
    assert len(session.requested) == 1

    fd.fetch_season(season, client, tmp_path, refresh=True)
    assert len(session.requested) == 2
