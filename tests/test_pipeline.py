"""Tests for building and loading the match table (``seriea.data.pipeline``).

These tests run the whole data flow (download, parse, add xG, validate, save,
load) against a fake website, a fake Internet Archive and a temporary folder,
so they never touch the internet or the real ``data/`` folder.
"""

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

from seriea.data import football_data as fd
from seriea.data import understat
from seriea.data.http import HttpClient, NotFoundError
from seriea.data.pipeline import load_matches, update_matches
from seriea.seasons import Season
from tests.helpers import (
    CDX,
    NEW_FORMAT_CSV,
    FakeResponse,
    FakeSession,
    cdx_key,
    cdx_response,
    understat_page,
    understat_record,
)

NOW = datetime(2026, 12, 17, tzinfo=UTC)
"""The moment most tests pretend to run at: in the middle of the 2026-27 season."""

JULY_2027 = datetime(2027, 7, 10, tzinfo=UTC)
"""A moment when 2026-27 is over and 2027-28 has not started (nor been published)."""

# A complete (tiny) 2026-27 on football-data.co.uk: two teams, each hosting the other once.
COMPLETE_SEASON_CSV = (
    b"Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,FTR\n"
    b"I1,22/08/2026,Inter,Monza,4,1,H\n"
    b"I1,20/01/2027,Monza,Inter,0,0,D\n"
)

NO_ARCHIVED_COPIES = {f"{CDX}*": cdx_response()}
"""Fake Internet Archive answers for when it holds no copy of anything."""


def make_client(responses: dict[str, FakeResponse]) -> tuple[HttpClient, FakeSession]:
    """A client wired to a fake session serving ``responses``, without polite pauses."""
    session = FakeSession(responses)
    return HttpClient(session=session, min_interval=0), session  # type: ignore[arg-type]


def test_update_saves_and_load_reads_back(tmp_path: Path) -> None:
    """What update_matches saves, load_matches reads back identically (values and types)."""
    season = Season(2026)
    client, _ = make_client({fd.season_url(season): FakeResponse(200, NEW_FORMAT_CSV)})

    saved = update_matches(season, season, data_dir=tmp_path, client=client, now=NOW)
    loaded = load_matches(tmp_path)

    pd.testing.assert_frame_equal(saved, loaded)
    assert len(loaded) == 2


def test_current_season_not_published_yet_is_skipped(tmp_path: Path) -> None:
    """In July the new season's file does not exist yet: that is skipped, not an error."""
    client, session = make_client(
        {fd.season_url(Season(2026)): FakeResponse(200, COMPLETE_SEASON_CSV), **NO_ARCHIVED_COPIES}
    )

    matches = update_matches(Season(2026), data_dir=tmp_path, client=client, now=JULY_2027)

    assert set(matches["season"]) == {"2026-27"}
    assert fd.season_url(Season(2027)) in session.requested  # it was attempted


def test_understat_xg_is_attached_to_finished_seasons(tmp_path: Path) -> None:
    """Once 2026-27 is over, its archived Understat xG is found and attached to the matches."""
    page = f"{understat.LEAGUE_PAGE}/2026"
    records = [
        understat_record("1", "2026-08-22 18:30:00", "Inter", "Monza", (4, 1), (2.5, 0.4)),
        understat_record("2", "2027-01-20 20:45:00", "Monza", "Inter", (0, 0), (0.6, 1.2)),
    ]
    snapshot = "https://web.archive.org/web/20270601000000id_/https://" + page
    client, _ = make_client(
        {
            fd.season_url(Season(2026)): FakeResponse(200, COMPLETE_SEASON_CSV),
            cdx_key(page): cdx_response(("20270601000000", "https://" + page, 150_000)),
            snapshot: FakeResponse(200, understat_page(records)),
            **NO_ARCHIVED_COPIES,
        }
    )

    matches = update_matches(Season(2026), data_dir=tmp_path, client=client, now=JULY_2027)

    assert list(matches["home_xg_understat"]) == pytest.approx([2.5, 0.6])
    assert list(matches["away_xg_understat"]) == pytest.approx([0.4, 1.2])


def test_missing_past_season_is_an_error(tmp_path: Path) -> None:
    """A past season must exist on the website: if its file is missing, the update fails."""
    client, _ = make_client({})
    with pytest.raises(NotFoundError):
        update_matches(Season(2024), Season(2024), data_dir=tmp_path, client=client, now=NOW)


def test_load_without_update_explains_what_to_do(tmp_path: Path) -> None:
    """Loading before any update fails with a message that says to run `seriea update`."""
    with pytest.raises(FileNotFoundError, match="seriea update"):
        load_matches(tmp_path)
