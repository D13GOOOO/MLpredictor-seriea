"""Checks against the real websites: football-data.co.uk and the Internet Archive.

The other tests use hand-written samples, so they cannot notice if a website
changes its format. These tests download real data and verify that it still
parses, passes validation and agrees across sources:

* a few football-data.co.uk seasons, one per era of its format (1993-94,
  2005-06, 2024-25);
* the odds of the coming matches, whose file covers many leagues;
* one season of Understat xG from the Internet Archive (2023-24), joined to
  the football-data.co.uk matches of the same season.

They are skipped by default, because they need the internet and are slower.
Run them with::

    pytest -m network
"""

from pathlib import Path

import pytest

from seriea.data import football_data as fd
from seriea.data import understat
from seriea.data.fixtures import ODDS_URL
from seriea.data.http import HttpClient
from seriea.data.validation import validate_matches
from seriea.seasons import Season

pytestmark = pytest.mark.network  # marks every test in this file as a network test


@pytest.mark.parametrize("season", [Season(1993), Season(2005), Season(2024)])
def test_real_past_season_parses_and_validates(season: Season, tmp_path: Path) -> None:
    """A real past season downloads, parses, and passes every check, completeness included."""
    path = fd.fetch_season(season, HttpClient(), tmp_path)
    table = fd.parse_season_csv(path.read_bytes(), season)
    validate_matches(table, complete_seasons=[season.label])


def test_the_odds_of_the_coming_matches_parse() -> None:
    """The file changes every few days, and may well hold no Serie A match: it must parse anyway."""
    odds = fd.parse_upcoming_odds(HttpClient().get_bytes(ODDS_URL), Season.current())
    assert "odds_avg_home" in odds.columns


def test_archived_understat_season_is_complete_and_agrees(tmp_path: Path) -> None:
    """2023-24 is found complete in the Archive, and every match pairs up with football-data."""
    season = Season(2023)
    client = HttpClient()

    found = understat.fetch_season(season, client, tmp_path)
    assert found.complete

    matches = fd.parse_season_csv(fd.fetch_season(season, client, tmp_path).read_bytes(), season)
    joined = understat.attach_xg(matches, understat.records_to_table(found.records, season))
    assert joined["home_xg_understat"].notna().all()
