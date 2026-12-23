"""Tests for the fixture list (``seriea.data.fixtures``).

A fake football-data.org serves a league of four teams; a fake
football-data.co.uk serves the odds of the coming matches. The key is made up.
"""

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from seriea.data import fixtures as source
from seriea.data.fixtures import load_fixtures, parse_fixtures, update_fixtures
from seriea.data.football_data import DataFormatError, parse_upcoming_odds
from seriea.data.http import DownloadError, HttpClient
from seriea.seasons import Season
from tests.helpers import FakeResponse, FakeSession

KEY = "made-up-key"
SEASON = Season(2026)
TEAMS = ("FC Internazionale Milano", "SS Lazio", "Bologna FC 1909", "US Sassuolo Calcio")

ODDS_CSV = (
    "Div,Date,Time,HomeTeam,AwayTeam,Referee,AvgH,AvgD,AvgA,Avg>2.5,Avg<2.5,AvgCH,AvgCD,AvgCA\n"
    "E0,02/01/2027,15:00,Arsenal,Chelsea,,1.80,3.60,4.50,1.90,1.95,,,\n"
    "I1,02/01/2027,14:00,Inter,Lazio,,1.50,4.20,6.50,1.75,2.05,,,\n"
).encode("utf-8-sig")


def _answer() -> dict[str, Any]:
    """Every team against every other, home and away: the first match is over, one is not dated."""
    pairs = [(home, away) for home in TEAMS for away in TEAMS if home != away]
    matches = [
        {
            "utcDate": f"2027-01-{number + 1:02d}T17:00:00Z",
            "status": "TIMED",
            "matchday": 1 + number // 2,
            "homeTeam": {"name": home},
            "awayTeam": {"name": away},
        }
        for number, (home, away) in enumerate(pairs)
    ]
    matches[0]["status"] = "FINISHED"
    matches[-1]["status"] = "SCHEDULED"
    return {"matches": matches}


def _client(odds: FakeResponse | None = None) -> tuple[HttpClient, FakeSession]:
    session = FakeSession(
        {
            source.fixtures_url(SEASON): FakeResponse(200, json.dumps(_answer()).encode()),
            source.ODDS_URL: odds or FakeResponse(200, ODDS_CSV),
        }
    )
    return HttpClient(session=session, min_interval=0), session  # type: ignore[arg-type]


def test_fixtures_have_our_names_and_an_exact_kick_off() -> None:
    """One row per match, in order of time, with what is settled and what is not."""
    table = parse_fixtures(_answer(), SEASON)

    assert len(table) == 12
    first, last = table.iloc[0], table.iloc[-1]
    assert (first["home_team"], first["away_team"], first["round"]) == ("Inter", "Lazio", 1)
    assert first["kickoff"] == pd.Timestamp("2027-01-01 17:00", tz="UTC")
    assert first["finished"] and first["confirmed"]
    assert not last["finished"] and not last["confirmed"]
    assert table["kickoff"].is_monotonic_increasing


def test_an_incomplete_calendar_is_refused() -> None:
    """A season where some match is missing, or listed twice, would mislead a simulation."""
    answer = _answer()
    missing = {"matches": answer["matches"][1:]}
    twice = {"matches": [*answer["matches"][1:], answer["matches"][1]]}
    for wrong in (missing, twice):
        with pytest.raises(DataFormatError, match="2026-27"):
            parse_fixtures(wrong, SEASON)


def test_the_odds_of_the_coming_matches_are_only_serie_a_s() -> None:
    """The file covers many leagues, whose teams we do not know."""
    odds = parse_upcoming_odds(ODDS_CSV, SEASON)

    assert odds[["home_team", "away_team"]].to_numpy().tolist() == [["Inter", "Lazio"]]
    assert odds.loc[0, "odds_avg_home"] == 1.50
    assert odds.loc[0, "odds_avg_under_2_5"] == 2.05
    assert pd.isna(odds.loc[0, "odds_avg_close_home"])


def test_a_file_without_serie_a_gives_no_odds() -> None:
    """During the breaks the file has no Serie A match: a normal day, not an error."""
    only_england = b"\n".join(ODDS_CSV.splitlines()[:2])
    odds = parse_upcoming_odds(only_england, SEASON)
    assert odds.empty and "odds_avg_home" in odds.columns


def test_update_saves_fixtures_and_odds_together(tmp_path: Path) -> None:
    """The odds sit beside their match, empty for the others; the key is in no address."""
    client, session = _client()

    saved = update_fixtures(SEASON, KEY, data_dir=tmp_path, client=client)

    pd.testing.assert_frame_equal(load_fixtures(tmp_path), saved)
    assert saved["odds_avg_home"].notna().sum() == 1
    assert not any(KEY in url for url in session.requested)


def test_the_odds_are_welcome_but_not_necessary(tmp_path: Path) -> None:
    """If their site does not answer, the fixtures are saved all the same."""
    client, _ = _client(odds=FakeResponse(429))
    saved = update_fixtures(SEASON, KEY, data_dir=tmp_path, client=client)
    assert len(saved) == 12 and saved["odds_avg_home"].isna().all()


def test_a_failure_of_the_fixtures_is_an_error(tmp_path: Path) -> None:
    """Without them there is nothing to save, and the old list must not be touched."""
    client = HttpClient(session=FakeSession({}), min_interval=0)  # type: ignore[arg-type]
    with pytest.raises(DownloadError):
        update_fixtures(SEASON, KEY, data_dir=tmp_path, client=client)
    with pytest.raises(FileNotFoundError, match="FOOTBALL_DATA_ORG_KEY"):
        load_fixtures(tmp_path)
