"""Tests for the line-ups: reading them (``seriea.data.highlightly``) and saving them
(``seriea.data.lineups``).

A fake API serves a two-match season. The key used here is made up; one test
checks that it travels only in the request's header, never in an address.
"""

import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from seriea.data import highlightly
from seriea.data.highlightly import match_minutes, minute
from seriea.data.http import HttpClient
from seriea.data.lineups import (
    LINEUP_COLUMNS,
    announced_squads,
    import_research_lineups,
    load_lineups,
    update_lineups,
)
from seriea.seasons import Season
from tests.helpers import FakeResponse, FakeSession

KEY = "made-up-key"
SEASON = Season(2026)


def _side(name: str, first: int) -> dict[str, object]:
    """Eleven starters (numbered from ``first``) and five on the bench."""
    players = [{"id": first + number, "name": f"P{first + number}"} for number in range(16)]
    return {
        "name": name,
        "initialLineup": [players[:1], players[1:5], players[5:11]],
        "substitutes": players[11:],
    }


def _event(
    kind: str, time: str, team: str, player: int, other: int | None = None
) -> dict[str, Any]:
    return {
        "type": kind,
        "time": time,
        "team": {"name": team},
        "playerId": player,
        "assistingPlayerId": other,
    }


LINEUPS = {"homeTeam": _side("AC Milan", 100), "awayTeam": _side("AS Roma", 200)}
EVENTS = [
    _event("Goal", "10", "AC Milan", 105, 106),
    _event("Substitution", "60", "AC Milan", 105, 111),  # 105 off, 111 on
    _event("Substitution", "80", "AC Milan", 111, 112),  # and 111 off again
    _event("Substitution", "90+3", "AS Roma", 201, 211),
    _event("Red Card", "30", "AS Roma", 202),
]


def _match(number: int, day: str, home: str, away: str, state: str = "Finished") -> dict[str, Any]:
    return {
        "id": number,
        "date": f"{day}T18:00:00.000Z",
        "homeTeam": {"name": home},
        "awayTeam": {"name": away},
        "state": {"description": state},
    }


def _client(responses: dict[str, FakeResponse]) -> tuple[HttpClient, FakeSession]:
    session = FakeSession(responses)
    return HttpClient(session=session, min_interval=0), session  # type: ignore[arg-type]


def _api(*matches: dict[str, Any]) -> dict[str, FakeResponse]:
    """An API with these matches, all with the same line-ups and events."""
    listing = {"data": list(matches), "pagination": {"totalCount": len(matches)}}
    answers = {highlightly.matches_url(SEASON): FakeResponse(200, json.dumps(listing).encode())}
    for match in matches:
        number = match["id"]
        answers[highlightly.lineups_url(number)] = FakeResponse(200, json.dumps(LINEUPS).encode())
        answers[highlightly.events_url(number)] = FakeResponse(200, json.dumps(EVENTS).encode())
    return answers


@pytest.mark.parametrize(("text", "expected"), [("63", 63), ("45+2", 45), ("90+6", 90)])
def test_stoppage_time_counts_as_the_last_regular_minute(text: str, expected: int) -> None:
    """Every match lasts 90 minutes here, whatever the stoppage time."""
    assert minute(text) == expected


def test_minutes_follow_substitutions_and_red_cards() -> None:
    """Who comes on, who goes off, who is sent off and who never plays."""
    minutes = match_minutes(LINEUPS, EVENTS)

    milan, roma = minutes["AC Milan"], minutes["AS Roma"]
    assert len(milan) == len(roma) == 16  # the whole bench is there
    assert (milan[100], milan[105], milan[111], milan[112], milan[113]) == (90, 60, 20, 10, 0)
    assert (roma[201], roma[211], roma[202]) == (90, 1, 30)


def test_the_order_of_the_two_players_does_not_matter() -> None:
    """The API names them misleadingly: who is on the pitch is the one who goes off."""
    swapped = [
        {**event, "playerId": event["assistingPlayerId"], "assistingPlayerId": event["playerId"]}
        if event["type"] == "Substitution"
        else event
        for event in EVENTS
    ]
    assert match_minutes(LINEUPS, swapped) == match_minutes(LINEUPS, EVENTS)


def test_update_saves_the_played_matches_with_our_team_names(tmp_path: Path) -> None:
    """One row per player of the squad; matches still to be played are left out."""
    client, session = _client(
        _api(
            _match(1, "2026-08-22", "AC Milan", "AS Roma"),
            _match(2, "2027-01-10", "Inter", "Lecce", state="Not started"),
        )
    )

    saved = update_lineups(SEASON, KEY, data_dir=tmp_path, client=client)

    assert list(saved.columns) == list(LINEUP_COLUMNS)
    assert len(saved) == 32
    assert set(saved["home_team"]) == {"Milan"} and set(saved["team"]) == {"Milan", "Roma"}
    pd.testing.assert_frame_equal(load_lineups(tmp_path), saved)
    assert not any(KEY in url for url in session.requested)


def test_a_match_is_downloaded_once_and_the_latest_come_first(tmp_path: Path) -> None:
    """The free plan allows few requests: a run stops at its limit, the next one goes on."""
    api = _api(
        _match(1, "2026-08-22", "AC Milan", "AS Roma"),
        _match(2, "2026-08-29", "AS Roma", "AC Milan"),
    )
    client, session = _client(api)

    first = update_lineups(SEASON, KEY, data_dir=tmp_path, client=client, max_requests=3)
    assert set(first["home_team"]) == {"Roma"}
    assert len(session.requested) == 3

    session.requested.clear()
    second = update_lineups(SEASON, KEY, data_dir=tmp_path, client=client, max_requests=3)
    assert set(second["home_team"]) == {"Roma", "Milan"}
    assert highlightly.lineups_url(2) not in session.requested


def test_the_end_of_the_quota_is_not_an_error(tmp_path: Path) -> None:
    """When the API says "too many requests", what was found so far is saved."""
    api = _api(
        _match(1, "2026-08-22", "AC Milan", "AS Roma"),
        _match(2, "2026-08-29", "AS Roma", "AC Milan"),
    )
    api[highlightly.lineups_url(1)] = FakeResponse(429)
    client, _ = _client(api)

    saved = update_lineups(SEASON, KEY, data_dir=tmp_path, client=client)

    assert set(saved["home_team"]) == {"Roma"}


def test_a_match_without_line_ups_is_skipped(tmp_path: Path) -> None:
    """An empty line-up is not a squad where everybody was missing."""
    api = _api(_match(1, "2026-08-22", "AC Milan", "AS Roma"))
    empty = {side: {"name": "x", "initialLineup": [], "substitutes": []} for side in LINEUPS}
    api[highlightly.lineups_url(1)] = FakeResponse(200, json.dumps(empty).encode())
    client, _ = _client(api)

    assert update_lineups(SEASON, KEY, data_dir=tmp_path, client=client).empty


def test_the_squads_just_announced_are_read_without_being_saved(tmp_path: Path) -> None:
    """Before kick-off we know who is there, not how long he will play: nothing to save."""
    coming = _match(1, "2027-01-02", "AC Milan", "AS Roma", state="Not started")
    later = _match(2, "2027-01-02", "AS Roma", "AC Milan", state="Not started")
    later["date"] = "2027-01-02T20:45:00.000Z"
    api = _api(coming, later)
    api[highlightly.day_url(SEASON, date(2027, 1, 2))] = api[highlightly.matches_url(SEASON)]
    client, session = _client(api)
    now = datetime(2027, 1, 2, 17, 15, tzinfo=UTC)  # 45 minutes before the first

    squads = announced_squads(SEASON, KEY, now=now, client=client)

    assert list(squads.columns) == list(LINEUP_COLUMNS)
    assert len(squads) == 32 and set(squads["team"]) == {"Milan", "Roma"}
    assert (squads["minutes"] == 0).all()
    # The later match is hours away: asking would waste a request.
    assert highlightly.lineups_url(2) not in session.requested


def test_squads_not_announced_yet_are_simply_missing() -> None:
    """Until the line-ups are out the API answers with empty ones."""
    api = _api(_match(1, "2027-01-02", "AC Milan", "AS Roma", state="Not started"))
    api[highlightly.day_url(SEASON, date(2027, 1, 2))] = api[highlightly.matches_url(SEASON)]
    empty = {side: {**LINEUPS[side], "initialLineup": [], "substitutes": []} for side in LINEUPS}
    api[highlightly.lineups_url(1)] = FakeResponse(200, json.dumps(empty).encode())
    client, _ = _client(api)

    now = datetime(2027, 1, 2, 17, 15, tzinfo=UTC)
    assert announced_squads(SEASON, KEY, now=now, client=client).empty


def test_the_research_tables_become_the_same_table(tmp_path: Path) -> None:
    """The CC0 dataset gives the past; importing it keeps the current season's rows."""
    client, _ = _client(_api(_match(1, "2026-08-22", "AC Milan", "AS Roma")))
    update_lineups(SEASON, KEY, data_dir=tmp_path, client=client)
    folder = tmp_path / "research"
    folder.mkdir()
    pd.DataFrame(
        {
            "game_id": [7, 8],
            "competition_id": ["IT1", "GB1"],
            "season": [2015, 2015],
            "home_club_id": [1, 3],
            "away_club_id": [2, 4],
            "home_club_name": ["Juventus FC", "Arsenal FC"],
            "away_club_name": ["Udinese Calcio", "Chelsea FC"],
        }
    ).to_csv(folder / "games.csv.gz", index=False)
    pd.DataFrame(
        {
            "game_id": [7, 7],
            "player_id": [10, 20],
            "player_club_id": [1, 2],
            "minutes_played": [90, 45],
        }
    ).to_csv(folder / "appearances.csv.gz", index=False)
    pd.DataFrame(
        {"game_id": [7, 7, 7, 8], "player_id": [10, 11, 20, 30], "club_id": [1, 1, 2, 3]}
    ).to_csv(folder / "game_lineups.csv.gz", index=False)

    table = import_research_lineups(folder, data_dir=tmp_path)

    past = table[table["season"] == "2015-16"]
    assert past[["home_team", "away_team", "team", "minutes"]].to_numpy().tolist() == [
        ["Juventus", "Udinese", "Juventus", 90.0],
        ["Juventus", "Udinese", "Juventus", 0.0],
        ["Juventus", "Udinese", "Udinese", 45.0],
    ]
    assert (table["season"] == "2026-27").sum() == 32


def test_a_missing_table_says_what_to_do(tmp_path: Path) -> None:
    """Loading before the first update explains how to build the table."""
    with pytest.raises(FileNotFoundError, match="HIGHLIGHTLY_KEY"):
        load_lineups(tmp_path)
