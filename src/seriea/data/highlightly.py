"""Reading line-ups from Highlightly, the source for the season in progress.

`Highlightly <https://highlightly.net/football-api/>`_ is a football API with a
free plan: 100 requests a day, line-ups with the bench and the events of every
match. Each user needs a key of their own, free after registering, given to
this project in the ``HIGHLIGHTLY_KEY`` environment variable. It is sent in
the header of each request, never in an address, so that it cannot end up in
a log. The terms allow storing the data and using it in one's own programs;
they forbid passing it on (it stays in the ``data`` folder, which is not in the
repository) and using it for any betting operation.

The API has no "minutes played", so :func:`match_minutes` works them out from
who starts, who comes on and who goes off. ``docs/players.md`` describes how
the source was checked.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import date
from typing import Any
from urllib.parse import urlencode

from seriea.data.http import HttpClient
from seriea.seasons import Season

BASE_URL = "https://soccer.highlightly.net"

SERIE_A_ID = 115669
"""Highlightly's number for the Italian Serie A."""

PAGE_SIZE = 100
"""The most matches one request can list."""

MATCH_MINUTES = 90
"""Every match counts as 90 minutes, stoppage time included."""


def matches_url(season: Season, offset: int = 0) -> str:
    """The address listing the matches of ``season``, from number ``offset`` on."""
    query = {
        "leagueId": SERIE_A_ID,
        "season": season.start_year,
        "limit": PAGE_SIZE,
        "offset": offset,
    }
    return f"{BASE_URL}/matches?{urlencode(query)}"


def day_url(season: Season, day: date) -> str:
    """The address listing the matches of one day."""
    query = {
        "leagueId": SERIE_A_ID,
        "season": season.start_year,
        "date": day.isoformat(),
        "limit": PAGE_SIZE,
    }
    return f"{BASE_URL}/matches?{urlencode(query)}"


def lineups_url(match: int) -> str:
    """The address of the line-ups of a match."""
    return f"{BASE_URL}/lineups/{int(match)}"


def events_url(match: int) -> str:
    """The address of the events (goals, cards, substitutions) of a match."""
    return f"{BASE_URL}/events/{int(match)}"


def fetch(client: HttpClient, url: str, key: str) -> Any:
    """Ask the API for ``url`` and decode its answer."""
    return json.loads(client.get_bytes(url, headers={"x-rapidapi-key": key}))


def season_matches(client: HttpClient, season: Season, key: str) -> Iterator[list[dict[str, Any]]]:
    """List the matches of ``season``, a page (one request) at a time."""
    offset = 0
    while True:
        answer = fetch(client, matches_url(season, offset), key)
        page = answer["data"]
        yield page
        offset += len(page)
        if not page or offset >= answer["pagination"]["totalCount"]:
            return


def minute(text: str) -> int:
    """The minute of an event: ``"63"`` is 63, ``"45+2"`` is 45."""
    return min(int(text.split("+")[0]), MATCH_MINUTES)


def match_minutes(
    lineups: dict[str, Any], events: list[dict[str, Any]]
) -> dict[str, dict[int, int]]:
    """The minutes played by everyone in the two squads of a match.

    In a substitution the API calls ``playerId`` the player who goes off and
    ``assistingPlayerId`` the one who comes on, the opposite of what its other
    names suggest. Rather than trusting the names, we look at who is on the
    pitch: that is the one who goes off. Someone who comes on in stoppage
    time has played one minute.

    Args:
        lineups: The API's answer for the line-ups.
        events: The API's answer for the events, in order of time.

    Returns:
        For each team (the API's name), the minutes of each player of the
        squad, 0 for those who stayed on the bench. A side without exactly
        eleven starters is given no players: its line-up is not known.
    """
    result: dict[str, dict[int, int]] = {}
    for side in ("homeTeam", "awayTeam"):
        team = lineups[side]
        starters = [player["id"] for row in team.get("initialLineup") or [] for player in row]
        bench = [player["id"] for player in team.get("substitutes") or []]
        if len(starters) != 11:
            result[team["name"]] = {}
            continue
        minutes = dict.fromkeys([*starters, *bench], 0)
        came_on = dict.fromkeys(starters, 0)  # who is on the pitch, and since when
        for event in events:
            if event["team"]["name"] != team["name"]:
                continue
            now, one = minute(event["time"]), event.get("playerId")
            if event["type"] == "Red Card" and one in came_on:
                minutes[one] = now - came_on.pop(one)
            elif event["type"] == "Substitution":
                other = event.get("assistingPlayerId")
                leaving, entering = (one, other) if one in came_on else (other, one)
                if leaving in came_on:
                    minutes[leaving] = now - came_on.pop(leaving)
                if entering in minutes:
                    came_on[entering] = min(now, MATCH_MINUTES - 1)
        for player, since in came_on.items():
            minutes[player] = MATCH_MINUTES - since
        result[team["name"]] = minutes
    return result
