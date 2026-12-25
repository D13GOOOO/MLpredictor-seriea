"""What each side still has to play for: its position in the standings.

A team fighting for a European place or against relegation may play
differently from one with nothing left at stake. Two numbers describe where
a team stands before a match, both computed from the standings after the
matches of earlier days:

* ``europe_gap``: how many points the team is behind the last European
  place (negative when it is ahead of it);
* ``relegation_margin``: how many points it is above the first relegation
  place (zero or negative when it is in the zone).

Each is divided by the points the team can still win, plus one match's
worth: 6 points behind with 30 left to play is a different situation from 6
behind with 6 left. The ratios are clipped to between -2 and 2, since beyond
that the race is decided either way.

**What counts as known before kick-off.** The standings include only
matches played on earlier days: two matches on the same day do not see each
other. The format of the league (how many teams, how many go down) is
public before a season starts. Teams that have not played yet simply have 0
points, as they would in any table.

**The European places** are taken as the top four throughout: the number of
Champions League and Europa League places of Serie A has changed several
times, and the fourth place has been a European place in every season.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

STANDINGS_COLUMNS: list[str] = [
    "home_europe_gap",
    "away_europe_gap",
    "home_relegation_margin",
    "away_relegation_margin",
]
"""The columns that :func:`add_standings` adds."""

_CLIP = 2.0


@dataclass(frozen=True)
class LeagueFormat:
    """The shape of a league season, as needed to read its standings.

    Attributes:
        teams: How many teams take part.
        european_places: How many of the top positions count as European places.
        relegated: How many teams go down.
    """

    teams: int
    european_places: int
    relegated: int


def serie_a_format(season: str) -> LeagueFormat:
    """The format of a Serie A season, such as ``"2004-05"``.

    18 teams with 4 relegated until 2003-04; 20 teams with 3 relegated since
    2004-05. The top four count as European places throughout.
    """
    if int(season[:4]) < 2004:
        return LeagueFormat(teams=18, european_places=4, relegated=4)
    return LeagueFormat(teams=20, european_places=4, relegated=3)


def add_standings(
    matches: pd.DataFrame,
    league_format: Callable[[str], LeagueFormat] = serie_a_format,
) -> pd.DataFrame:
    """Add each side's gap to the European places and margin above relegation.

    Args:
        matches: The match table, sorted by date, with ``season``, ``date``,
            ``home_team``, ``away_team``, ``home_goals`` and ``away_goals``
            (empty for a match still to be played, which gives no points).
        league_format: The format of each season; Serie A's by default.

    Returns:
        A copy of ``matches`` with the :data:`STANDINGS_COLUMNS`.
    """
    values = np.zeros((len(matches), 4))
    position = 0  # the row of ``values`` being filled, in table order
    for season, games in matches.groupby("season", sort=False):
        league = league_format(str(season))
        points: dict[str, int] = {}
        played: dict[str, int] = {}
        for _, day in games.groupby("date", sort=False):
            # The standings before this day: the matches of earlier days only.
            standings = sorted(points.values(), reverse=True)
            standings += [0] * max(league.teams - len(standings), 0)  # teams yet to play
            europe_line = standings[league.european_places - 1]
            relegation_line = standings[league.teams - league.relegated]
            for home, away in zip(day["home_team"], day["away_team"], strict=True):
                row = []
                for team in (home, away):
                    left = 2 * (league.teams - 1) - played.get(team, 0)
                    scale = 3 * max(left, 0) + 3
                    own = points.get(team, 0)
                    row.append(((europe_line - own) / scale, (own - relegation_line) / scale))
                (home_gap, home_margin), (away_gap, away_margin) = row
                values[position] = (home_gap, away_gap, home_margin, away_margin)
                position += 1
            # Only now, after the whole day, do its results enter the standings.
            for home, away, home_goals, away_goals in zip(
                day["home_team"],
                day["away_team"],
                day["home_goals"],
                day["away_goals"],
                strict=True,
            ):
                if pd.isna(home_goals) or pd.isna(away_goals):
                    continue  # still to be played: no points, and not counted as played
                home_points = 3 if home_goals > away_goals else 1 if home_goals == away_goals else 0
                away_points = 3 if away_goals > home_goals else 1 if home_goals == away_goals else 0
                points[home] = points.get(home, 0) + home_points
                points[away] = points.get(away, 0) + away_points
                played[home] = played.get(home, 0) + 1
                played[away] = played.get(away, 0) + 1

    table = matches.copy()
    table[STANDINGS_COLUMNS] = np.clip(values, -_CLIP, _CLIP)
    return table
