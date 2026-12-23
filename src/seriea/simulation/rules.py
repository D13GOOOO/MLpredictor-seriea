"""The final table of a season, with Serie A's rules for teams level on points.

Since 2005-06, teams level on points are separated by, in this order:

1. the points won in the matches among them (with three or more teams, a
   small table of those matches only, the *classifica avulsa*);
2. the goal difference in the same matches;
3. the goal difference in the whole season;
4. the goals scored in the whole season;
5. a draw of lots.

Since 2022-23 there is an exception for the two places that matter most: if
the first two teams are level, or the last safe one and the first relegated,
they play **one more match**. Which two teams are involved is still decided by
the list above.

A simulation ranks thousands of seasons, so everything here is done on
arrays with one row per season: a table of 10,000 seasons takes a few
moments, where a loop would take minutes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

RELEGATED = 3
"""How many teams go down from Serie A, since 2004-05."""


@dataclass(frozen=True)
class Scores:
    """The scores of a season, or of many versions of it.

    Attributes:
        home: The number of the home team of each match, from 0.
        away: The number of the away team.
        home_goals: The goals of the home team: a row per season, a column
            per match.
        away_goals: The goals of the away team, in the same shape.
    """

    home: np.ndarray
    away: np.ndarray
    home_goals: np.ndarray
    away_goals: np.ndarray


@dataclass(frozen=True)
class FinalTable:
    """The final tables: a row per season, a column per team.

    Attributes:
        points: The points of each team.
        positions: The place of each team, from 1.
    """

    points: np.ndarray
    positions: np.ndarray


def final_table(
    scores: Scores,
    teams: int,
    rng: np.random.Generator,
    *,
    relegated: int = RELEGATED,
    play_off: np.ndarray | None = None,
) -> FinalTable:
    """Rank the teams of every season.

    Args:
        scores: Every match of the season.
        teams: How many teams take part.
        rng: The source of chance, for the draws of lots and the play-offs.
        relegated: How many teams go down.
        play_off: For the seasons with a play-off, the probability that the
            team of the row beats that of the column in it; ``None`` for the
            seasons without.
    """
    home, away = scores.home, scores.away
    margin = scores.home_goals - scores.away_goals
    home_points = np.where(margin > 0, 3, np.where(margin == 0, 1, 0))
    away_points = np.where(margin < 0, 3, np.where(margin == 0, 1, 0))
    seasons = len(margin)

    # won[s, i, j]: the points team i took from team j in season s, over
    # their two matches; ahead: the same for the goal difference.
    won = np.zeros((seasons, teams, teams), dtype=np.int32)
    ahead = np.zeros_like(won)
    for match, (i, j) in enumerate(zip(home, away, strict=True)):
        won[:, i, j] += home_points[:, match]
        won[:, j, i] += away_points[:, match]
        ahead[:, i, j] += margin[:, match]
        ahead[:, j, i] -= margin[:, match]
    points = won.sum(axis=2)
    side = np.eye(teams, dtype=np.int64)
    scored = scores.home_goals @ side[home] + scores.away_goals @ side[away]

    level = points[:, :, None] == points[:, None, :]
    criteria = (
        rng.random(points.shape),
        scored,
        ahead.sum(axis=2),
        (ahead * level).sum(axis=2),
        (won * level).sum(axis=2),
        points,
    )
    # lexsort takes the most important criterion last, and sorts upwards.
    order = np.lexsort(criteria, axis=1)[:, ::-1]

    if play_off is not None:
        for upper in (0, teams - relegated - 1):
            _play_off(order, upper, points, play_off, rng)
    positions = np.empty_like(order)
    np.put_along_axis(positions, order, np.arange(1, teams + 1)[None, :], axis=1)
    return FinalTable(points=points, positions=positions)


def _play_off(
    order: np.ndarray, upper: int, points: np.ndarray, win: np.ndarray, rng: np.random.Generator
) -> None:
    """Swap the teams in places ``upper`` and ``upper + 1`` where the second wins the extra match.

    Args:
        order: The teams of each season from first to last, changed in place.
        upper: The better of the two places, from 0.
        points: The points of each team in each season.
        win: The probability that the row's team beats the column's.
        rng: The source of chance.
    """
    first, second = order[:, upper].copy(), order[:, upper + 1].copy()
    season = np.arange(len(order))
    level = points[season, first] == points[season, second]
    swap = level & (rng.random(len(order)) < win[second, first])
    order[swap, upper], order[swap, upper + 1] = second[swap], first[swap]
