"""Fatigue from the other competitions: rest across all of them, and the next cup match.

The rest feature of :mod:`seriea.context.schedule` counts Serie A matches
only, and between those almost every team rests three or seven days: it
found nothing (``docs/context.md``). The real differences in fatigue come
from the matches a club plays besides Serie A: a Thursday in the Europa
League before a Sunday in the league, a Coppa Italia tie in January. With
the table of those matches (:mod:`seriea.data.cups`) this module adds two
features, each a pair of columns:

``rest_all``
    The days since the side's previous match in any competition, in weeks,
    capped at two, like ``rest``: what the side has had to recover.
``next_cup``
    The days until the side's next cup match, in weeks, capped at two: a
    coach with a Champions League night three days later may rest his best
    players in the league. Cup fixtures are scheduled weeks in advance (the
    draw for a round always comes before the league matches that precede
    it), so the date is known before kick-off; the result of that match is
    not, and is not used.

Clubs without cup matches get the same values as without this module:
``rest_all`` equal to ``rest``, ``next_cup`` at its cap. Before the first
season of the cup table (1995-96) cup matches are unknown, so the values
there are those of a club without any.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from seriea.context.schedule import REST_CAP_DAYS

FIXTURE_COVARIATES = ("rest_all", "next_cup")
"""The names of the two features (each with a ``home_`` and an ``away_`` column)."""


def add_fixtures(matches: pd.DataFrame, cups: pd.DataFrame) -> pd.DataFrame:
    """Add ``rest_all`` and ``next_cup`` for both sides of every match.

    Args:
        matches: The match table, with ``date``, ``home_team`` and ``away_team``.
        cups: The cup matches (see :mod:`seriea.data.cups`), with ``date``,
            ``home_team`` and ``away_team``; played or still to be played.

    Returns:
        A copy of ``matches`` with ``home_rest_all``, ``away_rest_all``,
        ``home_next_cup`` and ``away_next_cup``, each between 0 and 2.
    """
    league_days = _days_by_team(matches)
    cup_days = _days_by_team(cups)
    no_days = np.array([], dtype="datetime64[D]")

    table = matches.copy()
    match_days = matches["date"].to_numpy().astype("datetime64[D]")
    for side in ("home", "away"):
        rest_all = np.empty(len(matches))
        next_cup = np.empty(len(matches))
        teams = matches[f"{side}_team"].to_numpy()
        for position, (team, day) in enumerate(zip(teams, match_days, strict=True)):
            cup = cup_days.get(team, no_days)
            # Every day the team plays, this match's own day included (so never empty).
            every = np.union1d(league_days.get(team, no_days), cup)
            # The last day before this match (any competition), and the first cup day after it.
            before = every[np.searchsorted(every, day, side="left") - 1] if every[0] < day else None
            after_index = np.searchsorted(cup, day, side="right")
            after = cup[after_index] if after_index < len(cup) else None
            rest_all[position] = _weeks(day - before if before is not None else None)
            next_cup[position] = _weeks(after - day if after is not None else None)
        table[f"{side}_rest_all"] = rest_all
        table[f"{side}_next_cup"] = next_cup
    return table


def _days_by_team(games: pd.DataFrame) -> dict[str, np.ndarray]:
    """For each team, the sorted days on which it played (or will play) in ``games``."""
    days = games["date"].to_numpy().astype("datetime64[D]")
    sides = pd.DataFrame(
        {
            "team": np.concatenate([games["home_team"].to_numpy(), games["away_team"].to_numpy()]),
            "day": np.concatenate([days, days]),
        }
    )
    return {
        str(team): np.unique(group["day"].to_numpy().astype("datetime64[D]"))
        for team, group in sides.groupby("team")
    }


def _weeks(gap: np.timedelta64 | None) -> float:
    """A gap in days as weeks, capped at :data:`REST_CAP_DAYS`; no gap counts as the cap."""
    if gap is None:
        return REST_CAP_DAYS / 7.0
    return min(int(gap.astype(int)), REST_CAP_DAYS) / 7.0
