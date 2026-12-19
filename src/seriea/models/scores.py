"""From expected goals to the probability of every score.

Some models (the Poisson model of :mod:`seriea.models.poisson`, and later
Dixon-Coles and the season simulation) do not predict the result of a match
directly. They predict how many goals each side is expected to score, and
everything else follows from there: the chance of a 2-1, of a home win, of
more than 2.5 goals. This module does that arithmetic, once, for all of them.

**The Poisson distribution.** If goals arrive at random moments during a
match, at a steady average rate, the number scored follows a Poisson
distribution: with an average of ``mean`` goals, the probability of exactly
``k`` goals is::

    P(k) = mean**k * exp(-mean) / k!

It is a simplification (teams change their play with the score, and red
cards change the rates), but a famously good one for football: Maher (1982)
built the first football model on it, and most models since are refinements.

**From goals to scores.** Taking the goals of the two sides as independent,
the probability of a score such as 2-1 is P(home scores 2) times P(away
scores 1). The result is a table with a row for each number of home goals
and a column for each number of away goals; the home wins are the cells
below the diagonal (more home goals than away), the draws the diagonal, the
away wins the cells above it.

The table stops at :data:`MAX_GOALS` goals per side. The probability of more
is tiny (below one in a hundred million for the averages seen in Serie A),
and the table is rescaled so that it adds up to exactly 1.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import poisson

MAX_GOALS = 10
"""The largest number of goals per side kept in a score table (0 to 10)."""


def score_probabilities(
    home_mean: np.ndarray, away_mean: np.ndarray, max_goals: int = MAX_GOALS
) -> np.ndarray:
    """Return the probability of every score, for each match.

    Args:
        home_mean: The number of goals the home side is expected to score, one
            value per match.
        away_mean: The same for the away side.
        max_goals: The largest number of goals per side to consider.

    Returns:
        An array of shape ``(matches, max_goals + 1, max_goals + 1)``:
        ``scores[m, h, a]`` is the probability that match ``m`` ends ``h``-``a``.
        Each match's table adds up to 1.

    Raises:
        ValueError: If an expected number of goals is negative, infinite or
            missing.
    """
    home_mean = np.asarray(home_mean, dtype=float)
    away_mean = np.asarray(away_mean, dtype=float)
    for means in (home_mean, away_mean):
        if not np.isfinite(means).all() or (means < 0).any():
            raise ValueError("The expected goals must be finite numbers, zero or more")

    goals = np.arange(max_goals + 1)
    # One row per match, one column per number of goals: P(side scores k).
    home = np.asarray(poisson.pmf(goals[None, :], home_mean[:, None]), dtype=float)
    away = np.asarray(poisson.pmf(goals[None, :], away_mean[:, None]), dtype=float)
    # The outer product of the two rows gives each match's score table.
    scores: np.ndarray = home[:, :, None] * away[:, None, :]
    normalised: np.ndarray = scores / scores.sum(axis=(1, 2), keepdims=True)
    return normalised


def result_probabilities(scores: np.ndarray) -> np.ndarray:
    """Add up a score table into home win, draw and away win, one row per match.

    The columns follow the order of :data:`seriea.forecasts.PROBABILITY_COLUMNS`,
    so the result can be passed straight to :func:`seriea.forecasts.make_forecast`.
    """
    # np.tril(..., -1) keeps the cells below the diagonal (home goals > away
    # goals); np.triu(..., 1) those above it.
    home = np.tril(scores, -1).sum(axis=(1, 2))
    draw = np.trace(scores, axis1=1, axis2=2)
    away = np.triu(scores, 1).sum(axis=(1, 2))
    return np.column_stack([home, draw, away])


def over_probability(scores: np.ndarray, line: float = 2.5) -> np.ndarray:
    """The probability that more than ``line`` goals are scored in all, for each match.

    The usual betting line is 2.5: "over" means three goals or more.
    """
    goals = np.arange(scores.shape[1])
    total = goals[:, None] + goals[None, :]  # total goals of every cell of the table
    return np.asarray(scores[:, total > line].sum(axis=1), dtype=float)
