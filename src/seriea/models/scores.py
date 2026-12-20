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

**The Dixon-Coles correction.** Real scores are not quite independent:
0-0 and 1-1 happen more often, and 1-0 and 0-1 less often, than two
independent Poisson counts allow, which is why a plain Poisson model gives
draws too little probability. Dixon and Coles (1997) fixed this with one
number, ``rho``, that multiplies the four lowest scores by::

    0-0: 1 - h*a*rho      0-1: 1 + h*rho      1-0: 1 + a*rho      1-1: 1 - rho

where h and a are the goals the home and away side are expected to score. A negative
``rho`` moves probability from 1-0 and 0-1 to 0-0 and 1-1; the four changes
cancel out exactly, so the table still adds up to 1, and every other score
is untouched. :func:`fit_rho` finds the ``rho`` that makes past scores most
likely; :func:`dixon_coles_correction` applies it.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import poisson

from seriea.recency import check_weights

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


def rho_bounds(home_mean: np.ndarray, away_mean: np.ndarray) -> tuple[float, float]:
    """The range of ``rho`` that keeps every corrected probability non-negative.

    Each of the four factors of the correction must stay at zero or above for
    every match: ``1 + h*rho >= 0`` and ``1 + a*rho >= 0`` set the lower end,
    ``1 - h*a*rho >= 0`` and ``1 - rho >= 0`` the upper one.

    Returns:
        The lowest and the highest allowed ``rho``.
    """
    home_mean = np.asarray(home_mean, dtype=float)
    away_mean = np.asarray(away_mean, dtype=float)
    # A side expected to score 0 goals sets no limit: 1/0 is infinite.
    with np.errstate(divide="ignore"):
        low = max(float(np.max(-1.0 / home_mean)), float(np.max(-1.0 / away_mean)))
        high = min(float(np.min(1.0 / (home_mean * away_mean))), 1.0)
    return low, high


def _low_score_factors(
    home_mean: np.ndarray, away_mean: np.ndarray, rho: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The four Dixon-Coles factors for 0-0, 0-1, 1-0 and 1-1, one value per match."""
    return (
        1.0 - home_mean * away_mean * rho,
        1.0 + home_mean * rho,
        1.0 + away_mean * rho,
        1.0 - rho,
    )


def dixon_coles_correction(
    scores: np.ndarray,
    home_mean: np.ndarray,
    away_mean: np.ndarray,
    rho: float | np.ndarray,
) -> np.ndarray:
    """Apply the Dixon-Coles correction to score tables from :func:`score_probabilities`.

    Args:
        scores: The score tables, one per match.
        home_mean: The expected goals of the home side, one per match.
        away_mean: The same for the away side.
        rho: The dependence between low scores: one value for every match, or
            one per match.

    Returns:
        New score tables; the input is not changed.

    Raises:
        ValueError: If ``rho`` would make a probability negative (see
            :func:`rho_bounds`).
    """
    home_mean = np.asarray(home_mean, dtype=float)
    away_mean = np.asarray(away_mean, dtype=float)
    rho = np.broadcast_to(np.asarray(rho, dtype=float), home_mean.shape)
    factors = _low_score_factors(home_mean, away_mean, rho)
    if any((factor < 0).any() for factor in factors):
        raise ValueError("rho is outside the range that keeps every probability non-negative")

    corrected = scores.copy()
    for (home_goals, away_goals), factor in zip(
        [(0, 0), (0, 1), (1, 0), (1, 1)], factors, strict=True
    ):
        corrected[:, home_goals, away_goals] *= factor
    return corrected


def fit_rho(
    home_mean: np.ndarray,
    away_mean: np.ndarray,
    home_goals: np.ndarray,
    away_goals: np.ndarray,
    weights: np.ndarray | None = None,
) -> float:
    """Find the ``rho`` that makes the scores of past matches most likely.

    The expected goals are taken as given (in the Dixon-Coles model they come
    from the attack and defence strengths), so only the four factors of the
    correction depend on ``rho``: matches that ended in any other score do
    not move it. Each factor is a straight line in ``rho``, so its logarithm
    is concave, and so is their (weighted) sum: the most likely ``rho`` is
    unique, and a search along one dimension finds it.

    Args:
        home_mean: The expected goals of the home side in each past match.
        away_mean: The same for the away side.
        home_goals: The goals the home side actually scored.
        away_goals: The goals the away side actually scored.
        weights: How much each match counts; 1 each if omitted.

    Returns:
        The most likely ``rho``, within :func:`rho_bounds`; 0 if no match ended
        in one of the four low scores.
    """
    home_mean = np.asarray(home_mean, dtype=float)
    away_mean = np.asarray(away_mean, dtype=float)
    home_goals = np.asarray(home_goals)
    away_goals = np.asarray(away_goals)
    weights = check_weights(weights, len(home_mean))

    # Which of the four low scores each match ended in (if any).
    cases = [
        (home_goals == 0) & (away_goals == 0),
        (home_goals == 0) & (away_goals == 1),
        (home_goals == 1) & (away_goals == 0),
        (home_goals == 1) & (away_goals == 1),
    ]
    if not any(case.any() for case in cases):
        return 0.0

    def minus_log_likelihood(rho: float) -> float:
        factors = _low_score_factors(home_mean, away_mean, np.full(home_mean.shape, rho))
        return -float(
            sum(
                np.sum(weights[case] * np.log(factor[case]))
                for case, factor in zip(cases, factors, strict=True)
            )
        )

    # Stay a hair inside the bounds, where every factor is strictly positive
    # and its logarithm finite.
    low, high = rho_bounds(home_mean, away_mean)
    margin = 1e-9 * (high - low)
    result = minimize_scalar(
        minus_log_likelihood, bounds=(low + margin, high - margin), method="bounded"
    )
    return float(result.x)
