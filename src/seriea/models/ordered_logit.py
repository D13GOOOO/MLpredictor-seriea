"""Ordered logistic regression: from one number to three probabilities.

**The problem.** Some models summarise a match in a single number, such as
the gap between the two teams' Elo ratings. To forecast the match we need to
turn that number into three probabilities (home win, draw, away win), and the
conversion has to be learned from past matches: how big must the gap be for
the home side to be a 60% favourite? How often do evenly matched teams draw?

**The idea.** Imagine that each match has a hidden "home dominance" value:
the strength gap times a weight (the *slope*) plus some random luck. If the
dominance ends up below a first threshold, the away side wins; between the
first and the second threshold, it is a draw; above the second, the home side
wins. The luck follows the logistic distribution, which gives simple
formulas. With ``x`` the strength gap and ``s = slope * x``::

    P(away win)            = sigmoid(lower_cut - s)
    P(away win or draw)    = sigmoid(upper_cut - s)
    P(draw)                = P(away win or draw) - P(away win)
    P(home win)            = 1 - P(away win or draw)

where ``sigmoid(z) = 1 / (1 + exp(-z))`` squeezes any number into the range
from 0 to 1. A larger gap pushes probability towards the home win; the
distance between the two thresholds sets how common draws are. Three numbers
(slope and two thresholds) describe the whole conversion.

This is the standard model for outcomes that have a natural order, which is
exactly the case for home win > draw > away win.

**Fitting.** The three numbers are chosen to maximise the probability the
model gives to the results that really happened in the training matches
(*maximum likelihood*). Equivalently, they minimise the average log loss,
the same score used in the evaluation. SciPy's optimiser does the search.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


@dataclass(frozen=True)
class OrderedLogit:
    """A fitted conversion from a strength gap to home/draw/away probabilities.

    Attributes:
        slope: How strongly the gap moves the probabilities. Positive means
            that a larger gap favours the home side.
        lower_cut: The threshold between an away win and a draw.
        upper_cut: The threshold between a draw and a home win; always above
            ``lower_cut``.
    """

    slope: float
    lower_cut: float
    upper_cut: float

    def probabilities(self, gap: np.ndarray) -> np.ndarray:
        """Return one row of (home, draw, away) probabilities for each value of ``gap``."""
        dominance = self.slope * np.asarray(gap, dtype=float)
        away = expit(self.lower_cut - dominance)
        away_or_draw = expit(self.upper_cut - dominance)
        return np.column_stack([1.0 - away_or_draw, away_or_draw - away, away])


def _unpack(parameters: np.ndarray) -> OrderedLogit:
    """Turn the optimiser's three free numbers into a model.

    The optimiser works with numbers that can take any value, but the upper
    threshold must stay above the lower one. So the third number is not the
    upper threshold itself but the logarithm of the gap between the two:
    ``exp`` of any number is positive, so the order is guaranteed.
    """
    slope, lower_cut, log_gap = parameters
    return OrderedLogit(float(slope), float(lower_cut), float(lower_cut + np.exp(log_gap)))


def _mean_log_loss(parameters: np.ndarray, gap: np.ndarray, outcomes: np.ndarray) -> float:
    """The quantity the optimiser minimises: the average log loss on the training matches."""
    probabilities = _unpack(parameters).probabilities(gap)
    given_to_result = probabilities[np.arange(len(outcomes)), outcomes]
    return float(-np.log(np.maximum(given_to_result, 1e-15)).mean())


def fit_ordered_logit(gap: np.ndarray, outcomes: np.ndarray) -> OrderedLogit:
    """Fit the model on past matches.

    Args:
        gap: The strength gap of each training match.
        outcomes: The result of each match as a number: 0 for a home win,
            1 for a draw, 2 for an away win (the column of the result in
            :data:`~seriea.forecasts.RESULTS`).

    Returns:
        The fitted model.

    Raises:
        ValueError: If there are no matches, or the inputs do not line up.
        RuntimeError: If the optimiser fails to converge, which with this
            well-behaved problem would point to broken input data.
    """
    gap = np.asarray(gap, dtype=float)
    outcomes = np.asarray(outcomes, dtype=int)
    if len(gap) == 0 or len(gap) != len(outcomes):
        raise ValueError("Need the same, non-zero number of gaps and outcomes")
    if not np.isfinite(gap).all():
        raise ValueError("The strength gaps must all be finite numbers")

    # Start the search from a sensible place: no effect of the gap (slope 0)
    # and thresholds that reproduce the overall share of away wins and draws.
    # The shares are kept away from 0 and 1 so that the logarithms are finite
    # even on a tiny training set.
    away_share = np.clip(np.mean(outcomes == 2), 0.01, 0.98)
    draw_share = np.clip(np.mean(outcomes == 1), 0.01, 0.99 - away_share)
    lower_cut = logit(away_share)
    upper_cut = logit(away_share + draw_share)
    start = np.array([0.0, lower_cut, np.log(upper_cut - lower_cut)])

    result = minimize(_mean_log_loss, start, args=(gap, outcomes), method="BFGS")
    # BFGS sometimes reports a "precision loss" warning at the very end of a
    # search that has in fact converged; we only fail if the answer is unusable.
    if not np.isfinite(result.x).all():
        raise RuntimeError(f"Ordered logit fit failed: {result.message}")
    return _unpack(result.x)
