"""The Dixon-Coles model: the Poisson model with a correction for low scores.

**Why.** The Poisson model of :mod:`seriea.models.poisson` treats the goals of
the two sides as independent. Real scores are not quite like that: 0-0 and
1-1 are more common, and 1-0 and 0-1 less common, than independence allows.
Tested on Serie A, the Poisson model gave draws 23.6% of the probability
when 25.3% of matches were drawn (see ``docs/goals.md``).

**The fix** is the one Dixon and Coles proposed in 1997: one number, ``rho``,
that moves probability between the four lowest scores and leaves every other
score alone (the arithmetic is in :mod:`seriea.models.scores`). Everything
else is exactly the Poisson model: the same attack and defence strengths,
refitted every week on the matches before it, with the same treatment of
promoted teams.

**Learning rho.** Every week, right after the strengths are fitted, ``rho``
is set to the value that makes the scores of the window's matches most
likely, given the expected goals those strengths imply (with the same
time-decay weights, if any). Dixon and Coles fitted ``rho`` and the
strengths together; fitting them one after the other is a common
simplification, and a reasonable one, because ``rho`` hardly changes the
strengths: it only reshuffles probability among four scores whose expected
total of goals is the same.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from seriea.models.poisson import GOAL_COLUMNS, PoissonModel, TeamStrengths
from seriea.models.scores import dixon_coles_correction, fit_rho, score_probabilities

RHO_COLUMN = "low_score_rho"
"""The column holding the ``rho`` of the week of each match."""


class DixonColesModel(PoissonModel):
    """The Poisson model, with the Dixon-Coles correction re-estimated every week.

    It takes the same settings as :class:`~seriea.models.poisson.PoissonModel`,
    with its own defaults, chosen by ``seriea tune-dixon-coles`` on the tuning
    seasons 2005-06 to 2014-15 (see ``docs/goals.md``): a window of sixteen
    years, a ridge of 3 and a half-life of one year. With that half-life the
    window hardly matters any more (a match twelve years old counts less than
    0.03%): the decay decides how much the past counts. The search preferred
    a lighter ridge than the Poisson model's, as expected: with decay the
    evidence fades, so the prior needs to pull less.
    """

    name = "dixon-coles"
    extra_columns = (RHO_COLUMN,)

    rho_half_life_days: float | None = None
    """How fast matches fade when estimating ``rho``; ``None``, as for the strengths.

    A variant whose strengths forget quickly sets it: ``rho`` rests on the few
    matches that end in a low score, and needs a longer memory."""

    def __init__(
        self,
        window_days: int = 5840,
        ridge: float = 3.0,
        half_life_days: float | None = 365.0,
        covariates: Sequence[str] = (),
    ) -> None:
        super().__init__(
            window_days=window_days,
            ridge=ridge,
            half_life_days=half_life_days,
            covariates=covariates,
        )

    def _week_extras(
        self,
        strengths: TeamStrengths,
        window: pd.DataFrame,
        weights: np.ndarray | None,
    ) -> tuple[float, ...]:
        """The most likely ``rho`` for the window's scores, given this week's strengths."""
        if self.rho_half_life_days and self.half_life_days and weights is not None:
            # 0.5 ** (age / a) raised to a / b is 0.5 ** (age / b).
            weights = weights ** (self.half_life_days / self.rho_half_life_days)
        home, away = strengths.expected_goals(
            window["home_team"].tolist(),
            window["away_team"].tolist(),
            *(self._covariate_values(window) or (None, None)),
        )
        rho = fit_rho(
            home,
            away,
            window["home_goals"].to_numpy(dtype=int),
            window["away_goals"].to_numpy(dtype=int),
            weights,
        )
        return (rho,)

    def _score_tables(self, test: pd.DataFrame) -> np.ndarray:
        """The Poisson score tables, corrected with each match's ``rho``."""
        return score_tables(test)


def score_tables(table: pd.DataFrame) -> np.ndarray:
    """The probability of every score of each match, from its pre-match features.

    The ``rho`` fitted on the window always suits the window's matches,
    but a match of the week being forecast may expect more goals than any
    of them. If its ``rho`` would make one of its probabilities negative,
    it is brought back to the nearest value that does not, which can only
    happen for the most lopsided matches.

    Args:
        table: The matches, with the expected goals of both sides and
            :data:`RHO_COLUMN`, as :meth:`DixonColesModel.add_features` or
            :func:`seriea.upcoming.forecast_round` give them.

    Returns:
        ``scores[m, h, a]``, the probability that match ``m`` ends ``h``-``a``.
    """
    home, away = (table[column].to_numpy(dtype=float) for column in GOAL_COLUMNS)
    # Each match's own bounds (see seriea.models.scores.rho_bounds).
    low = np.maximum(-1.0 / home, -1.0 / away)
    high = np.minimum(1.0 / (home * away), 1.0)
    rho = np.clip(table[RHO_COLUMN].to_numpy(dtype=float), low, high)
    return dixon_coles_correction(score_probabilities(home, away), home, away, rho)
