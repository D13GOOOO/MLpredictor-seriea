"""The market's expected goals, and the *model + market* track.

**Why.** The bookmakers' odds are the best forecasts available (see
:mod:`seriea.models.bookmakers`), and they are known before kick-off:
football-data.co.uk collects the average odds two or three days before each
match. Two questions follow. Can the market's view be turned into the same
form as our goals models, expected goals and a probability for every score,
so that it can feed the season simulation? And does our model know anything
the market does not?

**The market's expected goals.** The odds on home win, draw and away win,
and on more or fewer than 2.5 goals, are four prices; with the margin removed
they give three independent probabilities: home win, away win and over 2.5
(the draw and the under follow). The Dixon-Coles model turns two numbers,
the expected goals of each side, into exactly those probabilities. So for
each match :func:`implied_goals` finds the two expected goals whose
probabilities come closest to the market's (three equations, two unknowns:
least squares). It uses the match's own ``rho``, the one the Dixon-Coles
model estimated from the scores of earlier weeks. The Asian handicap, a
fifth price, is not used: it prices the same goal difference again.

**Model + market.** :class:`MarketModel` combines the two views on the scale
where goals models work, the logarithm of the expected goals::

    log(goals) = (1 - weight) * log(market's goals) + weight * log(model's goals)

``weight`` is the model's share: 0 gives the market alone, 1 the
Dixon-Coles model alone. A weight above 0 that improves on the market means
the model knows something the market does not. The weight is chosen on the
tuning seasons (``seriea tune-market``, see ``docs/market.md``), and this
track is always reported apart from the models built on football data alone.
Matches without odds are forecast by the model alone.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from seriea.models.bookmakers import implied_over_probability, implied_probabilities, odds_columns
from seriea.models.dixon_coles import RHO_COLUMN, DixonColesModel
from seriea.models.poisson import GOAL_COLUMNS
from seriea.models.scores import (
    dixon_coles_correction,
    over_probability,
    result_probabilities,
    score_probabilities,
)

MARKET_GOAL_COLUMNS = ["home_goals_market", "away_goals_market"]
"""The columns holding the market's expected goals of each side."""

DEFAULT_WEIGHT = 0.0
"""The model's share chosen by ``seriea tune-market`` on the tuning seasons.

Every share from 0.05 to 1 made the market's forecasts worse, so none passed
the selection rule and the track is the market alone (``docs/market.md``)."""

MARKET_SOURCES = ("avg", "avg_close")
"""The odds with both result and over/under prices: a few days before, or at kick-off."""

_ITERATIONS = 50
_STEP = 1e-6  # for the numerical derivatives, on the log scale
_MAX_MOVE = 0.5  # the largest change of a log expected goal in one iteration


def implied_goals(
    results: np.ndarray, over: np.ndarray, rho: np.ndarray, line: float = 2.5
) -> tuple[np.ndarray, np.ndarray]:
    """The expected goals of each side that reproduce the market's probabilities.

    For each match, the two expected goals whose Dixon-Coles probabilities of
    home win, away win and more than ``line`` goals are closest to the
    market's, in the least-squares sense. The search works on the logarithm
    of the expected goals (so they stay positive) with the Gauss-Newton
    method, all matches at once: each step solves a small linear
    least-squares problem per match, with the derivatives estimated
    numerically.

    Args:
        results: The market's probabilities of home win, draw and away win,
            one row per match, margin removed.
        over: The market's probability of more than ``line`` goals.
        rho: The Dixon-Coles ``rho`` of each match.
        line: The over/under line of ``over``.

    Returns:
        The expected goals of the home and of the away side; empty (NaN) for
        matches with a missing input.
    """
    home = np.full(len(over), np.nan)
    away = np.full(len(over), np.nan)
    known = np.isfinite(results).all(axis=1) & np.isfinite(over) & np.isfinite(rho)
    if not known.any():
        return home, away

    target = np.column_stack([results[known, 0], results[known, 2], over[known]])
    rho_known = rho[known]

    def gaps(log_goals: np.ndarray) -> np.ndarray:
        """How far the model's three probabilities are from the market's, per match."""
        home_mean, away_mean = np.exp(log_goals[:, 0]), np.exp(log_goals[:, 1])
        # Keep rho where no probability turns negative, as the Dixon-Coles model does.
        low = np.maximum(-1.0 / home_mean, -1.0 / away_mean)
        high = np.minimum(1.0 / (home_mean * away_mean), 1.0)
        scores = dixon_coles_correction(
            score_probabilities(home_mean, away_mean),
            home_mean,
            away_mean,
            np.clip(rho_known, low, high),
        )
        outcome = result_probabilities(scores)
        model = np.column_stack([outcome[:, 0], outcome[:, 2], over_probability(scores, line)])
        difference: np.ndarray = model - target
        return difference

    log_goals = np.tile(np.log([1.4, 1.1]), (int(known.sum()), 1))
    for _ in range(_ITERATIONS):
        current = gaps(log_goals)
        jacobian = np.stack(
            [(gaps(log_goals + _STEP * unit) - current) / _STEP for unit in np.eye(2)], axis=2
        )
        normal = np.einsum("mki,mkj->mij", jacobian, jacobian) + 1e-12 * np.eye(2)
        gradient = np.einsum("mki,mk->mi", jacobian, current)
        move = np.clip(np.linalg.solve(normal, gradient[..., None])[..., 0], -_MAX_MOVE, _MAX_MOVE)
        log_goals -= move
        if np.abs(move).max() < 1e-10:
            break

    home[known], away[known] = np.exp(log_goals[:, 0]), np.exp(log_goals[:, 1])
    return home, away


class MarketModel(DixonColesModel):
    """The Dixon-Coles model with its expected goals pulled towards the market's.

    Args:
        weight: The model's share, between 0 (the market alone) and 1 (the
            Dixon-Coles model alone); :data:`DEFAULT_WEIGHT` by default.
        source: Which odds: ``"avg"`` (a few days before the match, the
            default) or ``"avg_close"`` (at kick-off, from 2019-20).
        window_days, ridge, half_life_days: The Dixon-Coles model's
            settings (its own defaults if left out).

    Raises:
        ValueError: If the weight is not a share or the odds are unknown.
    """

    extra_columns = (RHO_COLUMN,)

    def __init__(
        self,
        weight: float = DEFAULT_WEIGHT,
        source: str = "avg",
        window_days: int = 5840,
        ridge: float = 3.0,
        half_life_days: float | None = 365.0,
    ) -> None:
        if not 0.0 <= weight <= 1.0:
            raise ValueError(f"The model's weight must be between 0 and 1, not {weight}")
        if source not in MARKET_SOURCES:
            raise ValueError(f"Unknown odds {source!r}; available: {', '.join(MARKET_SOURCES)}")
        super().__init__(window_days=window_days, ridge=ridge, half_life_days=half_life_days)
        self.weight = weight
        self.source = source
        self.name = (
            f"market goals ({source})"
            if weight == 0.0
            else f"model + market ({source}, {weight:g})"
        )

    def add_features(self, matches: pd.DataFrame) -> pd.DataFrame:
        """Add the model's expected goals and ``rho``, then the market's expected goals.

        The market's goals of a match depend only on its own odds and on the
        ``rho`` of its week, which comes from earlier matches: nothing later
        is used.
        """
        table = super().add_features(matches.drop(columns=MARKET_GOAL_COLUMNS, errors="ignore"))
        results = implied_probabilities(table[odds_columns(self.source)])
        over = implied_over_probability(table, self.source).to_numpy()
        home, away = implied_goals(results, over, table[RHO_COLUMN].to_numpy(dtype=float))
        table[MARKET_GOAL_COLUMNS[0]] = home
        table[MARKET_GOAL_COLUMNS[1]] = away
        return table

    def _score_tables(self, test: pd.DataFrame) -> np.ndarray:
        """The Dixon-Coles score tables of the combined expected goals.

        Where the market has no expected goals (no odds), the model's own are
        used.
        """
        model = test[GOAL_COLUMNS].to_numpy(dtype=float)
        market = test[MARKET_GOAL_COLUMNS].to_numpy(dtype=float)
        priced = np.isfinite(market).all(axis=1)[:, None]
        combined = np.where(priced, market ** (1.0 - self.weight) * model**self.weight, model)
        blended = test.copy()
        blended[GOAL_COLUMNS] = combined
        return super()._score_tables(blended)
