"""The past-odds model: team strengths learned from the odds of earlier matches.

**Why.** A score is a noisy witness: a team can play well and lose 0-1. The
odds of a match are a far better one. They hold everything the bookmakers knew
about the two teams that day: results, line-ups, transfers, injuries. Once a
match has been played, its odds are public history like its score, and a model
may learn from them.

**What it never sees** is the odds of the match it is forecasting, nor of any
other match of the same week. So it can forecast matches that have no odds
yet, such as those of next month, which is what a season simulation needs and
what the bookmakers' own probabilities (:mod:`seriea.models.bookmakers`)
cannot do. It is not, however, a model of football data alone: its knowledge
of the teams comes from the bookmakers, and it is always reported as such.

**How.** For every past match, :func:`priced_goals` turns the odds into the
goals the market expected from each side (the method is in
:mod:`seriea.models.market`). The attack and defence strengths are then fitted
on two kinds of evidence at once:

* the **goals and chances** of each match, as in the expected goals model,
  with weight 1 and a slow decay;
* the **market's expected goals** of each match, with a much larger weight,
  because they carry far less luck, and a decay of a few days, because each
  new price already contains what the older ones knew.

A match without odds counts with its goals and chances alone.

The settings were chosen on four other leagues and on the tuning seasons of
Serie A, never on its test seasons (``docs/review.md``).
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from seriea.models.bookmakers import implied_over_probability, implied_probabilities, odds_columns
from seriea.models.expected_goals import ExpectedGoalsModel
from seriea.models.market import implied_goals
from seriea.models.poisson import TeamStrengths, fit_poisson
from seriea.recency import check_half_life, decay_weights

RESULT_ODDS: tuple[str, ...] = ("avg_close", "pinnacle_close", "avg")
"""The result odds of a past match, best first: those at kick-off know the most."""

OVER_ODDS: tuple[str, ...] = ("avg_close", "avg")
"""The over/under odds of a past match, best first."""

PRICE_RHO = -0.05
"""The Dixon-Coles ``rho`` used to read the prices: a typical value for Serie A."""

_PRICED_COLUMNS = ["home_goals_priced", "away_goals_priced"]


def priced_goals(matches: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The goals the market expected from each side, read from the best odds of each match.

    Args:
        matches: The match table; odds columns it lacks count as missing.

    Returns:
        The expected goals of the home and of the away sides; empty (NaN) for
        a match without result odds or without over/under odds.
    """
    results = np.full((len(matches), 3), np.nan)
    for source in RESULT_ODDS:
        odds = matches.reindex(columns=odds_columns(source))
        found = implied_probabilities(odds, margin="power")
        results = np.where(np.isnan(results), found, results)
    over = np.full(len(matches), np.nan)
    for source in OVER_ODDS:
        columns = [f"odds_{source}_over_2_5", f"odds_{source}_under_2_5"]
        found = implied_over_probability(matches.reindex(columns=columns), source).to_numpy()
        over = np.where(np.isnan(over), found, over)
    return implied_goals(results, over, np.full(len(matches), PRICE_RHO))


class PastOddsModel(ExpectedGoalsModel):
    """The expected goals model, its strengths also fitted on the odds of past matches.

    Args:
        odds_weight: How much the odds of one match count, next to its goals:
            the price of a match says as much about the teams as this many
            scores.
        odds_half_life_days: After how many days the odds of a match count
            half as much.
        share, window_days, ridge, half_life_days: As in
            :class:`~seriea.models.expected_goals.ExpectedGoalsModel`, for the
            goals and chances.

    Raises:
        ValueError: If a setting is out of its range.
    """

    name = "past-odds"

    rho_half_life_days = 365.0
    """``rho`` keeps the memory it has in the Dixon-Coles model."""

    def __init__(
        self,
        odds_weight: float = 300.0,
        odds_half_life_days: float = 12.0,
        share: float = 0.2,
        window_days: int = 5840,
        ridge: float = 1.0,
        half_life_days: float = 270.0,
    ) -> None:
        super().__init__(
            share=share, window_days=window_days, ridge=ridge, half_life_days=half_life_days
        )
        if not 0.0 <= odds_weight < np.inf:
            raise ValueError(f"The weight of the odds must be zero or more, not {odds_weight}")
        check_half_life(odds_half_life_days)
        self.odds_weight = odds_weight
        self.odds_half_life_days = odds_half_life_days

    def add_features(self, matches: pd.DataFrame) -> pd.DataFrame:
        """Add the pre-match expected goals and ``rho``.

        The market's expected goals are computed once for the whole table and
        read, week by week, only for the matches already played. They are
        removed at the end, so that the price of a match does not stay
        beside its forecast.
        """
        home, away = priced_goals(matches)
        priced = matches.assign(**dict(zip(_PRICED_COLUMNS, (home, away), strict=True)))
        return super().add_features(priced).drop(columns=_PRICED_COLUMNS)

    def _fit_strengths(
        self,
        window: pd.DataFrame,
        weights: np.ndarray | None,
        week: pd.Timestamp,
        teams: set[str],
        prior: Mapping[str, tuple[float, float]],
        latest: TeamStrengths | None,
    ) -> TeamStrengths:
        """Fit the strengths on both kinds of evidence.

        In the Poisson likelihood, two pieces of evidence about the same match
        are worth exactly one: their weighted average, with the sum of their
        weights.
        """
        mixed = self._strength_matches(window)
        seen = np.ones(len(window)) if weights is None else weights
        prices = window[_PRICED_COLUMNS].to_numpy(dtype=float)
        priced = np.isfinite(prices).all(axis=1)
        fading = decay_weights(window["date"], week, self.odds_half_life_days)
        odds = np.where(priced, self.odds_weight * fading, 0.0)
        total = seen + odds
        evidence = {
            column: (seen * mixed[column].to_numpy(dtype=float) + odds * np.nan_to_num(price))
            / total
            for column, price in zip(("home_goals", "away_goals"), prices.T, strict=True)
        }
        return fit_poisson(
            mixed.assign(**evidence),
            teams=teams,
            ridge=self.ridge,
            prior=prior,
            start=latest,
            weights=total,
        )
