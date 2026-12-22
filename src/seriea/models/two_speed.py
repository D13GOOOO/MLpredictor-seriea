"""The two-speed model: a team's long-run level, corrected by its recent form.

**Why.** Every goals model so far has one memory, its half-life, which has to
do two jobs at once. A long one knows the team well but is slow to see that it
has changed; a short one follows form but forgets how good the team usually
is, and falls back on "an average team" when matches are few.

**How.** This model fits the attack and defence strengths twice every week:

1. **slowly**, with a half-life of three years: the level each team has shown
   over the long run;
2. **quickly**, with a half-life of six months, and with the slow strengths
   as the prior: a team is assumed to be its long-run self until enough
   recent matches say otherwise.

Everything else is the expected goals model
(:mod:`seriea.models.expected_goals`), with one more change: each source of
chances has its own share in the mix. Expected goals measure the chances well
and deserve most of it; shots on target, a cruder count, deserve less.

The settings were chosen on four other leagues and on the tuning seasons of
Serie A, never on its test seasons: the search is in ``docs/review.md``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from seriea.models.expected_goals import CHANCE_SOURCES, ChanceSource, ExpectedGoalsModel
from seriea.models.poisson import TeamStrengths, fit_poisson
from seriea.recency import check_half_life, decay_weights


class TwoSpeedModel(ExpectedGoalsModel):
    """The expected goals model, with slow strengths as the prior of the fast ones.

    Args:
        shares: The share of the chances in the mix for each source, best
            source first.
        half_life_days: The half-life of the fast strengths.
        ridge: How hard the fast strengths are pulled towards the slow ones.
        slow_half_life_days: The half-life of the slow strengths.
        slow_ridge: How hard the slow strengths are pulled towards an average
            team (or, for a promoted one, towards the teams it replaces).
        window_days, sources: As in
            :class:`~seriea.models.expected_goals.ExpectedGoalsModel`.

    Raises:
        ValueError: If a setting is out of its range.
    """

    name = "two-speed"

    rho_half_life_days = 365.0
    """``rho`` keeps the memory it has in the Dixon-Coles model."""

    def __init__(
        self,
        shares: Sequence[float] = (0.7, 0.7, 0.3),
        window_days: int = 5840,
        ridge: float = 10.0,
        half_life_days: float = 180.0,
        slow_half_life_days: float = 1095.0,
        slow_ridge: float = 20.0,
        sources: Sequence[ChanceSource] = CHANCE_SOURCES,
    ) -> None:
        super().__init__(
            window_days=window_days,
            ridge=ridge,
            half_life_days=half_life_days,
            sources=sources,
            shares=shares,
        )
        check_half_life(slow_half_life_days)
        if not slow_ridge > 0:
            raise ValueError(f"The slow ridge must be a positive number, not {slow_ridge}")
        self.slow_half_life_days = slow_half_life_days
        self.slow_ridge = slow_ridge
        self._slow: TeamStrengths | None = None

    def add_features(self, matches: pd.DataFrame) -> pd.DataFrame:
        """Add the pre-match expected goals and ``rho``, as every goals model does."""
        self._slow = None  # start afresh: nothing is carried over from another table
        return super().add_features(matches)

    def _fit_strengths(
        self,
        window: pd.DataFrame,
        weights: np.ndarray | None,
        week: pd.Timestamp,
        teams: set[str],
        prior: Mapping[str, tuple[float, float]],
        latest: TeamStrengths | None,
    ) -> TeamStrengths:
        """Fit the slow strengths, then the fast ones around them."""
        mixed = self._strength_matches(window)
        self._slow = slow = fit_poisson(
            mixed,
            teams=teams,
            ridge=self.slow_ridge,
            prior=prior,
            start=self._slow,
            weights=decay_weights(window["date"], week, self.slow_half_life_days),
        )
        return fit_poisson(
            mixed,
            teams=teams,
            ridge=self.ridge,
            prior={team: (slow.attack[team], slow.defence[team]) for team in slow.attack},
            start=latest,
            weights=weights,
        )
