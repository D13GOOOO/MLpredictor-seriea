"""Correcting a model's forecast for the regulars missing from the last match.

Our models know a team by its results, or by its past odds: neither says who
is out injured. This model takes another one's forecast and moves it a little
against the side with more of its regulars missing
(:mod:`seriea.context.absences`)::

    log(p_home / p_away) = the model's + weight x (home missing - away missing)

with a negative weight, the draw staying in the middle. Where the value of
either side is unknown the forecast is left as it is.

The weight is a number fixed in advance, not something the model learns: it
was estimated on other leagues, confirmed on six more and tried once on Serie
A, where the gain is small (0.0002 to 0.0004 of RPS) and close to the one
expected. The whole story is in ``docs/players.md``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from seriea.context.absences import MISSING_COLUMNS, add_absences
from seriea.evaluation.backtest import Model
from seriea.forecasts import make_forecast

ABSENCE_WEIGHTS: dict[str, float] = {"past-odds": -0.80, "two-speed": -1.04}
"""The weight for each model it was tested with, by the model's name."""

_DIRECTION = np.array([0.5, 0.0, -0.5])
"""How a weight is shared out: half up for the home win, half down for the away win."""


class AbsencesModel(Model):
    """Another model's forecast, corrected for the missing regulars.

    Args:
        base: The model to correct.
        weight: The size of the correction, normally from
            :data:`ABSENCE_WEIGHTS`.
        lineups: The table of :mod:`seriea.data.lineups`.
    """

    def __init__(self, base: Model, weight: float, lineups: pd.DataFrame) -> None:
        self.base = base
        self.weight = weight
        self.lineups = lineups
        self.name = f"{base.name} + absences"

    def add_features(self, matches: pd.DataFrame) -> pd.DataFrame:
        """Add the base model's columns and the share of missing regulars of each side."""
        return add_absences(self.base.add_features(matches), self.lineups)

    def fit(self, train: pd.DataFrame) -> None:
        """Fit the base model: the correction has nothing to learn."""
        self.base.fit(train)

    def predict(self, test: pd.DataFrame) -> pd.DataFrame:
        """The base model's forecast, moved against the side with more absences."""
        forecast = self.base.predict(test)
        home, away = (test[name].to_numpy(dtype=float) for name in MISSING_COLUMNS)
        gap = np.nan_to_num(home - away)  # unknown: no correction
        moved = forecast.to_numpy() * np.exp(self.weight * gap[:, None] * _DIRECTION)
        return make_forecast(test.index, moved / moved.sum(axis=1, keepdims=True))
