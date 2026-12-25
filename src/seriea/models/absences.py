"""Correcting a forecast for the regulars who are missing.

Our models know a team by its results, or by its past odds: neither says who
is out injured. This model takes another one's forecast and moves it a little
against the side with more of its regulars missing
(:mod:`seriea.context.absences`)::

    log(p_home / p_away) = the model's + weight x (home missing - away missing)

with a negative weight, the draw staying in the middle. Where the value of
either side is unknown the forecast is left as it is.

There are two versions, for two moments:

* **days before** (``squad="last"``, named "+ absences"): the regulars missing
  from each side's last squad. A small gain, 0.0002 to 0.0004 of RPS;
* **an hour before kick-off** (``squad="today"``, named "+ squads"): those
  missing from the squads just published. A gain of 0.0012 to 0.0015 on our
  models, and a smaller one even on the bookmakers' closing odds.

The weights are numbers fixed in advance, not something the model learns:
they were estimated on other leagues, confirmed on six more and tried once on
Serie A. The whole story is in ``docs/players.md``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from seriea.context.absences import MISSING_COLUMNS, add_absences
from seriea.evaluation.backtest import Model
from seriea.forecasts import make_forecast

ABSENCE_WEIGHTS: dict[str, float] = {
    "past-odds": -0.80,
    "past-odds + calibration": -0.80,
    "two-speed": -1.04,
    "two-speed + elo": -1.04,
}
"""The weights for the squads of the last match, by the name of the model corrected.

A model calibrated or mixed with Elo (:mod:`seriea.models.calibration`) keeps
the weight of the model it starts from: this was decided before testing it."""

SQUAD_WEIGHTS: dict[str, float] = {
    "past-odds": -1.42,
    "past-odds + calibration": -1.42,
    "two-speed": -1.45,
    "two-speed + elo": -1.45,
    "bookmakers (avg)": -0.94,
    "bookmakers (avg_close)": -0.56,
}
"""The weights for today's squads. The better a forecast knows who will play,
the smaller its weight: the closing odds already know, and still a little too
little."""

_SUFFIXES = {"last": "absences", "today": "squads"}

_DIRECTION = np.array([0.5, 0.0, -0.5])
"""How a weight is shared out: half up for the home win, half down for the away win."""


class AbsencesModel(Model):
    """Another model's forecast, corrected for the missing regulars.

    Args:
        base: The model to correct.
        weight: The size of the correction, normally from
            :data:`ABSENCE_WEIGHTS` or :data:`SQUAD_WEIGHTS`.
        lineups: The table of :mod:`seriea.data.lineups`.
        squad: ``"last"`` or ``"today"``: see
            :mod:`seriea.context.absences`.
    """

    def __init__(
        self, base: Model, weight: float, lineups: pd.DataFrame, squad: str = "last"
    ) -> None:
        self.base = base
        self.weight = weight
        self.lineups = lineups
        self.squad = squad
        self.name = f"{base.name} + {_SUFFIXES[squad]}"

    def add_features(self, matches: pd.DataFrame) -> pd.DataFrame:
        """Add the base model's columns and the share of missing regulars of each side."""
        return add_absences(self.base.add_features(matches), self.lineups, self.squad)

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
