"""The simplest possible models, used as yardsticks.

A forecasting model is only interesting if it beats something simpler. These
two baselines set the bar from below:

* :class:`UniformModel` knows nothing at all and gives each outcome 1/3.
  Any model that cannot beat it is useless.
* :class:`FrequencyModel` knows one thing: how often home wins, draws and
  away wins happened in recent seasons. It knows that playing at home helps,
  but not who is playing. A model that cannot beat it has learned nothing
  about the teams.

The bar from above is set by the bookmakers (:mod:`seriea.models.bookmakers`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from seriea.evaluation.backtest import Model, recent_seasons
from seriea.evaluation.metrics import outcome_matrix
from seriea.forecasts import make_forecast


class UniformModel(Model):
    """Gives every outcome of every match the same probability, 1/3."""

    name = "uniform"

    def fit(self, train: pd.DataFrame) -> None:
        """Nothing to learn."""

    def predict(self, test: pd.DataFrame) -> pd.DataFrame:
        """Return 1/3, 1/3, 1/3 for every match."""
        return make_forecast(test.index, np.full((len(test), 3), 1 / 3))


class FrequencyModel(Model):
    """Gives every match the home/draw/away frequencies of recent seasons.

    Args:
        seasons: How many of the most recent training seasons to count
            (``None`` for all of them). The default, 5, is recent enough to
            follow the slow decline of the home advantage and long enough
            (about 1,900 matches) to keep the frequencies stable.
    """

    name = "frequencies"

    def __init__(self, seasons: int | None = 5) -> None:
        self.seasons = seasons
        self.frequencies = np.full(3, 1 / 3)

    def fit(self, train: pd.DataFrame) -> None:
        """Count how often each result happened in the chosen seasons."""
        recent = recent_seasons(train, self.seasons)
        # outcome_matrix has a 1 in the column of each match's result, so the
        # average of each column is the share of matches with that result.
        self.frequencies = outcome_matrix(recent["result"]).mean(axis=0)

    def predict(self, test: pd.DataFrame) -> pd.DataFrame:
        """Return the same three frequencies for every match."""
        return make_forecast(test.index, np.tile(self.frequencies, (len(test), 1)))
