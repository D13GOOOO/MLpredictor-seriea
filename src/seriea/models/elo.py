"""The Elo model: home/draw/away probabilities from the teams' Elo ratings.

The Elo ratings themselves are computed in :mod:`seriea.ratings.elo`: after
every match, the winner takes rating points from the loser. Ratings alone,
though, are not a forecast. Elo's own "expected score" mixes wins and draws
together (a draw counts as half a win) and cannot say how likely a draw is.

This model adds the missing step. It takes the rating gap before kick-off,
``home_elo - away_elo``, and converts it into three probabilities with an
ordered logistic regression (:mod:`seriea.models.ordered_logit`), fitted on
past seasons. The regression also learns the value of playing at home (its
thresholds are not centred on zero), so the home advantage of the Elo
settings only matters for how ratings are *updated* after each match.

How the pieces fit in the backtest (see :mod:`seriea.evaluation.backtest`):

* :meth:`EloModel.add_features` computes the pre-match ratings of every
  match in the table, in date order, so each one only reflects earlier
  results;
* :meth:`EloModel.fit` learns the conversion on recent training seasons;
* :meth:`EloModel.predict` applies it to the test matches.

**Old matches fade.** The conversion is fitted with time-decay weights
(:mod:`seriea.recency`): a training match counts less the older it is,
halving every ``half_life_days`` (three years by default). This matters
because the conversion is also where the model learns the home advantage,
which in Serie A has roughly halved since 2015. With equal weights, a decade
of history drags the estimate back towards the old, larger value; with decay,
recent seasons weigh more and the estimate follows the change, if slowly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from seriea.evaluation.backtest import Model, recent_seasons
from seriea.evaluation.metrics import outcome_matrix
from seriea.forecasts import make_forecast
from seriea.models.ordered_logit import OrderedLogit, fit_ordered_logit
from seriea.ratings.elo import EloSettings, compute_elo
from seriea.recency import check_half_life, decay_weights

ELO_COLUMNS: list[str] = ["home_elo", "away_elo", "home_elo_expected"]
"""The columns that :func:`~seriea.ratings.elo.compute_elo` adds to the table."""

_POINTS_PER_UNIT = 100.0
"""The rating gap is divided by this before the regression sees it.

Gaps run into the hundreds of points; working in units of 100 points keeps
the fitted slope a number around 1, which suits the optimiser better and is
easier to read ("each 100 points of gap shifts the odds by...")."""


class EloModel(Model):
    """Forecasts matches from the Elo rating gap between the two teams.

    Args:
        settings: The Elo settings used to compute the ratings; the tuned
            defaults of :class:`~seriea.ratings.elo.EloSettings` if omitted.
        seasons: How many of the most recent training seasons to fit the
            conversion on (``None`` for all). A window keeps out the first
            years of the data, when every team had only just been given the
            same starting rating and the ratings did not mean much yet.
        half_life_days: After how many days a training match counts half as
            much as the latest one (see :mod:`seriea.recency`). ``None`` gives
            every match in the window the same weight.

    The defaults, 15 seasons with a half-life of three years, won the search
    of ``seriea tune-recency`` on the tuning seasons 2005-06 to 2014-15 (see
    ``docs/ratings.md``). With them, a match from three seasons ago counts
    half as much as one from last season, and one from the start of the
    window about 3%.

    Raises:
        ValueError: If ``half_life_days`` is not a positive number.
    """

    name = "elo"

    def __init__(
        self,
        settings: EloSettings | None = None,
        seasons: int | None = 15,
        half_life_days: float | None = 1095,
    ) -> None:
        check_half_life(half_life_days)
        self.settings = settings or EloSettings()
        self.seasons = seasons
        self.half_life_days = half_life_days
        self.conversion: OrderedLogit | None = None

    def add_features(self, matches: pd.DataFrame) -> pd.DataFrame:
        """Add the pre-match Elo ratings (replacing them if already there)."""
        table = matches.drop(columns=ELO_COLUMNS, errors="ignore")
        return table.join(compute_elo(table, self.settings))

    def fit(self, train: pd.DataFrame) -> None:
        """Learn how the rating gap translates into probabilities.

        Ages for the time-decay weights are counted back from the latest
        training match: it is the most up-to-date information the model has
        when it is asked about the next season.
        """
        recent = recent_seasons(train, self.seasons)
        # outcome_matrix marks each result with a 1 in its column (home, draw,
        # away); argmax finds that column, giving 0, 1 or 2 per match.
        outcomes = outcome_matrix(recent["result"]).argmax(axis=1)
        weights = decay_weights(recent["date"], recent["date"].max(), self.half_life_days)
        self.conversion = fit_ordered_logit(_gap(recent), outcomes, weights)

    def predict(self, test: pd.DataFrame) -> pd.DataFrame:
        """Convert each match's rating gap into probabilities.

        Raises:
            RuntimeError: If called before :meth:`fit`.
        """
        if self.conversion is None:
            raise RuntimeError("EloModel.predict called before fit")
        return make_forecast(test.index, self.conversion.probabilities(_gap(test)))


def _gap(matches: pd.DataFrame) -> np.ndarray:
    """The pre-match rating gap of each match, home minus away, in units of 100 points."""
    return ((matches["home_elo"] - matches["away_elo"]) / _POINTS_PER_UNIT).to_numpy(dtype=float)
