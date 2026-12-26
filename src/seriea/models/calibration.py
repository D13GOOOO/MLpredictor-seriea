"""Calibrating a model, and mixing it with another one.

**Why.** A model can rank the teams well and still say 26% of something that
happens 28% of the time. Ours do so with draws: they give too few to balanced
matches and too many to one-sided ones. That can be measured on past matches
and corrected, without any new information about football.

**How.** A forecast is described by two numbers. Its *tilt* says how much it
leans towards one side, its *draw* how the draw compares with the two wins::

    tilt = log(p_home / p_away)
    draw = log(p_draw) - (log(p_home) + log(p_away)) / 2

A :class:`Calibration` says how far to move each of them::

    tilt moves by  home + tilt x its tilt + partner_tilt x (partner's tilt - its tilt)
    draw moves by  draw + distance x |its tilt| + own_draw x its draw
                        + partner_draw x (partner's draw - its draw)

and the three probabilities are rescaled to add up to 1. The *partner* is
another model, whose disagreement may be worth listening to: with it, the
result is a weighted geometric mean of the two forecasts, calibrated.

**The two in use.** :func:`calibrated_past_odds` is the best forecast of this
project before a match has odds; mixing other models in made it worse.
:func:`two_speed_with_elo` is the best one from football data alone: goals
models and Elo ratings are wrong in different ways, so together they do better.

The numbers were learned on 66,242 matches of other leagues and of the tuning
seasons of Serie A, confirmed on five second divisions never used before, and
tried once on Serie A. They are fixed here, not learned from the training
seasons: Serie A alone has too few matches to say anything about so small a
correction. The whole story is in ``docs/ensembles.md``.

Only the probabilities of the three results are corrected. The expected goals
of the model, and so the scores of the season simulation, stay as they are.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from seriea.evaluation.backtest import Model
from seriea.forecasts import make_forecast
from seriea.models.elo import EloModel
from seriea.models.past_odds import PastOddsModel
from seriea.models.two_speed import TwoSpeedModel


@dataclass(frozen=True)
class Calibration:
    """How far to move a forecast; with zeros everywhere it stays as it is.

    Attributes:
        home: A push towards the home side, the same for every match.
        tilt: How much to stretch the lean towards the favourite: positive for
            a model that is too shy, negative for one too sure of itself.
        draw: A push towards the draw, the same for every match.
        distance: How the draw changes with the distance between the sides:
            negative means more draws in balanced matches, fewer in the others.
        own_draw: How much to stretch the model's own differences in the draw
            from match to match: negative means they are too wide.
        partner_tilt: The partner's share in the lean, from 0 to 1.
        partner_draw: The partner's share in the draw, from 0 to 1.
    """

    home: float
    tilt: float
    draw: float
    distance: float
    own_draw: float
    partner_tilt: float = 0.0
    partner_draw: float = 0.0


PAST_ODDS_CALIBRATION = Calibration(
    home=0.0191, tilt=0.0308, draw=0.0082, distance=-0.0854, own_draw=-0.3757
)
"""The calibration of the past-odds model."""

TWO_SPEED_WITH_ELO = Calibration(
    home=-0.0009,
    tilt=0.0833,
    draw=-0.0185,
    distance=-0.0637,
    own_draw=-0.3083,
    partner_tilt=0.2508,
    partner_draw=0.3345,
)
"""The calibration of the two-speed model with Elo as its partner."""


class CalibratedModel(Model):
    """Another model's forecast, calibrated and, with a partner, mixed with a second one.

    It is called "<base> + calibration" or "<base> + <partner>".

    Args:
        base: The model to correct.
        calibration: How far to move its forecasts.
        partner: The model to mix in, if any.

    Raises:
        ValueError: If the calibration gives a share to a partner that is not
            there.
    """

    def __init__(self, base: Model, calibration: Calibration, partner: Model | None = None) -> None:
        if partner is None and (calibration.partner_tilt or calibration.partner_draw):
            raise ValueError("The calibration gives a share to a partner, but there is none")
        self.base = base
        self.calibration = calibration
        self.partner = partner
        self.name = f"{base.name} + {'calibration' if partner is None else partner.name}"

    def add_features(self, matches: pd.DataFrame) -> pd.DataFrame:
        """Add the columns of the base model and those of the partner."""
        table = self.base.add_features(matches)
        return table if self.partner is None else self.partner.add_features(table)

    def fit(self, train: pd.DataFrame) -> None:
        """Fit both models: the calibration itself has nothing to learn."""
        self.base.fit(train)
        if self.partner is not None:
            self.partner.fit(train)

    def predict(self, test: pd.DataFrame) -> pd.DataFrame:
        """The corrected forecast; empty where either model has none."""
        by = self.calibration
        own = np.log(self.base.predict(test).to_numpy(dtype=float))
        tilt, draw = _tilt_and_draw(own)
        sides = by.home + by.tilt * tilt
        middle = by.draw + by.distance * np.abs(tilt) + by.own_draw * draw
        if self.partner is not None:
            other = np.log(self.partner.predict(test).to_numpy(dtype=float))
            other_tilt, other_draw = _tilt_and_draw(other)
            sides = sides + by.partner_tilt * (other_tilt - tilt)
            middle = middle + by.partner_draw * (other_draw - draw)
        moved = np.exp(own + np.column_stack([sides / 2, middle, -sides / 2]))
        return make_forecast(test.index, moved / moved.sum(axis=1, keepdims=True))


def _tilt_and_draw(logs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The two numbers that describe a forecast, from the logarithms of its probabilities."""
    home, draw, away = logs.T
    return home - away, draw - (home + away) / 2


def calibrated_past_odds() -> CalibratedModel:
    """The past-odds model, calibrated: the one behind ``seriea predict``."""
    return CalibratedModel(PastOddsModel(), PAST_ODDS_CALIBRATION)


def two_speed_with_elo() -> CalibratedModel:
    """The two-speed model mixed with Elo: the best one on football data alone."""
    return CalibratedModel(TwoSpeedModel(), TWO_SPEED_WITH_ELO, EloModel())
