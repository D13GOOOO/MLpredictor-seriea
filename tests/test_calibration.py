"""Tests for the calibration of a model and its mix with another (``seriea.models.calibration``)."""

import numpy as np
import pandas as pd
import pytest

from seriea.evaluation.backtest import Model, walk_forward
from seriea.forecasts import make_forecast
from seriea.models.calibration import (
    PAST_ODDS_CALIBRATION,
    TWO_SPEED_WITH_ELO,
    CalibratedModel,
    Calibration,
    calibrated_past_odds,
    two_speed_with_elo,
)
from seriea.models.elo import EloModel
from seriea.models.two_speed import TwoSpeedModel
from seriea.seasons import Season
from tests.helpers import synthetic_league


class _Fixed(Model):
    """Always the same forecast; an empty one for the matches of ``silent``."""

    def __init__(self, name: str, forecast: list[float], silent: str = "") -> None:
        self.name = name
        self.forecast = forecast
        self.silent = silent
        self.fitted = 0

    def fit(self, train: pd.DataFrame) -> None:
        self.fitted += 1

    def predict(self, test: pd.DataFrame) -> pd.DataFrame:
        values = np.tile(self.forecast, (len(test), 1))
        values[(test["home_team"] == self.silent).to_numpy()] = np.nan
        return make_forecast(test.index, values)


NOTHING = Calibration(home=0.0, tilt=0.0, draw=0.0, distance=0.0, own_draw=0.0)
"""The calibration that changes nothing."""


def _forecast(model: Model) -> pd.DataFrame:
    return walk_forward(synthetic_league(seasons=2), model, [Season(2011)])


def test_a_calibration_of_zeros_changes_nothing() -> None:
    """Every term is a departure from the model: without them the model is left as it is."""
    base = _Fixed("base", [0.5, 0.3, 0.2])
    np.testing.assert_allclose(_forecast(CalibratedModel(base, NOTHING)), _forecast(base))


def test_the_calibration_is_the_documented_formula() -> None:
    """Worked out by hand, term by term, for one forecast and one partner."""
    calibration = Calibration(
        home=0.02,
        tilt=0.1,
        draw=0.03,
        distance=-0.08,
        own_draw=-0.3,
        partner_tilt=0.25,
        partner_draw=0.4,
    )
    model = CalibratedModel(
        _Fixed("base", [0.2, 0.3, 0.5]), calibration, _Fixed("other", [0.3, 0.3, 0.4])
    )
    found = _forecast(model).iloc[0].to_numpy()

    tilt, other_tilt = np.log(0.2 / 0.5), np.log(0.3 / 0.4)
    draw = np.log(0.3) - (np.log(0.2) + np.log(0.5)) / 2
    other_draw = np.log(0.3) - (np.log(0.3) + np.log(0.4)) / 2
    sides = 0.02 + 0.1 * tilt + 0.25 * (other_tilt - tilt)
    middle = 0.03 - 0.08 * abs(tilt) - 0.3 * draw + 0.4 * (other_draw - draw)
    expected = np.array([0.2, 0.3, 0.5]) * np.exp([sides / 2, middle, -sides / 2])
    np.testing.assert_allclose(found, expected / expected.sum())


def test_both_models_are_trained_and_named() -> None:
    """The partner learns from the same seasons, and the name says it is there."""
    base, other = _Fixed("base", [0.5, 0.3, 0.2]), _Fixed("other", [0.4, 0.3, 0.3])
    model = CalibratedModel(base, NOTHING, other)
    _forecast(model)
    assert (base.fitted, other.fitted) == (1, 1)
    assert model.name == "base + other"
    assert CalibratedModel(base, NOTHING).name == "base + calibration"


def test_no_forecast_stays_no_forecast() -> None:
    """Where either model has no opinion there is nothing to calibrate."""
    base = _Fixed("base", [0.5, 0.3, 0.2], silent="Team A")
    other = _Fixed("other", [0.4, 0.3, 0.3], silent="Team B")
    empty = _forecast(CalibratedModel(base, NOTHING, other)).isna().all(axis=1)
    home = synthetic_league(seasons=2).loc[empty.index, "home_team"]
    assert empty.tolist() == home.isin(["Team A", "Team B"]).tolist()
    assert empty.any() and not empty.all()


def test_the_features_of_both_models_are_added_without_looking_ahead() -> None:
    """Cutting the history short must not change what was known before."""
    matches = synthetic_league(seasons=2)
    model = two_speed_with_elo()
    whole = model.add_features(matches)
    cut = model.add_features(matches.iloc[:45])
    for column in ("home_elo", "home_goals_expected"):
        assert column in whole
    added = [name for name in whole if name not in matches]
    pd.testing.assert_frame_equal(whole.iloc[:45][added], cut[added], atol=1e-6)


def test_a_partner_s_share_needs_a_partner() -> None:
    """A share given to nobody would be ignored in silence."""
    shared = Calibration(0.0, 0.0, 0.0, 0.0, 0.0, partner_tilt=0.2)
    with pytest.raises(ValueError, match="partner"):
        CalibratedModel(_Fixed("base", [0.5, 0.3, 0.2]), shared)


def test_the_two_models_in_use() -> None:
    """Their numbers were frozen before two tests: new ones need new matches (docs/ensembles.md)."""
    assert (
        Calibration(home=0.0191, tilt=0.0308, draw=0.0082, distance=-0.0854, own_draw=-0.3757)
        == PAST_ODDS_CALIBRATION
    )
    assert (
        Calibration(
            home=-0.0009,
            tilt=0.0833,
            draw=-0.0185,
            distance=-0.0637,
            own_draw=-0.3083,
            partner_tilt=0.2508,
            partner_draw=0.3345,
        )
        == TWO_SPEED_WITH_ELO
    )
    assert calibrated_past_odds().name == "past-odds + calibration"
    ensemble = two_speed_with_elo()
    assert ensemble.name == "two-speed + elo"
    assert isinstance(ensemble.base, TwoSpeedModel) and isinstance(ensemble.partner, EloModel)
