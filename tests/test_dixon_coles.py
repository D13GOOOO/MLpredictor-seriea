"""Tests for the Dixon-Coles model (``seriea.models.dixon_coles``).

The model is the Poisson model of ``test_poisson.py`` plus one number,
``rho``, re-estimated every week, that corrects the probabilities of the four
lowest scores. These tests check that it learns ``rho`` when the data has it,
gives draws more probability as a result, and, like every model, never
looks ahead.
"""

import numpy as np
import pandas as pd
import pytest

from seriea.evaluation.backtest import walk_forward
from seriea.evaluation.metrics import score_forecast
from seriea.models.dixon_coles import RHO_COLUMN, DixonColesModel, score_tables
from seriea.models.poisson import GOAL_COLUMNS, PoissonModel
from seriea.models.scores import result_probabilities
from seriea.seasons import Season
from tests.helpers import synthetic_league


def test_dixon_coles_features_do_not_look_ahead() -> None:
    """Expected goals and rho of a match must not change when later matches are removed."""
    matches = synthetic_league(seasons=3, teams=4, rho=-0.2)
    full = DixonColesModel().add_features(matches)
    for cut in (5, 12, 13, 20, 30):
        partial = DixonColesModel().add_features(matches.iloc[:cut])
        pd.testing.assert_frame_equal(partial, full.iloc[:cut])


def test_rho_is_learned_from_the_data() -> None:
    """In a league whose low scores really are dependent, the weekly rho comes out negative.

    The made-up league is drawn with rho = -0.2; after a few seasons of
    matches, the estimates of the last season sit clearly below zero.
    """
    matches = synthetic_league(seasons=6, teams=10, seed=2, rho=-0.2)
    table = DixonColesModel(window_days=4000).add_features(matches)

    last = table[table["season"] == table["season"].iloc[-1]]
    assert last[RHO_COLUMN].mean() == pytest.approx(-0.2, abs=0.1)


def _with_same_settings(model: type[PoissonModel]) -> PoissonModel:
    """A goals model with fixed settings, so two models compare whatever their tuned defaults."""
    return model(window_days=4000, ridge=10.0, half_life_days=None)


def test_dixon_coles_gives_draws_more_probability_than_poisson() -> None:
    """With the same strengths, a negative rho turns some 1-0 and 0-1 into 0-0 and 1-1."""
    matches = synthetic_league(seasons=4, teams=8, seed=4, rho=-0.2)
    seasons = [Season(2012), Season(2013)]

    poisson = walk_forward(matches, _with_same_settings(PoissonModel), seasons)
    dixon_coles = walk_forward(matches, _with_same_settings(DixonColesModel), seasons)

    assert dixon_coles["p_draw"].mean() > poisson["p_draw"].mean() + 0.005
    # The expected goals are those of the Poisson model: only the score table changes.
    pd.testing.assert_frame_equal(
        _with_same_settings(PoissonModel).add_features(matches)[GOAL_COLUMNS],
        _with_same_settings(DixonColesModel).add_features(matches)[GOAL_COLUMNS],
    )


def test_forecasts_are_complete_and_named() -> None:
    """Every match but those of the very first week gets a forecast, under its own name."""
    matches = synthetic_league(seasons=2)
    model = DixonColesModel()

    forecast = model.predict(model.add_features(matches))

    assert model.name == "dixon-coles"
    assert forecast.iloc[0].isna().all()  # the first week has nothing to learn from
    assert forecast.iloc[1:].notna().all().all()
    assert np.allclose(forecast.iloc[1:].sum(axis=1), 1.0)


# --- Covariates ------------------------------------------------------------------------


def test_a_useful_covariate_improves_the_forecasts() -> None:
    """When a pre-match signal really drives the goals, the model that uses it does better."""
    matches = synthetic_league(seasons=5, teams=8, seed=6, signal=0.4)
    seasons = [Season(2013), Season(2014)]

    plain = walk_forward(matches, DixonColesModel(), seasons)
    informed_model = DixonColesModel(covariates=("signal",))
    informed = walk_forward(matches, informed_model, seasons)

    plain_rps = score_forecast(plain, matches["result"])["rps"].mean()
    informed_rps = score_forecast(informed, matches["result"])["rps"].mean()
    assert informed_rps < plain_rps - 0.005
    assert informed_model.name == "dixon-coles + signal"


def test_a_covariate_of_zero_changes_nothing() -> None:
    """Covariate columns that are always 0 leave the expected goals exactly as they were."""
    matches = synthetic_league(seasons=2)
    matches["home_nothing"] = 0.0
    matches["away_nothing"] = 0.0

    plain = DixonColesModel().add_features(matches)[GOAL_COLUMNS]
    with_zeros = DixonColesModel(covariates=("nothing",)).add_features(matches)[GOAL_COLUMNS]

    pd.testing.assert_frame_equal(plain, with_zeros, atol=1e-5)


def test_missing_covariate_columns_are_reported() -> None:
    """A covariate needs its two columns, home_<name> and away_<name>, in the table."""
    with pytest.raises(ValueError, match="home_rest"):
        DixonColesModel(covariates=("rest",)).add_features(synthetic_league(seasons=1))


def test_the_score_tables_are_those_behind_the_forecast() -> None:
    """Adding up the scores of a match gives back the model's home win, draw and away win."""
    table = pd.DataFrame(
        {
            "home_goals_expected": [1.6, 3.9],
            "away_goals_expected": [1.1, 0.3],
            RHO_COLUMN: [-0.06, -0.9],  # the second is out of range for so uneven a match
        }
    )
    scores = score_tables(table)
    assert (scores >= 0).all()
    np.testing.assert_allclose(
        result_probabilities(scores), DixonColesModel().predict(table).to_numpy()
    )
