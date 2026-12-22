"""Tests for the past-odds model (``seriea.models.past_odds``).

In the synthetic league the odds come from the true probabilities, so a model
that learns from the odds of earlier matches should beat one that learns from
their scores. The most important test is the one on the match's own odds: the
model must never use them.
"""

import numpy as np
import pandas as pd
import pytest

from seriea.evaluation.backtest import walk_forward
from seriea.evaluation.metrics import score_forecast
from seriea.models.expected_goals import ExpectedGoalsModel
from seriea.models.past_odds import PastOddsModel, priced_goals
from seriea.models.poisson import GOAL_COLUMNS
from seriea.seasons import Season
from tests.helpers import synthetic_league

ODDS = [
    "odds_avg_home",
    "odds_avg_draw",
    "odds_avg_away",
    "odds_avg_over_2_5",
    "odds_avg_under_2_5",
]


def test_the_closing_odds_are_preferred_and_the_early_ones_fill_the_gaps() -> None:
    """Closing average, then Pinnacle's closing result odds, then the early average."""
    matches = synthetic_league(seasons=1).iloc[:3].reset_index(drop=True)
    swapped = {"home": "away", "draw": "draw", "away": "home"}
    for outcome, other in swapped.items():
        matches[f"odds_avg_close_{outcome}"] = matches[f"odds_avg_{other}"]
        matches[f"odds_pinnacle_close_{outcome}"] = matches[f"odds_avg_{other}"]
        matches.loc[[1, 2], f"odds_avg_close_{outcome}"] = np.nan
        matches.loc[2, f"odds_pinnacle_close_{outcome}"] = np.nan

    early_home, early_away = priced_goals(matches[ODDS])
    home, away = priced_goals(matches)

    # The later prices are the early ones with the sides swapped.
    assert home[:2] == pytest.approx(early_away[:2], abs=1e-3)
    assert away[:2] == pytest.approx(early_home[:2], abs=1e-3)
    assert home[2] == pytest.approx(early_home[2])


def test_a_match_without_odds_has_no_priced_goals() -> None:
    """Nothing is invented where there is no price."""
    matches = synthetic_league(seasons=1).iloc[:2].copy()
    matches.loc[matches.index[0], ODDS] = np.nan
    home, away = priced_goals(matches)
    assert np.isnan([home[0], away[0]]).all()
    assert np.isfinite([home[1], away[1]]).all()


def test_the_odds_of_the_week_being_forecast_are_never_used() -> None:
    """Changing the odds of a match, or of any later one, leaves its forecast as it was."""
    matches = synthetic_league(seasons=3)
    model = PastOddsModel()
    full = model.add_features(matches)
    for cut in (20, 45, 70):
        changed = matches.copy()
        changed.loc[changed.index[cut:], ODDS] = [1.2, 7.0, 15.0, 3.0, 1.4]
        assert model.add_features(changed)[GOAL_COLUMNS].iloc[cut].to_numpy() == pytest.approx(
            full[GOAL_COLUMNS].iloc[cut].to_numpy()
        )
        pd.testing.assert_frame_equal(model.add_features(matches.iloc[:cut]), full.iloc[:cut])


def test_without_any_odds_it_is_the_expected_goals_model() -> None:
    """The goals and chances are always there to fall back on."""
    matches = synthetic_league(seasons=2).drop(columns=ODDS)
    settings = {"share": 0.2, "ridge": 1.0, "half_life_days": 270.0}
    pd.testing.assert_frame_equal(
        PastOddsModel().add_features(matches)[GOAL_COLUMNS],
        ExpectedGoalsModel(**settings).add_features(matches)[GOAL_COLUMNS],  # type: ignore[arg-type]
    )


def test_past_odds_that_know_the_truth_beat_past_scores() -> None:
    """Prices made from the true strengths teach more than the scores."""
    matches = synthetic_league(seasons=4, teams=8, seed=3)
    seasons = [Season(2012), Season(2013)]
    rps = {
        model.name: score_forecast(walk_forward(matches, model, seasons), matches["result"])[
            "rps"
        ].mean()
        for model in (PastOddsModel(), ExpectedGoalsModel())
    }
    assert rps["past-odds"] < rps["expected-goals"]


def test_the_table_does_not_keep_the_priced_goals() -> None:
    """The match's own price must not be left where another model could read it."""
    matches = synthetic_league(seasons=1)
    added = set(PastOddsModel().add_features(matches).columns) - set(matches.columns)
    assert added == {*GOAL_COLUMNS, "low_score_rho"}


@pytest.mark.parametrize("settings", [{"odds_weight": -1.0}, {"odds_half_life_days": 0.0}])
def test_past_odds_refuses_meaningless_settings(settings: dict[str, float]) -> None:
    """A negative weight or no memory at all makes no sense."""
    with pytest.raises(ValueError, match=r"weight|half-life"):
        PastOddsModel(**settings)  # type: ignore[arg-type]
