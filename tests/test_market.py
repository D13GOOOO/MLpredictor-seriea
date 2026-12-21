"""Tests for the market's expected goals and the model + market track (``seriea.models.market``).

The synthetic league's odds are made from the true probabilities of each
match (plus a margin), so in these tests the market knows the truth: its
expected goals can be checked against the ones that generated the scores.
"""

import numpy as np
import pandas as pd
import pytest

from seriea.evaluation.backtest import walk_forward
from seriea.models.bookmakers import implied_over_probability, implied_probabilities
from seriea.models.dixon_coles import DixonColesModel
from seriea.models.market import MARKET_GOAL_COLUMNS, MarketModel, implied_goals
from seriea.models.scores import (
    dixon_coles_correction,
    over_probability,
    result_probabilities,
    score_probabilities,
)
from seriea.seasons import Season
from tests.helpers import synthetic_league


def _market_view(home: np.ndarray, away: np.ndarray, rho: np.ndarray) -> tuple[np.ndarray, ...]:
    """The probabilities a market would quote if it expected these goals."""
    scores = dixon_coles_correction(score_probabilities(home, away), home, away, rho)
    return result_probabilities(scores), over_probability(scores, 2.5)


def test_implied_goals_recover_the_expected_goals_behind_the_prices() -> None:
    """Three prices (home, away, over 2.5) pin down the two expected goals."""
    home, away = np.array([1.6, 0.9, 2.4]), np.array([1.0, 1.3, 0.6])
    rho = np.array([-0.08, -0.05, 0.0])
    results, over = _market_view(home, away, rho)

    found_home, found_away = implied_goals(results, over, rho)

    assert found_home == pytest.approx(home, abs=1e-4)
    assert found_away == pytest.approx(away, abs=1e-4)


def test_matches_without_prices_get_no_implied_goals() -> None:
    """A match with a missing price is left empty; the others are still solved."""
    home, away, rho = np.array([1.6, 1.2]), np.array([1.0, 1.1]), np.array([-0.05, -0.05])
    results, over = _market_view(home, away, rho)
    over[1] = np.nan

    found_home, found_away = implied_goals(results, over, rho)

    assert found_home[0] == pytest.approx(1.6, abs=1e-4)
    assert np.isnan(found_home[1]) and np.isnan(found_away[1])


def _forecasts(model: object, matches: pd.DataFrame) -> pd.DataFrame:
    return walk_forward(matches, model, [Season(2012)])  # type: ignore[arg-type]


def test_the_market_alone_reproduces_the_bookmakers_probabilities() -> None:
    """With the model's share at zero the forecast is the market's own, margin removed.

    A league of sixteen teams, so that the ``rho`` learned from the scores is
    close to the true one: with a wrong ``rho`` no two expected goals can
    match all three prices (six teams' thirty matches a season are too few).
    """
    matches = synthetic_league(seasons=3, teams=16, rho=-0.05)
    matches = matches.sort_values("date", kind="stable").reset_index(drop=True)
    forecast = _forecasts(MarketModel(weight=0.0), matches)

    season = matches.loc[forecast.index]
    market = implied_probabilities(season[["odds_avg_home", "odds_avg_draw", "odds_avg_away"]])
    usable = forecast.notna().all(axis=1).to_numpy()
    assert usable.mean() > 0.9
    # Three prices, two expected goals and a rho learned from the scores, not
    # from the market: the fit is close, not exact, and least so on the draw.
    gaps = np.abs(forecast.to_numpy()[usable] - market[usable])
    assert gaps.mean(axis=0).max() < 0.01
    assert gaps.max() < 0.025


def test_the_model_alone_is_dixon_coles() -> None:
    """With the model's share at one the market is ignored."""
    matches = synthetic_league(seasons=3)

    combined = _forecasts(MarketModel(weight=1.0), matches)
    model_only = _forecasts(DixonColesModel(), matches)

    pd.testing.assert_frame_equal(combined, model_only)


def test_without_odds_the_model_s_goals_are_used() -> None:
    """A match the bookmakers did not price is forecast by the model alone."""
    matches = synthetic_league(seasons=3)
    matches.loc[matches.index[-1], "odds_avg_over_2_5"] = np.nan

    combined = _forecasts(MarketModel(weight=0.3), matches)
    model_only = _forecasts(DixonColesModel(), matches)

    last = matches.index[-1]
    assert combined.loc[last].tolist() == pytest.approx(model_only.loc[last].tolist())


def test_the_market_s_goals_are_close_to_the_truth_in_the_synthetic_league() -> None:
    """Over/under included: the market goals reproduce the bookmakers' over 2.5 too."""
    matches = synthetic_league(seasons=3, rho=-0.05)
    table = MarketModel(weight=0.0).add_features(matches)
    known = table[MARKET_GOAL_COLUMNS].notna().all(axis=1)

    home, away = (table.loc[known, column].to_numpy() for column in MARKET_GOAL_COLUMNS)
    rho = table.loc[known, "low_score_rho"].to_numpy()
    scores = dixon_coles_correction(score_probabilities(home, away), home, away, rho)
    expected_over = implied_over_probability(table.loc[known]).to_numpy()
    assert over_probability(scores, 2.5) == pytest.approx(expected_over, abs=0.02)


def test_the_market_s_goals_use_only_the_match_s_own_prices() -> None:
    """No look-ahead: cutting the table short leaves earlier matches' market goals unchanged."""
    matches = synthetic_league(seasons=2)
    full = MarketModel().add_features(matches)
    for cut in (40, 200, 300):
        cut_table = MarketModel().add_features(matches.iloc[:cut])
        pd.testing.assert_frame_equal(
            cut_table[MARKET_GOAL_COLUMNS], full[MARKET_GOAL_COLUMNS].iloc[:cut]
        )


def test_the_weight_must_be_a_share() -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        MarketModel(weight=1.5)


def test_the_name_says_which_track_and_which_odds() -> None:
    assert MarketModel(weight=0.0).name == "market goals (avg)"
    assert MarketModel(weight=0.2, source="avg_close").name == "model + market (avg_close, 0.2)"
