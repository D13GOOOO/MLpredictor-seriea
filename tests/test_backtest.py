"""Tests for the walk-forward backtest (``seriea.evaluation.backtest``).

The point of the backtest is that a model never sees what it is asked to
forecast. These tests use a "spy" model that records everything it is given,
and check that it only ever trained on earlier seasons and never saw an
outcome of the matches it forecast.
"""

import numpy as np
import pandas as pd
import pytest

from seriea.evaluation.backtest import (
    POST_MATCH_COLUMNS,
    BacktestError,
    Model,
    hide_results,
    recent_seasons,
    walk_forward,
)
from seriea.forecasts import make_forecast
from seriea.seasons import Season
from tests.helpers import synthetic_league


class SpyModel(Model):
    """A model that forecasts 1/3 each and remembers what the backtest showed it."""

    name = "spy"

    def __init__(self) -> None:
        self.trained_on: list[set[str]] = []
        self.test_columns: list[set[str]] = []
        self.tested_seasons: list[set[str]] = []

    def fit(self, train: pd.DataFrame) -> None:
        """Remember which seasons the training data contained."""
        self.trained_on.append(set(train["season"]))

    def predict(self, test: pd.DataFrame) -> pd.DataFrame:
        """Remember what the test data looked like, then forecast 1/3 each."""
        self.test_columns.append(set(test.columns))
        self.tested_seasons.append(set(test["season"]))
        return make_forecast(test.index, np.full((len(test), 3), 1 / 3))


def test_model_trains_only_on_earlier_seasons_and_never_sees_outcomes() -> None:
    """Each test season is forecast by a model trained on all, and only, the seasons before it."""
    matches = synthetic_league(first_year=2010, seasons=4)
    spy = SpyModel()

    forecast = walk_forward(matches, spy, [Season(2012), Season(2013)])

    assert spy.trained_on == [{"2010-11", "2011-12"}, {"2010-11", "2011-12", "2012-13"}]
    assert spy.tested_seasons == [{"2012-13"}, {"2013-14"}]
    for columns in spy.test_columns:
        assert not columns & {"home_goals", "away_goals", "result"}
        assert "odds_avg_home" in columns  # odds are pre-match information
    # One forecast row per test match, in the table's order.
    assert forecast.index.equals(matches.index[matches["season"].isin(["2012-13", "2013-14"])])


def test_hide_results_removes_every_post_match_column() -> None:
    """Goals, result, statistics and xG all go; teams, date and odds stay."""
    table = pd.DataFrame(columns=["season", "home_team", "odds_avg_home", *POST_MATCH_COLUMNS])
    assert list(hide_results(table).columns) == ["season", "home_team", "odds_avg_home"]
    assert {"home_xg", "home_xg_understat", "home_shots", "home_red_cards"} <= set(
        POST_MATCH_COLUMNS
    )


def test_impossible_requests_are_refused() -> None:
    """A season with no matches, or with nothing before it to learn from, is an error."""
    matches = synthetic_league(first_year=2010, seasons=2)
    with pytest.raises(BacktestError, match="No matches for season 2015-16"):
        walk_forward(matches, SpyModel(), [Season(2015)])
    with pytest.raises(BacktestError, match="No seasons before 2010-11"):
        walk_forward(matches, SpyModel(), [Season(2010)])


def test_invalid_forecasts_are_caught() -> None:
    """A model returning malformed probabilities stops the backtest instead of being scored."""

    class BrokenModel(SpyModel):
        """Returns probabilities that add up to 1.5."""

        def predict(self, test: pd.DataFrame) -> pd.DataFrame:
            """Return 0.5 for every outcome."""
            return pd.DataFrame(0.5, index=test.index, columns=["p_home", "p_draw", "p_away"])

    matches = synthetic_league(first_year=2010, seasons=2)
    with pytest.raises(ValueError, match="add up to 1"):
        walk_forward(matches, BrokenModel(), [Season(2011)])


def test_recent_seasons() -> None:
    """Only the last N seasons are kept; None keeps everything."""
    matches = synthetic_league(first_year=2010, seasons=4)
    assert set(recent_seasons(matches, 2)["season"]) == {"2012-13", "2013-14"}
    assert len(recent_seasons(matches, None)) == len(matches)
