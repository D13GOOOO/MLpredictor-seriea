"""Tests for the comparison tables (``seriea.evaluation.report``) and the Elo tuning."""

import numpy as np
import pandas as pd
import pytest

from seriea.evaluation.backtest import walk_forward
from seriea.evaluation.report import common_matches, compare_models, scores_by_season
from seriea.evaluation.tuning import tune_elo
from seriea.forecasts import make_forecast
from seriea.models.baselines import UniformModel
from seriea.models.bookmakers import BookmakerModel
from seriea.seasons import Season
from tests.helpers import synthetic_league


def test_models_are_compared_on_common_matches_only() -> None:
    """A model with gaps forces the others to be scored on the same reduced set of matches.

    The "lucky" model forecasts only the first match, which it gets right with
    certainty; if it were scored on its own matches only it would look
    perfect. Here both models are scored on that one match.
    """
    index = pd.RangeIndex(3)
    matches = pd.DataFrame({"result": ["H", "D", "A"], "season": ["2020-21"] * 3})
    lucky = make_forecast(index, np.array([[1.0, 0.0, 0.0], [np.nan] * 3, [np.nan] * 3]))
    uniform = make_forecast(index, np.full((3, 3), 1 / 3))
    forecasts = {"lucky": lucky, "uniform": uniform}

    assert list(common_matches(forecasts)) == [0]
    table = compare_models(forecasts, matches, reference="uniform")
    assert table["matches"].tolist() == [1, 1]
    assert table.index[0] == "lucky"
    assert table.loc["uniform", "rps_vs_reference"] == 0
    with pytest.raises(ValueError, match="reference"):
        compare_models(forecasts, matches, reference="missing")


def test_scores_by_season() -> None:
    """One row per season, one column per model, plus the number of matches."""
    matches = synthetic_league(seasons=3)
    seasons = [Season(2011), Season(2012)]
    forecasts = {
        "uniform": walk_forward(matches, UniformModel(), seasons),
        "bookmakers": walk_forward(matches, BookmakerModel(), seasons),
    }
    table = scores_by_season(forecasts, matches)
    assert list(table.index) == ["2011-12", "2012-13"]
    assert list(table.columns) == ["matches", "uniform", "bookmakers"]
    assert (table["matches"] == 30).all()
    # The bookmakers of the made-up league know the true probabilities.
    assert (table["bookmakers"] < table["uniform"]).all()


def test_tune_elo_ranks_every_combination() -> None:
    """Every combination of the grid gets a row, best first; unknown settings are refused."""
    matches = synthetic_league(seasons=3)
    grid = {"k_factor": (10.0, 30.0), "carry_over": (0.5, 1.0)}
    table = tune_elo(matches, [Season(2012)], grid)
    assert len(table) == 4
    assert list(table.index) == [1, 2, 3, 4]
    assert table["rps"].is_monotonic_increasing
    with pytest.raises(ValueError, match="Unknown Elo settings"):
        tune_elo(matches, [Season(2012)], {"speed": (1.0,)})
