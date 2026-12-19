"""Tests for the scoring rules and calibration tables (``seriea.evaluation.metrics``).

The expected values are worked out by hand from the definitions, including
the two examples in the description of the ranked probability score.
"""

import math

import numpy as np
import pandas as pd
import pytest

from seriea.evaluation.metrics import (
    brier_score,
    calibration_table,
    log_loss,
    outcome_matrix,
    paired_difference,
    ranked_probability_score,
    score_binary_forecast,
    score_forecast,
)
from seriea.forecasts import make_forecast

HOME_WIN = np.array([[1.0, 0.0, 0.0]])


def test_outcome_matrix() -> None:
    """Each result becomes a row with a single 1 in its column (home, draw, away)."""
    matrix = outcome_matrix(pd.Series(["H", "D", "A"]))
    assert matrix.tolist() == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    with pytest.raises(ValueError, match="Unknown results"):
        outcome_matrix(pd.Series(["H", "X"]))


def test_log_loss() -> None:
    """Minus the log of the probability given to what happened; 1/3 each gives ln 3."""
    assert log_loss(np.array([[0.5, 0.3, 0.2]]), HOME_WIN)[0] == pytest.approx(math.log(2))
    assert log_loss(np.full((1, 3), 1 / 3), HOME_WIN)[0] == pytest.approx(math.log(3))
    # Certainty about the wrong outcome is heavily but finitely punished.
    assert np.isfinite(log_loss(np.array([[0.0, 0.0, 1.0]]), HOME_WIN)[0])


def test_ranked_probability_score_rewards_leaning_the_right_way() -> None:
    """The two examples of the docstring: 0.145, and 0.17 when leaning towards the away side."""
    assert ranked_probability_score(np.array([[0.5, 0.3, 0.2]]), HOME_WIN)[0] == pytest.approx(
        0.145
    )
    assert ranked_probability_score(np.array([[0.5, 0.2, 0.3]]), HOME_WIN)[0] == pytest.approx(0.17)
    assert ranked_probability_score(HOME_WIN, HOME_WIN)[0] == 0


def test_brier_score() -> None:
    """Sum of squared errors: (1 - 0.5)² + 0.3² + 0.2² = 0.38."""
    assert brier_score(np.array([[0.5, 0.3, 0.2]]), HOME_WIN)[0] == pytest.approx(0.38)


def test_score_forecast_leaves_missing_forecasts_unscored() -> None:
    """Every score per match; a match without a forecast gets no score at all."""
    index = pd.Index([3, 4])
    forecast = make_forecast(index, np.array([[0.5, 0.3, 0.2], [np.nan] * 3]))
    scores = score_forecast(forecast, pd.Series(["H", "A"], index=index))
    assert scores.loc[3, "rps"] == pytest.approx(0.145)
    assert scores.loc[4].isna().all()


def test_calibration_table() -> None:
    """Matches are grouped by the probability given; observed frequencies are compared.

    Four matches got 15% for a home win and one of them was won at home
    (observed 25%); two got 75% and both were won at home (observed 100%).
    """
    probabilities = [[0.15, 0.35, 0.5]] * 4 + [[0.75, 0.15, 0.1]] * 2
    index = pd.RangeIndex(6)
    forecast = make_forecast(index, np.array(probabilities))
    results = pd.Series(["H", "D", "A", "A", "H", "H"], index=index)

    table = calibration_table(forecast, results)

    assert table.loc[[("H", "10%-20%")]].to_numpy()[0].tolist() == pytest.approx([4, 0.15, 0.25])
    assert table.loc[[("H", "70%-80%")]].to_numpy()[0].tolist() == pytest.approx([2, 0.75, 1.0])
    assert table.xs("D")["matches"].sum() == 6


def test_paired_difference() -> None:
    """Mean of the match-by-match differences, with its standard error."""
    model = pd.Series([0.1, 0.2, 0.3, 0.4])
    reference = pd.Series([0.2, 0.2, 0.2, 0.2])
    difference, error = paired_difference(model, reference)
    assert difference == pytest.approx(0.05)
    assert error == pytest.approx(np.std([-0.1, 0.0, 0.1, 0.2], ddof=1) / 2)


def test_score_binary_forecast() -> None:
    """Yes/no forecasts (such as "more than 2.5 goals") get a log loss and a Brier score.

    80% for something that happened costs -log(0.8) and (1 - 0.8)^2; 50% for
    something that did not costs -log(0.5) and 0.5^2. No forecast, no score.
    """
    probability = pd.Series([0.8, 0.5, np.nan])
    happened = pd.Series([True, False, True])

    scores = score_binary_forecast(probability, happened)

    assert scores["log_loss"].tolist()[:2] == pytest.approx([-math.log(0.8), -math.log(0.5)])
    assert scores["brier"].tolist()[:2] == pytest.approx([0.04, 0.25])
    assert scores.iloc[2].isna().all()
