"""Tests for the forecast format (``seriea.forecasts``).

A forecast that is subtly malformed (rows shuffled, probabilities not adding
up) would produce plausible-looking but meaningless scores, so the checks
must catch each of these mistakes.
"""

import numpy as np
import pandas as pd
import pytest

from seriea.forecasts import PROBABILITY_COLUMNS, check_forecast, make_forecast

INDEX = pd.Index([10, 11, 12])


def test_valid_forecast_is_accepted_including_empty_rows() -> None:
    """Complete rows that add up to 1, and rows left entirely empty, are both fine."""
    forecast = make_forecast(
        INDEX, np.array([[0.5, 0.3, 0.2], [np.nan, np.nan, np.nan], [1 / 3, 1 / 3, 1 / 3]])
    )
    assert list(forecast.columns) == PROBABILITY_COLUMNS
    assert forecast.index.equals(INDEX)


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([[0.5, 0.3, 0.3]] * 3, "add up to 1"),
        ([[1.2, -0.1, -0.1]] * 3, "between 0 and 1"),
        ([[0.5, np.nan, 0.5]] * 3, "partly filled"),
    ],
)
def test_bad_probabilities_are_refused(rows: list[list[float]], message: str) -> None:
    """Sums other than 1, values outside 0-1 and half-empty rows are all errors."""
    with pytest.raises(ValueError, match=message):
        make_forecast(INDEX, np.array(rows))


def test_wrong_rows_or_columns_are_refused() -> None:
    """A forecast must cover exactly the given matches, in order, with the standard columns."""
    forecast = make_forecast(INDEX, np.full((3, 3), 1 / 3))
    with pytest.raises(ValueError, match="rows do not match"):
        check_forecast(forecast, pd.Index([12, 11, 10]))
    with pytest.raises(ValueError, match="columns"):
        check_forecast(forecast.rename(columns={"p_draw": "draw"}), INDEX)
