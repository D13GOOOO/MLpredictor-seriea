"""Tests for the time-decay weights (``seriea.recency``).

The weights decide how much each past match counts when a model is fitted:
a match played today counts fully, one played a half-life ago counts half,
and so on. These tests pin down that rule and the inputs it refuses.
"""

import math

import numpy as np
import pandas as pd
import pytest

from seriea.recency import decay_weights

REFERENCE = pd.Timestamp("2020-06-30")


def test_weight_halves_every_half_life() -> None:
    """Age 0 counts 1, one half-life counts 1/2, two half-lives 1/4."""
    dates = pd.Series(pd.to_datetime(["2020-06-30", "2020-05-31", "2020-05-01"]))

    weights = decay_weights(dates, REFERENCE, half_life_days=30)

    assert weights == pytest.approx([1.0, 0.5, 0.25])


def test_weights_never_increase_with_age() -> None:
    """Older matches never count more than newer ones, and every weight stays positive."""
    dates = pd.Series(pd.date_range("2010-08-01", REFERENCE, freq="7D"))

    weights = decay_weights(dates, REFERENCE, half_life_days=365)

    assert np.all(np.diff(weights) >= 0)  # dates go forward, so weights go up
    assert np.all((weights > 0) & (weights <= 1))


def test_no_half_life_means_equal_weights() -> None:
    """``None`` (no decay) and an infinite half-life both give every match a weight of 1."""
    dates = pd.Series(pd.to_datetime(["1995-01-01", "2020-06-30"]))

    assert decay_weights(dates, REFERENCE, half_life_days=None) == pytest.approx([1.0, 1.0])
    assert decay_weights(dates, REFERENCE, half_life_days=math.inf) == pytest.approx([1.0, 1.0])


def test_matches_after_the_reference_date_are_refused() -> None:
    """A match later than the reference date would be a look-ahead: refuse it loudly."""
    dates = pd.Series(pd.to_datetime(["2020-06-30", "2020-07-01"]))

    with pytest.raises(ValueError, match="after the reference date"):
        decay_weights(dates, REFERENCE, half_life_days=30)


@pytest.mark.parametrize("half_life", [0.0, -10.0, math.nan])
def test_half_life_must_be_positive(half_life: float) -> None:
    """A half-life of zero, a negative one or a missing number has no meaning."""
    dates = pd.Series(pd.to_datetime(["2020-06-30"]))

    with pytest.raises(ValueError, match="half-life"):
        decay_weights(dates, REFERENCE, half_life_days=half_life)


def test_missing_dates_are_refused() -> None:
    """A match without a date cannot be given a weight."""
    dates = pd.Series(pd.to_datetime(["2020-06-30", None]))

    with pytest.raises(ValueError, match="date"):
        decay_weights(dates, REFERENCE, half_life_days=30)
