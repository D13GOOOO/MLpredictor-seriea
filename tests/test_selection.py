"""Tests for the selection of context features (``seriea.evaluation.selection``).

A group of features is kept only if it clearly improves the forecasts on the
tuning seasons. These tests check the rule itself, and that it keeps a
feature that really drives the goals.
"""

import numpy as np
import pytest

from seriea.evaluation.selection import (
    compare_feature_groups,
    compare_market_weights,
    gain_over,
    is_selected,
)
from seriea.models.baselines import UniformModel
from seriea.models.dixon_coles import DixonColesModel
from seriea.seasons import Season
from tests.helpers import synthetic_league


@pytest.mark.parametrize(
    ("gain", "standard_error", "expected"),
    [
        (0.0010, 0.0005, True),  # two standard errors
        (0.0005, 0.0005, True),  # exactly one: the threshold
        (0.0004, 0.0005, False),  # less than one
        (-0.0010, 0.0005, False),  # it makes things worse
        (0.0, 0.0, False),  # no difference at all
    ],
)
def test_the_rule_needs_a_gain_of_one_standard_error(
    gain: float, standard_error: float, expected: bool
) -> None:
    """A group is kept when its RPS gain is positive and at least one standard error."""
    assert is_selected(gain, standard_error) is expected


def test_a_useful_feature_is_selected() -> None:
    """In a league where a pre-match signal drives the goals, its group passes the rule.

    A second group of pure noise is compared too: whatever its result, it
    must gain less than the real signal.
    """
    matches = synthetic_league(seasons=5, teams=8, seed=6, signal=0.4)
    rng = np.random.default_rng(0)
    matches["home_noise"] = rng.normal(size=len(matches))
    matches["away_noise"] = rng.normal(size=len(matches))

    table = compare_feature_groups(
        matches, [Season(2013), Season(2014)], {"signal": ("signal",), "noise": ("noise",)}
    )

    assert list(table.index) == ["signal", "noise"]
    assert {"rps", "rps_gain", "standard_error", "selected"} <= set(table.columns)
    assert table.loc["signal", "selected"]
    gains = table["rps_gain"].astype(float)
    assert gains["signal"] > gains["noise"]


def test_a_better_model_is_selected_over_a_worse_one() -> None:
    """Two models are compared match by match, and the rule applied to the difference."""
    matches = synthetic_league(seasons=3, teams=8)
    model, naive = DixonColesModel(), UniformModel()

    better = gain_over(matches, [Season(2012)], model, naive)
    worse = gain_over(matches, [Season(2012)], naive, model)

    assert better.selected and not worse.selected
    assert better.gain == pytest.approx(-worse.gain)
    assert better.standard_error == pytest.approx(worse.standard_error)
    assert better.rps < worse.rps


# --- The model + market track ------------------------------------------------------------


def _big_league() -> object:
    """Sixteen teams, so that a season holds enough matches to tell forecasts apart."""
    matches = synthetic_league(seasons=3, teams=16, rho=-0.05)
    return matches.sort_values("date", kind="stable").reset_index(drop=True)


def test_a_market_that_knows_the_truth_needs_no_model() -> None:
    """The synthetic odds come from the true probabilities: no share of the model passes the rule.

    (A share can still score a hair better than the market alone by chance:
    that is exactly what the rule is there to ignore.)
    """
    matches = _big_league()

    table = compare_market_weights(matches, [Season(2012)], weights=(0.0, 0.5, 1.0))  # type: ignore[arg-type]

    assert list(table.index) == [0.0, 0.5, 1.0]
    rps = table["rps"].to_numpy()
    assert rps[2] > rps[0]  # the model alone is clearly worse than the market
    assert table["rps_gain"].to_numpy()[0] == 0.0
    assert not table["selected"].any()


def test_a_useless_market_gives_way_to_the_model() -> None:
    """With the same odds on every match the market knows nothing: the model's share wins."""
    matches = _big_league()
    for outcome, price in (("home", 2.6), ("draw", 3.3), ("away", 2.9)):
        matches[f"odds_avg_{outcome}"] = price  # type: ignore[index]
    matches["odds_avg_over_2_5"], matches["odds_avg_under_2_5"] = 1.9, 1.9  # type: ignore[index]

    table = compare_market_weights(matches, [Season(2012)], weights=(0.0, 0.5, 1.0))  # type: ignore[arg-type]

    best = int(table["rps"].to_numpy().argmin())
    assert best > 0
    assert table["selected"].to_numpy()[best]
