"""Tests for the selection of context features (``seriea.evaluation.selection``).

A group of features is kept only if it clearly improves the forecasts on the
tuning seasons. These tests check the rule itself, and that it keeps a
feature that really drives the goals.
"""

import numpy as np
import pytest

from seriea.evaluation.selection import compare_feature_groups, is_selected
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
