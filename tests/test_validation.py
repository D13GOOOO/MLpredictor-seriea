"""Tests for the sanity checks on the match table (``seriea.data.validation``).

The approach: start from a valid table, introduce one specific mistake, and
verify that validation catches it with the right message. Each mistake gets
its own test case, so a failing check is easy to pinpoint.
"""

from collections.abc import Callable
from typing import Any

import pandas as pd
import pytest

from seriea.data.football_data import parse_season_csv
from seriea.data.validation import DataValidationError, find_problems, validate_matches
from seriea.seasons import Season
from tests.helpers import NEW_FORMAT_CSV


@pytest.fixture
def matches() -> pd.DataFrame:
    """A small valid table (two matches of 2026-27), rebuilt fresh for every test."""
    return parse_season_csv(NEW_FORMAT_CSV, Season(2026))


def test_valid_data_passes(matches: pd.DataFrame) -> None:
    """The untouched sample passes: the checks do not raise false alarms."""
    validate_matches(matches)


def corrupt(column: str, value: Any) -> Callable[[pd.DataFrame], None]:
    """Return a function that overwrites ``column`` of the first row with ``value``."""

    def apply(frame: pd.DataFrame) -> None:
        frame.loc[0, column] = value

    return apply


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (corrupt("result", "A"), "does not match the score"),
        (corrupt("home_goals", -1), "negative goals"),
        (corrupt("home_goals_half_time", 9), "more goals at half time"),
        (corrupt("away_team", "Inter"), "plays itself"),
        (corrupt("date", pd.Timestamp("2025-05-01")), "outside its season"),
        (corrupt("odds_avg_home", 0.9), "odds_avg_home not above 1"),
        (corrupt("home_xg", -0.5), "negative home_xg"),
        (corrupt("home_team", None), "missing home_team"),
        (corrupt("match_id", "2627-juventus-napoli"), "appears twice"),
    ],
)
def test_detects_problems(
    matches: pd.DataFrame, change: Callable[[pd.DataFrame], None], expected: str
) -> None:
    """Each kind of mistake is caught, and the error message describes it."""
    change(matches)
    with pytest.raises(DataValidationError, match=expected):
        validate_matches(matches)


def test_detects_incomplete_season(matches: pd.DataFrame) -> None:
    """A finished season with missing matches is reported.

    The sample has four teams, which should play 4 * 3 = 12 matches, but only
    contains 2.
    """
    assert find_problems(matches, complete_seasons=["2026-27"]) == [
        "2026-27: 2 matches, but 4 teams should play 12"
    ]
