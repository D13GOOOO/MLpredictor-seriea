"""Tests for the context features (``seriea.context``).

Context features describe the circumstances of a match rather than the
strength of the teams: how rested each side is, what it still has to play
for. Like every feature, each one may only use what was known before
kick-off, and the tests check that by cutting the history short.
"""

import pandas as pd
import pytest

from seriea.context.schedule import add_rest
from tests.helpers import synthetic_league


def _tiny_league() -> pd.DataFrame:
    """Five matches between three teams, with known dates."""
    rows = [
        ("2020-09-20", "A", "B", 1, 0),
        ("2020-09-23", "C", "A", 2, 2),  # A played 3 days before
        ("2020-09-27", "B", "C", 0, 1),  # B played 7 days before, C 4 days before
        ("2020-10-18", "A", "C", 3, 1),  # A 25 days, C 21 days: both capped at 14
        ("2020-10-19", "B", "A", 1, 1),  # B played 22 days before, A 1 day before
    ]
    frame = pd.DataFrame(
        rows, columns=["date", "home_team", "away_team", "home_goals", "away_goals"]
    )
    frame["date"] = pd.to_datetime(frame["date"])
    frame["season"] = "2020-21"
    return frame


def test_rest_counts_the_days_since_each_sides_previous_match() -> None:
    """In weeks, capped at two: a first match counts as fully rested."""
    table = add_rest(_tiny_league())

    assert table["home_rest"].tolist() == pytest.approx([2.0, 2.0, 1.0, 2.0, 2.0])
    assert table["away_rest"].tolist() == pytest.approx([2.0, 3 / 7, 4 / 7, 2.0, 1 / 7])


def test_rest_does_not_look_ahead() -> None:
    """The rest of a match must not change when later matches are removed."""
    matches = synthetic_league(seasons=2)
    full = add_rest(matches)
    for cut in (1, 7, 30, 31, 45):
        pd.testing.assert_frame_equal(add_rest(matches.iloc[:cut]), full.iloc[:cut])
