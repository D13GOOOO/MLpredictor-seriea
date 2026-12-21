"""Tests for the fatigue features built from cup matches (``seriea.context.fixtures``).

A tiny season: three clubs, a few Serie A matches and a few cup matches with
known dates, so every value can be worked out by hand.
"""

import pandas as pd
import pytest

from seriea.context.fixtures import add_fixtures
from seriea.context.schedule import add_rest
from tests.helpers import synthetic_league


def _league() -> pd.DataFrame:
    rows = [
        ("2020-09-20", "A", "B"),  # a Sunday
        ("2020-09-27", "B", "A"),  # A played a cup match on the Wednesday before
        ("2020-10-04", "A", "C"),
        ("2020-10-25", "C", "B"),  # three weeks later: everyone rested
    ]
    frame = pd.DataFrame(rows, columns=["date", "home_team", "away_team"])
    frame["date"] = pd.to_datetime(frame["date"])
    return frame


def _cups() -> pd.DataFrame:
    rows = [
        ("2020-09-23", "Champions League", "A", "Foreign club", 1, 0),
        ("2020-09-30", "Champions League", "Foreign club", "A", 2, 2),
        ("2020-10-27", "Coppa Italia", "B", "Lower league club", None, None),  # not played yet
    ]
    frame = pd.DataFrame(
        rows,
        columns=["date", "competition", "home_team", "away_team", "home_goals", "away_goals"],
    )
    frame["date"] = pd.to_datetime(frame["date"])
    return frame


def test_rest_counts_every_competition() -> None:
    """The midweek cup match shortens A's rest before its next league match to four days."""
    table = add_fixtures(_league(), _cups())

    # A: first match; 4 days after the cup match on 23 September; 4 after the one on the 30th.
    assert table["home_rest_all"].tolist() == pytest.approx([2.0, 1.0, 4 / 7, 2.0])
    assert table["away_rest_all"].tolist() == pytest.approx([2.0, 4 / 7, 2.0, 2.0])


def test_next_cup_counts_the_days_to_the_side_s_next_cup_match() -> None:
    """A plays in Europe three days after its first two league matches; B's cup match is
    two days after its last league match, and is counted although not played yet."""
    table = add_fixtures(_league(), _cups())

    assert table["home_next_cup"].tolist() == pytest.approx([3 / 7, 2.0, 2.0, 2.0])
    assert table["away_next_cup"].tolist() == pytest.approx([2.0, 3 / 7, 2.0, 2 / 7])


def test_without_cup_matches_rest_is_the_league_rest() -> None:
    """A season without cup matches gives the same rest as the Serie A-only feature."""
    matches = synthetic_league(seasons=2)
    no_cups = _cups().iloc[:0]

    table = add_fixtures(matches, no_cups)
    league_only = add_rest(matches)

    assert table["home_rest_all"].tolist() == pytest.approx(league_only["home_rest"].tolist())
    assert table["away_rest_all"].tolist() == pytest.approx(league_only["away_rest"].tolist())
    assert (table[["home_next_cup", "away_next_cup"]] == 2.0).all().all()


def test_rest_does_not_look_ahead() -> None:
    """Cutting both tables at any date leaves the rest of the earlier matches unchanged."""
    league, cups = _league(), _cups()
    full = add_fixtures(league, cups)
    for cut in league["date"]:
        earlier = league[league["date"] < cut]
        cut_table = add_fixtures(earlier, cups[cups["date"] < cut])
        assert cut_table["home_rest_all"].tolist() == full["home_rest_all"][: len(earlier)].tolist()
        assert cut_table["away_rest_all"].tolist() == full["away_rest_all"][: len(earlier)].tolist()


def test_next_cup_uses_only_the_dates_of_coming_matches_not_their_results() -> None:
    """A coming cup match is known from the fixture list; its result is not, and is not used."""
    league, cups = _league(), _cups()
    without_results = cups.assign(home_goals=None, away_goals=None)

    pd.testing.assert_frame_equal(add_fixtures(league, cups), add_fixtures(league, without_results))
