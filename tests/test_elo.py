"""Tests for the Elo ratings (``seriea.ratings.elo``).

The matches here are invented and tiny, so every expected number can be
worked out by hand from the formulas in the module description.
"""

import pandas as pd
import pytest

from seriea.ratings.elo import (
    EloSettings,
    compute_elo,
    expected_home_score,
    final_ratings,
    goal_difference_multiplier,
    rating_history,
)

# The hand calculations below assume K = 20 and no home advantage. Spelling
# the settings out keeps the tests independent of the tuned defaults, which
# may change again in the future.
NO_HOME_ADVANTAGE = EloSettings(k_factor=20.0, home_advantage=0.0)


def make_matches(*rows: tuple[str, str, str, str, int, int]) -> pd.DataFrame:
    """Build a match table from ``(season, date, home, away, home goals, away goals)`` rows."""
    table = pd.DataFrame(
        rows, columns=["season", "date", "home_team", "away_team", "home_goals", "away_goals"]
    )
    table["date"] = pd.to_datetime(table["date"])
    difference = table["home_goals"] - table["away_goals"]
    table["result"] = "D"
    table.loc[difference > 0, "result"] = "H"
    table.loc[difference < 0, "result"] = "A"
    return table


def test_expected_score() -> None:
    """Equal teams: 0.5 each. A 400-point gap: about 0.91. Home advantage helps the hosts."""
    assert expected_home_score(1500, 1500, 0) == pytest.approx(0.5)
    assert expected_home_score(1900, 1500, 0) == pytest.approx(10 / 11)
    assert expected_home_score(1500, 1900, 0) + expected_home_score(1900, 1500, 0) == pytest.approx(
        1
    )
    assert expected_home_score(1500, 1500, 60) > 0.5


@pytest.mark.parametrize(
    ("margin", "multiplier"), [(0, 1), (1, 1), (-1, 1), (2, 1.5), (3, 1.75), (5, 2)]
)
def test_goal_difference_multiplier(margin: int, multiplier: float) -> None:
    """Wider wins count more, in either direction, following the published scale."""
    assert goal_difference_multiplier(margin) == pytest.approx(multiplier)


def test_ratings_before_each_match_use_only_earlier_results() -> None:
    """The first match starts level; the second sees the effect of the first, and nothing else.

    A wins 1-0 when both are at 1500: it was expected to score 0.5 and scored
    1, so it gains 20 * 1 * (1 - 0.5) = 10 points, and B loses 10.
    """
    matches = make_matches(
        ("2023-24", "2023-08-20", "A", "B", 1, 0),
        ("2023-24", "2024-01-20", "B", "A", 0, 0),
    )

    elo = compute_elo(matches, NO_HOME_ADVANTAGE)

    assert list(elo.loc[0, ["home_elo", "away_elo"]]) == [1500, 1500]
    assert elo.loc[0, "home_elo_expected"] == pytest.approx(0.5)
    assert list(elo.loc[1, ["home_elo", "away_elo"]]) == [1490, 1510]  # B at home, A away


def test_points_are_only_exchanged() -> None:
    """Within a season, whatever one team gains another loses: the total stays the same."""
    matches = make_matches(
        ("2023-24", "2023-08-20", "A", "B", 3, 0),
        ("2023-24", "2023-08-27", "C", "A", 2, 2),
        ("2023-24", "2023-09-03", "B", "C", 0, 1),
    )
    assert final_ratings(matches)["elo"].sum() == pytest.approx(3 * 1500)


def test_new_season_regresses_and_promoted_team_replaces_relegated() -> None:
    """Between seasons ratings shrink towards the average; a newcomer inherits the relegated rating.

    After season one A has 1510 and B 1490 (average 1500). In season two B is
    replaced by C, which starts from B's 1490. With carry_over 0.8: A starts
    at 1500 + 0.8 * 10 = 1508, C at 1500 - 0.8 * 10 = 1492.
    """
    matches = make_matches(
        ("2023-24", "2023-08-20", "A", "B", 1, 0),
        ("2024-25", "2024-08-20", "A", "C", 0, 0),
    )

    elo = compute_elo(matches, NO_HOME_ADVANTAGE)

    assert elo.loc[1, "home_elo"] == pytest.approx(1508)
    assert elo.loc[1, "away_elo"] == pytest.approx(1492)


def test_final_ratings_rank_the_latest_season() -> None:
    """The final table lists the latest season's teams, strongest first, numbered from 1."""
    matches = make_matches(("2023-24", "2023-08-20", "A", "B", 1, 0))
    table = final_ratings(matches, NO_HOME_ADVANTAGE)
    assert list(table["team"]) == ["A", "B"]
    assert list(table.index) == [1, 2]


def test_unsorted_matches_are_refused() -> None:
    """Out-of-order matches would leak future results into earlier ratings: refuse them."""
    matches = make_matches(
        ("2023-24", "2024-01-20", "B", "A", 0, 0),
        ("2023-24", "2023-08-20", "A", "B", 1, 0),
    )
    with pytest.raises(ValueError, match="sorted by date"):
        compute_elo(matches)


def test_the_history_of_the_ratings_stops_when_a_team_is_away() -> None:
    """One column per team; a season in Serie B is a gap, not a flat line.

    The last value of each team is its rating after its last match.
    """
    matches = pd.DataFrame(
        [
            ("2020-21", "2020-09-01", "A", "B", 1, 0),
            ("2020-21", "2020-09-08", "C", "A", 0, 0),
            ("2021-22", "2021-09-01", "A", "D", 2, 0),
            ("2021-22", "2021-09-08", "D", "C", 1, 1),
            ("2022-23", "2022-09-01", "B", "A", 0, 1),
        ],
        columns=["season", "date", "home_team", "away_team", "home_goals", "away_goals"],
    )
    matches["date"] = pd.to_datetime(matches["date"])

    history = rating_history(matches)

    assert history.index.is_monotonic_increasing
    assert history.columns.tolist() == ["A", "B", "C", "D"]
    known = history["B"].notna().groupby(pd.DatetimeIndex(history.index).year).mean()
    assert known.to_dict() == {2020: 1.0, 2021: 0.0, 2022: 1.0}
    final = final_ratings(matches).set_index("team")["elo"]
    assert history["A"].dropna().iloc[-1] == pytest.approx(final["A"])
    assert history["B"].dropna().iloc[-1] == pytest.approx(final["B"])
