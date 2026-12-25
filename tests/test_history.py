"""Tests for what each side did lately (``seriea.features.history``).

Small tables with known scores, so that every average can be checked by hand.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd
import pytest

from seriea.features.history import (
    add_chances,
    add_form,
    add_surprise,
    add_venue,
)
from tests.helpers import synthetic_league


def _games(rows: Sequence[tuple[str, str, str, int | None, int | None]]) -> pd.DataFrame:
    """A match table from (date, home, away, home goals, away goals)."""
    table = pd.DataFrame(
        rows, columns=["date", "home_team", "away_team", "home_goals", "away_goals"]
    )
    table["date"] = pd.to_datetime(table["date"])
    year = table["date"].dt.year - (table["date"].dt.month < 7)
    table["season"] = [f"{y}-{(y + 1) % 100:02d}" for y in year]
    return table.astype({"home_goals": "Int64", "away_goals": "Int64"})


def _against_others(
    results: Sequence[tuple[int, int]], start: str = "2020-09-20", at_home: bool = True
) -> pd.DataFrame:
    """A side "A" that plays another opponent every week, with the scores given (A's goals first)."""
    days = pd.date_range(start, periods=len(results), freq="7D")
    return _games(
        [
            (str(day.date()), "A", f"X{n}", own, other)
            if at_home
            else (str(day.date()), f"X{n}", "A", other, own)
            for n, (day, (own, other)) in enumerate(zip(days, results, strict=True))
        ]
    )


def test_form_averages_the_last_five_matches() -> None:
    """Points and goals a match, over the last five matches of the season before this one."""
    scores = [(9, 0), (1, 0), (2, 2), (0, 3), (4, 1), (1, 1), (5, 5)]
    table = add_form(_against_others(scores))
    last = table.iloc[-1]  # the 9-0 is six matches old, and the 5-5 is the match itself
    assert last["home_points"] == pytest.approx((3 + 1 + 0 + 3 + 1) / 5)
    assert last["home_scored"] == pytest.approx((1 + 2 + 0 + 4 + 1) / 5)
    assert last["home_conceded"] == pytest.approx((0 + 2 + 3 + 1 + 1) / 5)
    assert table["home_played"].tolist() == [0, 1, 2, 3, 4, 5, 6]


def test_form_is_the_same_wherever_the_side_played() -> None:
    """Goals scored away are goals scored: the columns follow the side, not the ground."""
    scores = [(1, 0), (2, 2), (0, 3), (4, 1)]
    home = add_form(_against_others(scores)).iloc[-1]
    away = add_form(_against_others(scores, at_home=False)).iloc[-1]
    for name in ("points", "scored", "conceded", "played"):
        assert home[f"home_{name}"] == away[f"away_{name}"]


def test_form_is_unknown_in_the_first_matches_of_a_season() -> None:
    """Two matches say too little, and last season's form is another team's."""
    table = add_form(
        pd.concat(
            [_against_others([(1, 0)] * 6), _against_others([(1, 0)] * 4, start="2021-08-22")],
            ignore_index=True,
        )
    )
    assert table["home_points"].isna().tolist() == [True] * 3 + [False] * 3 + [True] * 3 + [False]


def test_chances_average_the_known_matches_and_need_enough_of_them() -> None:
    """Up to ten matches back, at least four of which with both numbers."""
    table = _against_others([(1, 0)] * 7)
    table["home_shots_on_target"] = pd.array([3, 5, None, 4, 8, 1, 2], dtype="Int64")
    table["away_shots_on_target"] = pd.array([1, 1, 9, 1, 5, 1, 2], dtype="Int64")
    found = add_chances(table)
    assert found["home_shots_for"].isna().tolist() == [True] * 5 + [False] * 2
    assert found["home_shots_for"].iloc[5] == pytest.approx((3 + 5 + 4 + 8) / 4)
    assert found["home_shots_against"].iloc[5] == pytest.approx((1 + 1 + 1 + 5) / 4)


def test_xg_comes_from_the_best_source_of_each_match() -> None:
    """Understat's first, then football-data's; without either column it is just unknown."""
    table = _against_others([(1, 0)] * 6)
    assert add_chances(table)["home_xg_for"].isna().all()
    table["home_xg_understat"] = [1.0, 1.0, np.nan, np.nan, 9.0, 9.0]
    table["away_xg_understat"] = 0.5
    table["home_xg"] = [7.0, 7.0, 2.0, 2.0, 7.0, 7.0]
    table["away_xg"] = 0.7
    assert add_chances(table)["home_xg_for"].iloc[4] == pytest.approx((1 + 1 + 2 + 2) / 4)


def test_surprise_is_the_goal_difference_the_market_did_not_expect() -> None:
    """The goals of the last match, minus those its odds expected, for both of its sides."""
    matches = synthetic_league(seasons=1)
    table = add_surprise(matches, _expected(matches, 1.5, 1.0))
    residual = (matches["home_goals"] - matches["away_goals"]) - 0.5
    for row in (20, 25, 29):
        team = matches["home_team"].iloc[row]
        before = matches.iloc[:row]
        mine = before[(before["home_team"] == team) | (before["away_team"] == team)]
        signs = np.where(mine["home_team"] == team, 1, -1)
        own = (residual.loc[mine.index] * signs).to_numpy()
        assert table["home_surprise_last"].iloc[row] == pytest.approx(own[-1])
        assert table["home_surprise"].iloc[row] == pytest.approx(own[-5:].mean())


def test_a_match_without_odds_is_no_surprise_to_anyone() -> None:
    """Without a price nobody can say what was expected: unknown, not zero."""
    matches = synthetic_league(seasons=1)
    table = add_surprise(matches, _expected(matches, np.nan, np.nan))
    assert table[["home_surprise_last", "away_surprise"]].isna().all().all()


def test_venue_looks_at_matches_on_the_same_kind_of_ground() -> None:
    """How a side did at home for a home match, over two years, whatever it did away."""
    home = _against_others([(3, 0)] * 12, start="2020-09-20")
    away = _against_others([(0, 4)] * 12, start="2020-09-23", at_home=False)
    table = pd.concat([home, away]).sort_values("date", ignore_index=True)
    found = add_venue(table, _expected(table, 1.0, 1.0))
    last_home = found[found["home_team"] == "A"].iloc[-1]
    last_away = found[found["away_team"] == "A"].iloc[-1]
    assert last_home["home_venue"] == pytest.approx(3.0)
    assert last_away["away_venue"] == pytest.approx(-4.0)
    # Ten matches at home are needed, and the match itself is not one of them.
    assert found.loc[found["home_team"] == "A", "home_venue"].notna().sum() == 2


def test_venue_forgets_after_two_years() -> None:
    """A side back in Serie A after years away starts from nothing."""
    old = _against_others([(3, 0)] * 12, start="2015-09-20")
    back = _against_others([(1, 1)] * 2, start="2020-09-20")
    table = pd.concat([old, back], ignore_index=True)
    assert add_venue(table, _expected(table, 1.0, 1.0))["home_venue"].iloc[-2:].isna().all()


def _expected(matches: pd.DataFrame, home: float, away: float) -> tuple[np.ndarray, np.ndarray]:
    """The same expected goals for every match."""
    return np.full(len(matches), home), np.full(len(matches), away)
