"""Tests for the ratings and the standings on a table that ends with matches still to be played.

The feature table (``seriea.features``) must describe the coming matches with
the same code that describes the past ones, or the forecasts of next Sunday
would not be those the backtest judged. So everything that walks through the
matches must accept, at the end of the table, some without a result: they
get their pre-match values and teach nothing.
"""

import pandas as pd

from seriea.context.standings import LeagueFormat, add_standings
from seriea.ratings.elo import compute_elo
from tests.helpers import synthetic_league


def _with_unplayed(matches: pd.DataFrame, count: int) -> pd.DataFrame:
    """The table with the outcome of the last ``count`` matches unknown."""
    table = matches.astype({"home_goals": "Int64", "away_goals": "Int64", "result": "string"})
    table.loc[table.index[-count:], ["home_goals", "away_goals", "result"]] = pd.NA
    return table


def _small_format(season: str) -> LeagueFormat:
    """The format of the made-up league of six teams."""
    return LeagueFormat(teams=6, european_places=2, relegated=1)


def test_elo_rates_the_sides_of_a_match_still_to_be_played() -> None:
    """The first match without a result gets the ratings it would have had anyway."""
    matches = synthetic_league(seasons=2)
    full = compute_elo(matches)
    unplayed = compute_elo(_with_unplayed(matches, 3))
    pd.testing.assert_frame_equal(unplayed.iloc[:-2], full.iloc[:-2])


def test_a_match_without_a_result_does_not_move_the_ratings() -> None:
    """Two unplayed matches in a row of the same side see the same rating."""
    matches = _with_unplayed(synthetic_league(seasons=2), 30)
    ratings = compute_elo(matches).iloc[-30:]
    teams = matches.iloc[-30:]
    for team in teams["home_team"].unique():
        assert ratings.loc[teams["home_team"] == team, "home_elo"].nunique() == 1


def test_the_standings_ignore_the_matches_still_to_be_played() -> None:
    """They give no points, and do not count as played."""
    matches = synthetic_league(seasons=2)
    full = add_standings(matches, _small_format)
    unplayed = add_standings(_with_unplayed(matches, 3), _small_format)
    columns = [name for name in full if name not in matches]
    pd.testing.assert_frame_equal(unplayed[columns].iloc[:-2], full[columns].iloc[:-2])
