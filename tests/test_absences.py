"""Tests for the missing regulars: the value (``seriea.context.absences``) and the
correction of the forecasts (``seriea.models.absences``).
"""

import numpy as np
import pandas as pd
import pytest

from seriea.context.absences import add_absences
from seriea.evaluation.backtest import walk_forward
from seriea.models.absences import ABSENCE_WEIGHTS, AbsencesModel
from seriea.models.baselines import FrequencyModel
from seriea.models.past_odds import PastOddsModel
from seriea.models.two_speed import TwoSpeedModel
from seriea.seasons import Season
from tests.helpers import synthetic_league


def _lineups(matches: pd.DataFrame, missing: dict[tuple[str, int], int]) -> pd.DataFrame:
    """Sixteen players a side, the first eleven for 90 minutes.

    ``missing`` maps a team and the number of its match in the season (from 0)
    to how many of its eleven regulars are left out of that squad.
    """
    rows = []
    played: dict[tuple[str, str], int] = {}
    columns = [matches[name].astype(str) for name in ("season", "home_team", "away_team")]
    for season, home, away in zip(*columns, strict=True):
        for team in (home, away):
            number = played.get((season, team), 0)
            played[season, team] = number + 1
            out = missing.get((team, number), 0)
            rows += [
                {
                    "season": season,
                    "home_team": home,
                    "away_team": away,
                    "team": team,
                    "player": f"{team}{player}",
                    "minutes": 90.0 if player < 11 else 0.0,
                }
                for player in range(out, 16)
            ]
    return pd.DataFrame(rows)


def _value(matches: pd.DataFrame, table: pd.DataFrame, team: str, number: int) -> float:
    """The value of ``team`` before its match ``number`` of the first season."""
    season = matches["season"].iloc[0]
    own = matches[
        (matches["season"] == season)
        & ((matches["home_team"] == team) | (matches["away_team"] == team))
    ]
    row = table.loc[own.index[number]]
    side = "home" if row["home_team"] == team else "away"
    return float(row[f"{side}_missing"])


def test_the_value_is_the_share_of_the_minutes_missing_from_the_last_squad() -> None:
    """Two regulars out of the fifth match: before the sixth, their share of the last five."""
    matches = synthetic_league(seasons=1)
    table = add_absences(matches, _lineups(matches, {("Team A", 4): 2}))

    assert np.isnan(_value(matches, table, "Team A", 3))  # only three matches known
    assert _value(matches, table, "Team A", 4) == 0.0
    # Two players with 4 x 90 minutes each, over 4 x 11 x 90 + 9 x 90 in all.
    assert _value(matches, table, "Team A", 5) == pytest.approx(8 / 53)
    assert _value(matches, table, "Team A", 6) == 0.0  # back in the squad


def test_the_value_needs_the_last_line_up() -> None:
    """If the last match is not known, nothing is assumed."""
    matches = synthetic_league(seasons=1)
    lineups = _lineups(matches, {})
    own = matches[(matches["home_team"] == "Team A") | (matches["away_team"] == "Team A")]
    lost = own.iloc[5]
    gone = (lineups["home_team"] == lost["home_team"]) & (lineups["away_team"] == lost["away_team"])
    table = add_absences(matches, lineups[~gone])
    assert np.isnan(_value(matches, table, "Team A", 6))
    assert _value(matches, table, "Team A", 7) == 0.0


def test_the_value_does_not_look_ahead() -> None:
    """Neither later matches nor the match's own line-up change it."""
    matches = synthetic_league(seasons=2)
    lineups = _lineups(matches, {("Team A", 4): 2, ("Team B", 7): 1})
    full = add_absences(matches, lineups)
    for cut in (12, 20, 45):
        pd.testing.assert_frame_equal(add_absences(matches.iloc[:cut], lineups), full.iloc[:cut])
        before = matches.iloc[:cut][["season", "home_team", "away_team"]]
        known = lineups.merge(before, on=["season", "home_team", "away_team"])
        with_next = add_absences(matches.iloc[: cut + 1], known)
        pd.testing.assert_series_equal(with_next.iloc[cut], full.iloc[cut])


def test_missing_regulars_lower_a_side_s_chances() -> None:
    """The correction is exactly the documented formula, and nothing where the value is unknown."""
    matches = synthetic_league(seasons=2)
    lineups = _lineups(matches, {("Team A", number): 2 for number in range(4, 10)})
    model = AbsencesModel(FrequencyModel(), weight=-0.8, lineups=lineups)

    before = walk_forward(matches, FrequencyModel(), [Season(2011)])
    after = walk_forward(matches, model, [Season(2011)])

    table = add_absences(matches, lineups).loc[before.index]
    gap = (table["home_missing"] - table["away_missing"]).to_numpy()
    unknown = np.isnan(gap)
    assert unknown.any()
    np.testing.assert_allclose(after[unknown], before[unknown])
    odds_before = np.log(before["p_home"] / before["p_away"]).to_numpy()
    odds_after = np.log(after["p_home"] / after["p_away"]).to_numpy()
    np.testing.assert_allclose((odds_after - odds_before)[~unknown], -0.8 * gap[~unknown])
    assert np.nanmax(np.abs(gap)) > 0
    np.testing.assert_allclose(after.sum(axis=1), 1.0)
    assert model.name == "frequencies + absences"


def test_the_weights_are_the_ones_fixed_in_advance() -> None:
    """Changing them would need a new test on matches never seen (docs/players.md)."""
    assert {PastOddsModel.name: -0.80, TwoSpeedModel.name: -1.04} == ABSENCE_WEIGHTS
