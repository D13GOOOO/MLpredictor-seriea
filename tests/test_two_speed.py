"""Tests for the two-speed model (``seriea.models.two_speed``).

The model fits the strengths twice: slowly, for a team's long-run level, and
then quickly, starting from that level instead of from an average team.
"""

import numpy as np
import pandas as pd
import pytest

from seriea.models.expected_goals import ExpectedGoalsModel
from seriea.models.poisson import GOAL_COLUMNS
from seriea.models.two_speed import TwoSpeedModel
from tests.helpers import synthetic_league


def _with_chances(matches: pd.DataFrame) -> pd.DataFrame:
    """The league with some xG and some shots on target, unrelated to the goals."""
    rng = np.random.default_rng(1)
    table = matches.copy()
    for side in ("home", "away"):
        table[f"{side}_xg_understat"] = rng.uniform(0.3, 2.5, len(table))
        table[f"{side}_shots_on_target"] = rng.integers(1, 9, len(table))
    half = len(table) // 2
    table.loc[table.index[:half], ["home_xg_understat", "away_xg_understat"]] = np.nan
    return table


def test_each_source_can_have_its_own_share() -> None:
    """Equal shares are the single share; a share of zero ignores that source alone."""
    matches = _with_chances(synthetic_league(seasons=2))

    one = ExpectedGoalsModel(share=0.4).add_features(matches)
    same = ExpectedGoalsModel(shares=(0.4, 0.4, 0.4)).add_features(matches)
    pd.testing.assert_frame_equal(one, same)

    no_shots = matches.drop(columns=["home_shots_on_target", "away_shots_on_target"])
    pd.testing.assert_frame_equal(
        ExpectedGoalsModel(shares=(0.4, 0.4, 0.0)).add_features(matches)[GOAL_COLUMNS],
        ExpectedGoalsModel(share=0.4).add_features(no_shots)[GOAL_COLUMNS],
    )


def test_there_must_be_one_valid_share_per_source() -> None:
    """Three sources need three proportions."""
    with pytest.raises(ValueError, match="share"):
        ExpectedGoalsModel(shares=(0.4, 0.4))
    with pytest.raises(ValueError, match="share"):
        ExpectedGoalsModel(shares=(0.4, 1.4, 0.2))


def test_without_recent_form_only_the_long_run_level_is_left() -> None:
    """A huge pull towards the slow strengths leaves exactly the slow model.

    The two half-lives are the same here, because the scoring level and the
    home advantage are not pulled towards anything: they follow the fast one.
    """
    matches = _with_chances(synthetic_league(seasons=3))
    shares = (0.7, 0.7, 0.3)

    stiff = TwoSpeedModel(ridge=1e6, half_life_days=1095.0).add_features(matches)
    slow = ExpectedGoalsModel(shares=shares, ridge=20.0, half_life_days=1095.0)

    ours = stiff[GOAL_COLUMNS].to_numpy()
    theirs = slow.add_features(matches)[GOAL_COLUMNS].to_numpy()
    known = ~np.isnan(ours).any(axis=1)
    assert ours[known] == pytest.approx(theirs[known], rel=0.002)


def test_recent_matches_move_a_team_away_from_its_long_run_level() -> None:
    """A side that starts winning big rises faster than in the slow model alone."""
    matches = synthetic_league(seasons=4, teams=8)
    last = matches["season"] == matches["season"].iloc[-1]
    weakest = "Team A"
    for side, other in (("home", "away"), ("away", "home")):
        changed = last & (matches[f"{side}_team"] == weakest)
        matches.loc[changed, f"{side}_goals"] = 4
        matches.loc[changed, f"{other}_goals"] = 0

    slow = ExpectedGoalsModel(shares=(0.7, 0.7, 0.3), ridge=20.0, half_life_days=1095.0)
    end = matches.index[last & (matches["home_team"] == weakest)][-1]
    fast_goals = TwoSpeedModel().add_features(matches).loc[end, GOAL_COLUMNS[0]]
    slow_goals = slow.add_features(matches).loc[end, GOAL_COLUMNS[0]]
    assert fast_goals > slow_goals


def test_two_speed_features_do_not_look_ahead() -> None:
    """Cutting the history short changes nothing already computed."""
    matches = _with_chances(synthetic_league(seasons=3))
    model = TwoSpeedModel()
    full = model.add_features(matches)
    for cut in (5, 31, 57, 80):
        pd.testing.assert_frame_equal(model.add_features(matches.iloc[:cut]), full.iloc[:cut])


def test_two_speed_refuses_meaningless_settings() -> None:
    """The slow fit has the same limits as every other."""
    with pytest.raises(ValueError, match="half-life"):
        TwoSpeedModel(slow_half_life_days=0.0)
    with pytest.raises(ValueError, match="ridge"):
        TwoSpeedModel(slow_ridge=0.0)
