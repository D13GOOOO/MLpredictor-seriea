"""Tests for the expected goals model (``seriea.models.expected_goals``).

The model fits the Dixon-Coles strengths on a mix of the goals scored and the
chances created. The first tests check how the chances of a match are read
(which source, on which scale), the later ones the model itself: a share of
zero changes nothing, better information gives better forecasts, and nothing
looks ahead.
"""

import numpy as np
import pandas as pd
import pytest

from seriea.evaluation.backtest import walk_forward
from seriea.evaluation.metrics import score_forecast
from seriea.models.dixon_coles import DixonColesModel
from seriea.models.expected_goals import (
    LEVEL_EVIDENCE,
    SHOTS_ON_TARGET,
    ExpectedGoalsModel,
    chances_in_goals,
)
from seriea.models.poisson import GOAL_COLUMNS
from seriea.seasons import Season
from tests.helpers import synthetic_league


def _match(season: str = "2015-16", **values: float) -> dict[str, object]:
    """One match, 1-1 unless said otherwise, with only the statistics given."""
    return {"season": season, "home_goals": 1, "away_goals": 1, **values}


def _league_with_chances(seed: int = 3) -> pd.DataFrame:
    """A made-up league where the xG of a match is the true average of its goals.

    ``synthetic_league`` gives team A to H evenly spaced strengths from -0.5
    to 0.5 and the home side a boost of 0.3; the same formula written here
    gives each side's true average, a perfect xG.
    """
    matches = synthetic_league(seasons=4, teams=8, seed=seed)
    strength = dict(
        zip(sorted(matches["home_team"].unique()), np.linspace(-0.5, 0.5, 8), strict=True)
    )
    gap = matches["home_team"].map(strength) - matches["away_team"].map(strength)
    matches["home_xg_understat"] = np.exp(0.3 + gap)
    matches["away_xg_understat"] = np.exp(-gap)
    return matches


# --- Reading the chances of a match ------------------------------------------------------


def test_the_best_source_with_both_sides_is_used() -> None:
    """Understat first, then football-data.co.uk's xG, then shots on target, then nothing.

    A source that knows only one side of a match is skipped: comparing one
    side's xG with the other's shots would favour whichever scale is larger.
    """
    matches = pd.DataFrame(
        [
            _match(
                home_xg_understat=2.0, away_xg_understat=1.0, home_xg=9.0, away_xg=9.0,
                home_shots_on_target=9, away_shots_on_target=9,
            ),
            _match(home_xg_understat=9.0, home_xg=2.0, away_xg=1.0),
            _match(home_shots_on_target=8, away_shots_on_target=4),
            _match(home_shots_on_target=8),
        ]
    )  # fmt: skip

    home, away = chances_in_goals(matches)

    # The scale of each source moves the level, never the balance between the sides.
    assert home[:3] / away[:3] == pytest.approx([2.0, 2.0, 2.0])
    assert np.isnan([home[3], away[3]]).all()


def test_shots_on_target_are_read_from_whole_number_columns() -> None:
    """The real table stores shots as whole numbers that may be missing (pandas' Int64)."""
    matches = pd.DataFrame([_match(), _match()])
    matches["home_shots_on_target"] = pd.array([5, None], dtype="Int64")
    matches["away_shots_on_target"] = pd.array([3, None], dtype="Int64")

    home, _ = chances_in_goals(matches)

    assert np.isfinite(home[0])
    assert np.isnan(home[1])


def test_each_source_is_put_on_the_scale_of_goals_season_by_season() -> None:
    """The level follows the goals of the source's own season, held back by its usual rate.

    Two seasons with the same goals, one with twice the xG of the other, as
    if the provider had changed its method: after scaling, the two levels
    are much closer, and each is exactly the documented formula.
    """
    matches = pd.DataFrame(
        [_match("2015-16", home_xg_understat=1.0, away_xg_understat=1.0)] * 300
        + [_match("2016-17", home_xg_understat=2.0, away_xg_understat=2.0)] * 300
    )

    home, _ = chances_in_goals(matches)

    # 600 goals a season, against 600 and 1,200 expected.
    assert home[0] == pytest.approx(1.0)
    assert home[-1] == pytest.approx(2.0 * (600 + LEVEL_EVIDENCE) / (1200 + LEVEL_EVIDENCE))


def test_a_few_matches_hardly_move_the_level_of_shots() -> None:
    """In August a shot on target is worth its usual rate, whatever the first scores."""
    matches = pd.DataFrame([_match(home_shots_on_target=5, away_shots_on_target=5)])
    matches["home_goals"] = 5

    home, _ = chances_in_goals(matches)

    assert home[0] == pytest.approx(5 * SHOTS_ON_TARGET.usual_rate, rel=0.15)


# --- The model ---------------------------------------------------------------------------


def test_a_share_of_zero_is_the_dixon_coles_model() -> None:
    """With no share for the chances, the expected goals and rho do not change at all."""
    matches = _league_with_chances()
    settings = {"window_days": 4000, "ridge": 3.0, "half_life_days": 365.0}

    pd.testing.assert_frame_equal(
        ExpectedGoalsModel(share=0.0, **settings).add_features(matches),  # type: ignore[arg-type]
        DixonColesModel(**settings).add_features(matches),  # type: ignore[arg-type]
    )


def test_without_chances_the_goals_are_used() -> None:
    """A table with no xG and no shots, as before 2005-06, gives the Dixon-Coles forecasts."""
    matches = synthetic_league(seasons=2)
    settings = {"window_days": 4000, "ridge": 3.0, "half_life_days": 365.0}

    pd.testing.assert_frame_equal(
        ExpectedGoalsModel(share=0.7, **settings).add_features(matches)[GOAL_COLUMNS],  # type: ignore[arg-type]
        DixonColesModel(**settings).add_features(matches)[GOAL_COLUMNS],  # type: ignore[arg-type]
    )


def test_better_information_gives_better_forecasts() -> None:
    """When xG is the true average of the goals, learning from it beats learning from goals."""
    matches = _league_with_chances()
    seasons = [Season(2012), Season(2013)]

    goals = walk_forward(matches, ExpectedGoalsModel(share=0.0), seasons)
    chances = walk_forward(matches, ExpectedGoalsModel(share=1.0), seasons)

    goals_rps = score_forecast(goals, matches["result"])["rps"].mean()
    chances_rps = score_forecast(chances, matches["result"])["rps"].mean()
    assert chances_rps < goals_rps


def test_expected_goals_features_do_not_look_ahead() -> None:
    """Nothing attached to a match changes when later matches, and their xG, are removed."""
    matches = _league_with_chances()
    model = ExpectedGoalsModel(share=0.5)
    full = model.add_features(matches)
    for cut in (5, 12, 57, 60, 130):
        pd.testing.assert_frame_equal(model.add_features(matches.iloc[:cut]), full.iloc[:cut])


def test_the_sources_can_be_restricted_to_shots() -> None:
    """The shots-only version ignores the xG, and says so in its name."""
    matches = _league_with_chances()
    model = ExpectedGoalsModel(share=1.0, sources=(SHOTS_ON_TARGET,))

    # The league has xG but no shots: without the xG only the goals are left.
    pd.testing.assert_frame_equal(
        model.add_features(matches), ExpectedGoalsModel(share=0.0).add_features(matches)
    )
    assert ExpectedGoalsModel().name == "expected-goals"
    assert model.name == "expected-goals (shots on target)"


@pytest.mark.parametrize("share", [-0.1, 1.1, float("nan")])
def test_a_share_outside_zero_and_one_is_refused(share: float) -> None:
    """The share is a proportion."""
    with pytest.raises(ValueError, match="share"):
        ExpectedGoalsModel(share=share)
