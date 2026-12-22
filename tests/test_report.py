"""Tests for the comparison tables (``seriea.evaluation.report``) and the Elo tuning."""

import math

import numpy as np
import pandas as pd
import pytest

from seriea.evaluation.backtest import walk_forward
from seriea.evaluation.report import (
    common_matches,
    compare_models,
    compare_over_under,
    scores_by_season,
)
from seriea.evaluation.tuning import (
    choose_season_by_season,
    expected_goals_scores,
    goals_defaults,
    rank_of_defaults,
    tune_elo,
    tune_expected_goals,
    tune_poisson,
)
from seriea.forecasts import make_forecast
from seriea.models.baselines import UniformModel
from seriea.models.bookmakers import BookmakerModel
from seriea.models.dixon_coles import DixonColesModel
from seriea.seasons import Season
from tests.helpers import synthetic_league


def test_models_are_compared_on_common_matches_only() -> None:
    """A model with gaps forces the others to be scored on the same reduced set of matches.

    The "lucky" model forecasts only the first match, which it gets right with
    certainty; if it were scored on its own matches only it would look
    perfect. Here both models are scored on that one match.
    """
    index = pd.RangeIndex(3)
    matches = pd.DataFrame({"result": ["H", "D", "A"], "season": ["2020-21"] * 3})
    lucky = make_forecast(index, np.array([[1.0, 0.0, 0.0], [np.nan] * 3, [np.nan] * 3]))
    uniform = make_forecast(index, np.full((3, 3), 1 / 3))
    forecasts = {"lucky": lucky, "uniform": uniform}

    assert list(common_matches(forecasts)) == [0]
    table = compare_models(forecasts, matches, reference="uniform")
    assert table["matches"].tolist() == [1, 1]
    assert table.index[0] == "lucky"
    assert table.loc["uniform", "rps_vs_reference"] == 0
    with pytest.raises(ValueError, match="reference"):
        compare_models(forecasts, matches, reference="missing")


def test_scores_by_season() -> None:
    """One row per season, one column per model, plus the number of matches."""
    matches = synthetic_league(seasons=3)
    seasons = [Season(2011), Season(2012)]
    forecasts = {
        "uniform": walk_forward(matches, UniformModel(), seasons),
        "bookmakers": walk_forward(matches, BookmakerModel(), seasons),
    }
    table = scores_by_season(forecasts, matches)
    assert list(table.index) == ["2011-12", "2012-13"]
    assert list(table.columns) == ["matches", "uniform", "bookmakers"]
    assert (table["matches"] == 30).all()
    # The bookmakers of the made-up league know the true probabilities.
    assert (table["bookmakers"] < table["uniform"]).all()


def test_tune_elo_ranks_every_combination() -> None:
    """Every combination of the grid gets a row, best first; unknown settings are refused."""
    matches = synthetic_league(seasons=3)
    grid = {"k_factor": (10.0, 30.0), "carry_over": (0.5, 1.0)}
    table = tune_elo(matches, [Season(2012)], grid)
    assert len(table) == 4
    assert list(table.index) == [1, 2, 3, 4]
    assert table["rps"].is_monotonic_increasing
    with pytest.raises(ValueError, match="Unknown Elo settings"):
        tune_elo(matches, [Season(2012)], {"speed": (1.0,)})


def test_tune_elo_also_tunes_the_model_options() -> None:
    """The training window and the half-life can be tuned like the Elo settings.

    An infinite half-life is how the grid spells "no decay".
    """
    matches = synthetic_league(seasons=3)
    grid = {"seasons": (1, 2), "half_life_days": (math.inf, 180.0)}

    table = tune_elo(matches, [Season(2012)], grid)

    assert len(table) == 4
    assert set(table.columns) == {"seasons", "half_life_days", "rps", "log_loss"}
    assert table["rps"].nunique() > 1  # the options really reach the model


def test_rank_of_defaults_finds_the_settings_in_use() -> None:
    """The rank of the settings in use is found when the grid has them, and is None otherwise.

    A half-life of ``None`` (no decay, as the model spells it) and an infinite
    one (as the grid spells it) must be recognised as the same thing.
    """
    matches = synthetic_league(seasons=3)
    table = tune_elo(
        matches, [Season(2012)], {"k_factor": (15.0, 30.0), "half_life_days": (math.inf, 90.0)}
    )

    rank = rank_of_defaults(table, {"k_factor": 30.0, "half_life_days": None})
    assert rank is not None
    assert table.loc[rank, "k_factor"] == 30.0
    assert table.loc[rank, "half_life_days"] == math.inf

    assert rank_of_defaults(table, {"k_factor": 20.0, "half_life_days": None}) is None


def test_tune_poisson_ranks_every_combination() -> None:
    """The Poisson model's window and ridge are tuned the same way; unknown settings are refused."""
    matches = synthetic_league(seasons=3)
    grid = {"window_days": (200, 400), "ridge": (1.0, 10.0)}

    table = tune_poisson(matches, [Season(2012)], grid)

    assert len(table) == 4
    assert set(table.columns) == {"window_days", "ridge", "rps", "log_loss"}
    assert table["rps"].is_monotonic_increasing
    assert rank_of_defaults(table, {"window_days": 400, "ridge": 10.0}) is not None
    with pytest.raises(ValueError, match="Unknown Poisson settings"):
        tune_poisson(matches, [Season(2012)], {"k_factor": (20.0,)})  # an Elo setting


def test_tune_expected_goals_also_tunes_the_share() -> None:
    """The expected goals model adds the share of the chances to the goals models' settings.

    The made-up league gets shots on target that simply repeat the goals, so
    the search has chances to mix in.
    """
    matches = synthetic_league(seasons=3)
    matches["home_shots_on_target"] = matches["home_goals"]
    matches["away_shots_on_target"] = matches["away_goals"]
    grid = {"share": (0.0, 0.5), "ridge": (1.0, 10.0)}

    table = tune_expected_goals(matches, [Season(2012)], grid)

    assert len(table) == 4
    assert set(table.columns) == {"share", "ridge", "rps", "log_loss"}
    assert table["rps"].nunique() == 4  # every setting reaches the model
    with pytest.raises(ValueError, match="Unknown expected goals settings"):
        tune_expected_goals(matches, [Season(2012)], {"k_factor": (20.0,)})
    with pytest.raises(ValueError, match="Unknown Poisson settings"):
        tune_poisson(matches, [Season(2012)], {"share": (0.5,)})  # no share in that model


def test_settings_are_chosen_on_earlier_seasons_only() -> None:
    """Each season uses the setting that was best before it, never the best on itself.

    "a" is better in the first two seasons, "b" much better in the third.
    Whoever looked at the third season would pick "b" for it; the honest
    choice is still "a", and "b" only takes over in the fourth.
    """
    seasons = pd.Series(["2015-16", "2016-17", "2017-18", "2018-19"]).repeat(2)
    seasons.index = pd.RangeIndex(8)
    scores = pd.DataFrame(
        {"a": [0.1, 0.1, 0.1, 0.1, 0.9, 0.9, 0.5, 0.5], "b": [0.2] * 4 + [0.1] * 2 + [0.3] * 2}
    )

    chosen, rps = choose_season_by_season(scores, seasons, first=Season(2017))

    assert chosen.to_dict() == {"2017-18": "a", "2018-19": "b"}
    assert rps.to_dict() == {4: 0.9, 5: 0.9, 6: 0.3, 7: 0.3}


def test_the_choice_does_not_look_ahead() -> None:
    """Changing the scores of a season changes the choices after it, not its own or earlier ones."""
    rng = np.random.default_rng(1)
    labels = [f"20{year}-{year + 1}" for year in range(15, 21)]
    seasons = pd.Series(np.repeat(labels, 10))
    scores = pd.DataFrame(rng.random((60, 5)))
    before, _ = choose_season_by_season(scores, seasons, first=Season(2017))
    scores.loc[seasons == "2018-19", 0] = -100.0  # setting 0 becomes unbeatable there

    after, _ = choose_season_by_season(scores, seasons, first=Season(2017))

    assert after.loc[:"2018-19"].equals(before.loc[:"2018-19"])
    assert (after.loc["2019-20":] == 0).all()


def test_a_choice_needs_earlier_seasons() -> None:
    """The first season scored has nothing before it to choose from."""
    seasons = pd.Series(["2015-16", "2016-17"])
    with pytest.raises(ValueError, match="No scores before 2015-16"):
        choose_season_by_season(pd.DataFrame({"a": [0.1, 0.2]}), seasons, first=Season(2015))


def test_expected_goals_scores_keep_every_match_and_setting() -> None:
    """One column per combination, named by its settings, and one row per match."""
    matches = synthetic_league(seasons=3)
    grid = {"share": (0.0, 1.0), "half_life_days": (365.0,), "ridge": (1.0, 3.0)}

    scores = expected_goals_scores(matches, [Season(2011), Season(2012)], grid)

    assert scores.columns.names == ["share", "half_life_days", "ridge"]
    assert scores.shape == (60, 4)
    assert scores.notna().all().all()


def test_over_under_forecasts_are_compared_on_common_matches() -> None:
    """Over/under forecasts are scored on the matches every model has, best first.

    The "sharp" model knows which matches had more than 2.5 goals, the
    "coin" says 50% every time; the "partial" one has no opinion on the first
    match, which is therefore left out for everybody.
    """
    matches = synthetic_league(seasons=1)
    over = (matches["home_goals"] + matches["away_goals"]) > 2.5
    probabilities = {
        "sharp": over.map({True: 0.9, False: 0.1}).astype(float),
        "coin": pd.Series(0.5, index=matches.index),
        "partial": pd.Series(0.5, index=matches.index).mask(matches.index == 0),
    }

    table = compare_over_under(probabilities, matches)

    assert list(table.index) == ["sharp", "coin", "partial"]
    assert (table["matches"] == len(matches) - 1).all()
    assert table.loc["coin", "log_loss"] == pytest.approx(math.log(2))


def test_tune_poisson_also_tunes_the_half_life_and_the_dixon_coles_model() -> None:
    """The goals models share their settings, half-life included, and the same search.

    "No decay" is written as an infinite half-life in the grid, and found as
    the default of a model whose half-life is ``None``.
    """
    matches = synthetic_league(seasons=3)
    grid = {"window_days": (730,), "half_life_days": (180.0, math.inf)}

    table = tune_poisson(matches, [Season(2012)], grid, model=DixonColesModel)

    assert len(table) == 2
    assert set(table.columns) == {"window_days", "half_life_days", "rps", "log_loss"}
    assert set(goals_defaults(DixonColesModel)) == {"window_days", "ridge", "half_life_days"}
    rank = rank_of_defaults(table, {"window_days": 730, "half_life_days": None})
    assert rank is not None
    assert table.loc[rank, "half_life_days"] == math.inf
