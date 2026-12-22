"""Tests for the forecasting models (``seriea.models``).

Most tests use the made-up league of ``tests/helpers.py``, where the true
strength of every team is known, so we can check that the models learn what
they should: strong teams win more often, and the home side has an edge.
"""

import numpy as np
import pandas as pd
import pytest

from seriea.evaluation.backtest import walk_forward
from seriea.evaluation.metrics import score_forecast
from seriea.models.baselines import FrequencyModel, UniformModel
from seriea.models.bookmakers import (
    BookmakerModel,
    implied_over_probability,
    implied_probabilities,
    margin,
    odds_columns,
)
from seriea.models.elo import EloModel
from seriea.models.ordered_logit import OrderedLogit, fit_ordered_logit
from seriea.ratings.elo import compute_elo
from seriea.seasons import Season
from tests.helpers import synthetic_league

# --- Bookmakers ----------------------------------------------------------------


def test_implied_probabilities_remove_the_margin() -> None:
    """The worked example of the module description: 2.50 / 3.40 / 3.00."""
    odds = pd.DataFrame([[2.50, 3.40, 3.00]])
    assert implied_probabilities(odds)[0] == pytest.approx([0.3893, 0.2863, 0.3244], abs=1e-4)
    assert margin(odds)[0] == pytest.approx(0.0275, abs=1e-4)


def test_the_power_method_takes_more_margin_from_the_long_shots() -> None:
    """One power per match makes the probabilities add up to 1, and favours the favourite.

    Bookmakers load more of their margin on unlikely outcomes, so removing it
    in proportion leaves long shots too likely.
    """
    odds = pd.DataFrame({"home": [1.25, 2.5], "draw": [6.0, 3.2], "away": [11.0, 2.9]})
    proportional = implied_probabilities(odds)
    power = implied_probabilities(odds, margin="power")

    assert power.sum(axis=1) == pytest.approx([1.0, 1.0])
    assert power[0, 0] > proportional[0, 0]
    assert power[0, 2] < proportional[0, 2]
    # The same power for the three outcomes of a match.
    powers = np.log(power) / np.log(1.0 / odds.to_numpy())
    assert np.ptp(powers, axis=1) == pytest.approx([0.0, 0.0], abs=1e-9)


def test_the_power_method_leaves_unusable_odds_empty_and_knows_its_name() -> None:
    """Missing prices stay missing, and an unknown method is refused."""
    odds = pd.DataFrame({"home": [np.nan, 2.0], "draw": [3.0, 3.5], "away": [3.0, 4.0]})
    assert np.isnan(implied_probabilities(odds, margin="power")[0]).all()
    with pytest.raises(ValueError, match="margin"):
        implied_probabilities(odds, margin="shin")


def test_the_bookmakers_model_removes_the_margin_with_a_power() -> None:
    """The benchmark uses the better method; the other stays available."""
    matches = synthetic_league(seasons=2)
    odds = matches[["odds_avg_home", "odds_avg_draw", "odds_avg_away"]]
    for model, margin in (
        (BookmakerModel(), "power"),
        (BookmakerModel(margin="proportional"), "proportional"),
    ):
        assert model.predict(matches).to_numpy() == pytest.approx(
            implied_probabilities(odds, margin=margin)
        )


def test_unusable_odds_give_no_forecast() -> None:
    """A missing price, or one of 1 or less, leaves the row empty rather than guessing."""
    odds = pd.DataFrame([[2.0, np.nan, 3.0], [1.0, 5.0, 9.0]])
    assert np.isnan(implied_probabilities(odds)).all()


def test_bookmaker_model_and_unknown_odds() -> None:
    """The model reads the chosen set of odds; an unknown set is refused up front."""
    matches = synthetic_league(seasons=2)
    forecast = walk_forward(matches, BookmakerModel("avg"), [Season(2011)])
    assert forecast.notna().all().all()
    assert odds_columns("pinnacle_close")[0] == "odds_pinnacle_close_home"
    with pytest.raises(ValueError, match="Unknown odds"):
        BookmakerModel("nonexistent")


def test_implied_over_probability_removes_the_margin() -> None:
    """Over/under odds of 1.80 and 2.10 mean 53.8% for more than 2.5 goals, once the margin is gone.

    1/1.80 + 1/2.10 = 1.032: a 3.2% margin, spread over both sides.
    Missing odds give no probability, and unknown odds are refused.
    """
    matches = pd.DataFrame(
        {"odds_avg_over_2_5": [1.80, np.nan], "odds_avg_under_2_5": [2.10, 1.90]}
    )

    over = implied_over_probability(matches, "avg")

    assert over.iloc[0] == pytest.approx((1 / 1.80) / (1 / 1.80 + 1 / 2.10))
    assert np.isnan(over.iloc[1])
    with pytest.raises(ValueError, match="over/under odds"):
        implied_over_probability(matches, "pinnacle")


# --- Baselines -----------------------------------------------------------------


def test_uniform_and_frequency_baselines() -> None:
    """Uniform gives 1/3; frequencies reproduce the result shares of the training seasons."""
    matches = synthetic_league(seasons=3)
    uniform = walk_forward(matches, UniformModel(), [Season(2012)])
    assert uniform.to_numpy() == pytest.approx(1 / 3)

    model = FrequencyModel(seasons=1)
    forecast = walk_forward(matches, model, [Season(2012)])
    shares = matches.loc[matches["season"] == "2011-12", "result"].value_counts(normalize=True)
    assert forecast.iloc[0].tolist() == pytest.approx([shares["H"], shares["D"], shares["A"]])


# --- Ordered logit ---------------------------------------------------------------


def test_ordered_logit_probabilities_follow_the_gap() -> None:
    """Probabilities add up to 1, and a larger gap means more home wins and fewer away wins."""
    model = OrderedLogit(slope=1.0, lower_cut=-0.5, upper_cut=0.5)
    probabilities = model.probabilities(np.array([-2.0, 0.0, 2.0]))
    assert probabilities.sum(axis=1) == pytest.approx(1.0)
    assert np.all(np.diff(probabilities[:, 0]) > 0)
    assert np.all(np.diff(probabilities[:, 2]) < 0)


def test_ordered_logit_fit_recovers_known_parameters() -> None:
    """Outcomes simulated from a known model are fitted back to (nearly) the same numbers."""
    truth = OrderedLogit(slope=0.8, lower_cut=-0.6, upper_cut=0.3)
    rng = np.random.default_rng(1)
    gap = rng.normal(size=20_000)
    probabilities = truth.probabilities(gap)
    outcomes = np.array([rng.choice(3, p=row) for row in probabilities])

    fitted = fit_ordered_logit(gap, outcomes)

    assert fitted.slope == pytest.approx(truth.slope, abs=0.05)
    assert fitted.lower_cut == pytest.approx(truth.lower_cut, abs=0.05)
    assert fitted.upper_cut == pytest.approx(truth.upper_cut, abs=0.05)


def _simulated_matches(count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Gaps and outcomes drawn from a known ordered logit, for the weighting tests."""
    truth = OrderedLogit(slope=0.8, lower_cut=-0.6, upper_cut=0.3)
    rng = np.random.default_rng(seed)
    gap = rng.normal(size=count)
    outcomes = np.array([rng.choice(3, p=row) for row in truth.probabilities(gap)])
    return gap, outcomes


def _parameters(model: OrderedLogit) -> list[float]:
    """The three fitted numbers as a list, so two fits can be compared in one assertion."""
    return [model.slope, model.lower_cut, model.upper_cut]


def test_ordered_logit_equal_weights_change_nothing() -> None:
    """Giving every match the same weight, whatever it is, is the same as no weights at all."""
    gap, outcomes = _simulated_matches(500, seed=2)

    unweighted = fit_ordered_logit(gap, outcomes)
    weighted = fit_ordered_logit(gap, outcomes, weights=np.full(len(gap), 3.0))

    assert _parameters(weighted) == pytest.approx(_parameters(unweighted), abs=1e-4)


def test_ordered_logit_weight_two_counts_a_match_twice() -> None:
    """A weight of 2 has the same effect as having the match twice in the data."""
    gap, outcomes = _simulated_matches(400, seed=3)
    weights = np.where(np.arange(len(gap)) < 100, 2.0, 1.0)  # the first 100 count double

    weighted = fit_ordered_logit(gap, outcomes, weights=weights)
    duplicated = fit_ordered_logit(
        np.concatenate([gap, gap[:100]]), np.concatenate([outcomes, outcomes[:100]])
    )

    assert _parameters(weighted) == pytest.approx(_parameters(duplicated), abs=1e-4)


def test_ordered_logit_weight_zero_ignores_a_match() -> None:
    """A weight of 0 has the same effect as leaving the match out."""
    gap, outcomes = _simulated_matches(400, seed=4)
    weights = np.where(np.arange(len(gap)) < 150, 0.0, 1.0)  # the first 150 do not count

    weighted = fit_ordered_logit(gap, outcomes, weights=weights)
    dropped = fit_ordered_logit(gap[150:], outcomes[150:])

    assert _parameters(weighted) == pytest.approx(_parameters(dropped), abs=1e-4)


@pytest.mark.parametrize(
    "weights",
    [
        np.array([1.0, 1.0]),  # one weight short
        np.array([1.0, -1.0, 1.0]),  # negative
        np.array([1.0, np.nan, 1.0]),  # missing
        np.zeros(3),  # nothing left to learn from
    ],
)
def test_ordered_logit_rejects_bad_weights(weights: np.ndarray) -> None:
    """Weights must line up with the matches, be finite and non-negative, and not all zero."""
    with pytest.raises(ValueError, match="weight"):
        fit_ordered_logit(np.array([-1.0, 0.0, 1.0]), np.array([2, 1, 0]), weights=weights)


def test_ordered_logit_rejects_bad_input() -> None:
    """No data, mismatched lengths or missing gaps cannot be fitted."""
    with pytest.raises(ValueError, match="non-zero"):
        fit_ordered_logit(np.array([]), np.array([]))
    with pytest.raises(ValueError, match="finite"):
        fit_ordered_logit(np.array([np.nan, 1.0]), np.array([0, 1]))


# --- Elo model -------------------------------------------------------------------


def test_elo_features_do_not_look_ahead() -> None:
    """The Elo columns of a match must not change when later matches are removed.

    This is the rule every ``add_features`` must follow. We compute the ratings
    on the whole league, then on the league cut short at several points
    (including just before and just after the start of a season), and check
    that the matches still present got exactly the same values.

    One piece of knowledge is legitimately used in advance: which teams take
    part in a season, which is public before it starts (the ratings need it to
    hand promoted teams their starting rating). The made-up league keeps the
    same teams every season, so here every cut is fair.
    """
    matches = synthetic_league(seasons=3, teams=4)  # 12 matches per season
    full = EloModel().add_features(matches)
    for cut in (5, 12, 13, 20, 30):
        partial = EloModel().add_features(matches.iloc[:cut])
        pd.testing.assert_frame_equal(partial, full.iloc[:cut])


def test_elo_model_learns_that_strength_and_home_matter() -> None:
    """On the made-up league, Elo clearly beats the 1/3 baseline and favours strong home sides."""
    matches = synthetic_league(seasons=6, teams=8, seed=3)
    seasons = [Season(2014), Season(2015)]

    elo = walk_forward(matches, EloModel(), seasons)
    uniform = walk_forward(matches, UniformModel(), seasons)
    elo_rps = score_forecast(elo, matches["result"])["rps"].mean()
    uniform_rps = score_forecast(uniform, matches["result"])["rps"].mean()
    assert elo_rps < uniform_rps - 0.02

    # Team H is the strongest of the eight, team A the weakest.
    test = matches.loc[elo.index]
    strong_at_home = elo[(test["home_team"] == "Team H") & (test["away_team"] == "Team A")]
    weak_at_home = elo[(test["home_team"] == "Team A") & (test["away_team"] == "Team H")]
    assert (strong_at_home["p_home"] > 0.6).all()
    assert (weak_at_home["p_home"] < strong_at_home["p_home"].min()).all()


def _home_edge_between_equals(model: EloModel, train: pd.DataFrame) -> float:
    """Fit ``model``, then return P(home win) - P(away win) for two equally rated teams.

    With no home advantage this edge is zero: between equals, either side is
    as likely to win. The larger it is, the more the model favours the home side.
    """
    model.fit(model.add_features(train))
    assert model.conversion is not None
    home, _, away = model.conversion.probabilities(np.array([0.0]))[0]
    return float(home - away)


def test_elo_model_with_decay_follows_a_fading_home_advantage() -> None:
    """When the home advantage disappears, a decaying model notices; an equal-weight one lags.

    The made-up league has a large home advantage for six seasons and none in
    the last two, like a sharper version of what happened in Serie A. Fitted
    on all eight seasons with equal weights, the model still gives home sides
    a large edge. With a short half-life, the last two seasons dominate the
    fit and the edge shrinks a lot. (The exact numbers depend on the random
    league; the drop of at least 0.1 held for every seed we tried.)
    """
    matches = synthetic_league(seasons=8, teams=10, home_advantage=[0.6] * 6 + [0.0] * 2)

    equal = _home_edge_between_equals(EloModel(seasons=None), matches)
    decayed = _home_edge_between_equals(EloModel(seasons=None, half_life_days=120), matches)

    assert equal > 0.2
    assert decayed < equal - 0.1


def test_elo_model_with_a_very_long_half_life_is_the_plain_model() -> None:
    """A half-life of centuries weighs every match the same: nothing changes."""
    matches = synthetic_league(seasons=4, seed=6)

    plain = _home_edge_between_equals(EloModel(half_life_days=None), matches)
    long_memory = _home_edge_between_equals(EloModel(half_life_days=100_000), matches)

    assert long_memory == pytest.approx(plain, abs=1e-3)


def test_elo_model_refuses_a_meaningless_half_life() -> None:
    """A wrong setting is caught when the model is created, not halfway through a backtest."""
    with pytest.raises(ValueError, match="half-life"):
        EloModel(half_life_days=0)


def test_elo_model_must_be_fitted_first() -> None:
    """Forecasting before learning the conversion is a programming error."""
    matches = synthetic_league(seasons=1)
    with pytest.raises(RuntimeError, match="before fit"):
        EloModel().predict(matches.join(compute_elo(matches)))
