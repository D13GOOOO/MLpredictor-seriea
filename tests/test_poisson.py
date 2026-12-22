"""Tests for the Poisson goals model (``seriea.models.poisson``).

The first tests check the fitting of attack and defence strengths on
simulated matches, where the true strengths are known. The later ones check
the model as a whole: no look-ahead in its pre-match expected goals, the
treatment of promoted teams, and its forecasts in the backtest.
"""

import itertools

import numpy as np
import pandas as pd
import pytest

from seriea.evaluation.backtest import walk_forward
from seriea.evaluation.metrics import score_forecast
from seriea.models.baselines import UniformModel
from seriea.models.poisson import (
    GOAL_COLUMNS,
    PoissonModel,
    TeamStrengths,
    fit_poisson,
    over_forecast,
)
from seriea.seasons import Season
from tests.helpers import synthetic_league

TEAMS = ["Alpha", "Beta", "Gamma", "Delta"]
ATTACK = {"Alpha": 0.3, "Beta": 0.1, "Gamma": -0.1, "Delta": -0.3}
DEFENCE = {"Alpha": 0.2, "Beta": 0.0, "Gamma": 0.1, "Delta": -0.3}
HOME, INTERCEPT = 0.25, 0.1


def _true_means(home: str, away: str) -> tuple[float, float]:
    """Expected goals of both sides under the true strengths above."""
    home_mean = np.exp(INTERCEPT + HOME + ATTACK[home] - DEFENCE[away])
    away_mean = np.exp(INTERCEPT + ATTACK[away] - DEFENCE[home])
    return float(home_mean), float(away_mean)


def _simulated_matches(rounds: int, seed: int) -> pd.DataFrame:
    """Every pairing played ``rounds`` times at each ground, goals drawn from the true model."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(rounds):
        for home, away in itertools.permutations(TEAMS, 2):
            home_mean, away_mean = _true_means(home, away)
            rows.append(
                {
                    "home_team": home,
                    "away_team": away,
                    "home_goals": rng.poisson(home_mean),
                    "away_goals": rng.poisson(away_mean),
                }
            )
    return pd.DataFrame(rows)


def test_fit_recovers_the_true_expected_goals() -> None:
    """With plenty of matches, the fitted model expects (nearly) the true number of goals.

    18,000 simulated matches keep the sampling error of every pairing's
    expected goals at about 2%, well inside the 5% tolerance.
    """
    strengths = fit_poisson(_simulated_matches(rounds=1500, seed=1), ridge=0.01)

    for home, away in itertools.permutations(TEAMS, 2):
        fitted = strengths.expected_goals([home], [away])
        true_home, true_away = _true_means(home, away)
        assert fitted[0][0] == pytest.approx(true_home, rel=0.05)
        assert fitted[1][0] == pytest.approx(true_away, rel=0.05)
    assert strengths.home_advantage == pytest.approx(HOME, abs=0.03)


def test_strong_ridge_makes_every_team_average() -> None:
    """The ridge pulls strengths towards their prior; pulled hard enough, all teams look alike."""
    strengths = fit_poisson(_simulated_matches(rounds=5, seed=2), ridge=1e6)

    assert all(abs(value) < 1e-3 for value in strengths.attack.values())
    assert all(abs(value) < 1e-3 for value in strengths.defence.values())


def test_team_without_matches_gets_its_prior() -> None:
    """A promoted team with no matches yet is rated exactly as its prior says.

    This is how newcomers are handled: they start from the strength of the
    teams they replace, and their own matches take over as they are played.
    """
    matches = _simulated_matches(rounds=5, seed=3)

    strengths = fit_poisson(
        matches, teams=[*TEAMS, "Newcomer"], ridge=1.0, prior={"Newcomer": (-0.3, -0.2)}
    )

    assert strengths.attack["Newcomer"] == pytest.approx(-0.3, abs=1e-4)
    assert strengths.defence["Newcomer"] == pytest.approx(-0.2, abs=1e-4)


def test_more_matches_mean_less_pull_towards_the_prior() -> None:
    """The ridge matters less as evidence accumulates, as a prior should."""
    few = fit_poisson(_simulated_matches(rounds=2, seed=4), ridge=5.0)
    many = fit_poisson(_simulated_matches(rounds=200, seed=4), ridge=5.0)

    spread_few = max(few.attack.values()) - min(few.attack.values())
    spread_many = max(many.attack.values()) - min(many.attack.values())
    assert spread_few < spread_many
    assert spread_many == pytest.approx(ATTACK["Alpha"] - ATTACK["Delta"], abs=0.1)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [("home_goals", -1, "goals"), ("away_team", None, "team")],
)
def test_fit_rejects_bad_matches(column: str, value: int | None, message: str) -> None:
    """Negative goals or a missing team name cannot be fitted."""
    matches = _simulated_matches(rounds=1, seed=5).astype(object)
    matches.at[0, column] = value
    with pytest.raises(ValueError, match=message):
        fit_poisson(matches)


def test_a_warm_start_changes_the_speed_not_the_result() -> None:
    """Starting the search from an earlier fit reaches the same strengths.

    The model refits every week, and last week's strengths are an excellent
    starting point for this week's search; but the answer must not depend on
    where the search starts, only how fast it gets there. Teams missing from
    the earlier fit (here "Newcomer") simply start from their prior.
    """
    matches = _simulated_matches(rounds=10, seed=7)
    earlier = fit_poisson(matches.iloc[:60], ridge=2.0)

    cold = fit_poisson(matches, teams=[*TEAMS, "Newcomer"], ridge=2.0)
    warm = fit_poisson(matches, teams=[*TEAMS, "Newcomer"], ridge=2.0, start=earlier)

    for team in [*TEAMS, "Newcomer"]:
        assert warm.attack[team] == pytest.approx(cold.attack[team], abs=1e-4)
        assert warm.defence[team] == pytest.approx(cold.defence[team], abs=1e-4)
    assert warm.home_advantage == pytest.approx(cold.home_advantage, abs=1e-4)


def _strength_values(strengths: TeamStrengths) -> list[float]:
    """Every fitted number of a fit, in a fixed order, so two fits compare in one assertion."""
    values = [strengths.home_advantage, strengths.intercept]
    for team in TEAMS:
        values += [strengths.attack[team], strengths.defence[team]]
    return values


def test_weight_two_counts_a_match_twice() -> None:
    """A weight of 2 has the same effect as having the match twice; weights of 1 change nothing."""
    matches = _simulated_matches(rounds=5, seed=8)
    weights = np.where(np.arange(len(matches)) < 20, 2.0, 1.0)

    weighted = fit_poisson(matches, ridge=2.0, weights=weights)
    duplicated = fit_poisson(pd.concat([matches, matches.iloc[:20]]), ridge=2.0)
    plain = fit_poisson(matches, ridge=2.0)
    ones = fit_poisson(matches, ridge=2.0, weights=np.ones(len(matches)))

    assert _strength_values(weighted) == pytest.approx(_strength_values(duplicated), abs=1e-4)
    assert _strength_values(ones) == pytest.approx(_strength_values(plain), abs=1e-4)


def test_weight_zero_ignores_a_match() -> None:
    """A weight of 0 has the same effect as leaving the match out."""
    matches = _simulated_matches(rounds=5, seed=9)
    weights = np.where(np.arange(len(matches)) < 24, 0.0, 1.0)

    weighted = fit_poisson(matches, ridge=2.0, weights=weights)
    dropped = fit_poisson(matches.iloc[24:], ridge=2.0)

    assert _strength_values(weighted) == pytest.approx(_strength_values(dropped), abs=1e-4)


@pytest.mark.parametrize(
    "weights",
    [np.ones(5), np.full(12, -1.0), np.full(12, np.nan), np.zeros(12)],
)
def test_fit_rejects_bad_weights(weights: np.ndarray) -> None:
    """One finite, non-negative weight per match, not all of them zero."""
    with pytest.raises(ValueError, match="weight"):
        fit_poisson(_simulated_matches(rounds=1, seed=10), weights=weights)


def test_fit_rejects_a_meaningless_ridge() -> None:
    """The ridge must be a positive number: without it, strengths are not even defined."""
    with pytest.raises(ValueError, match="ridge"):
        fit_poisson(_simulated_matches(rounds=1, seed=6), ridge=0.0)


# --- The model ----------------------------------------------------------------------


def test_expected_goals_do_not_look_ahead() -> None:
    """The expected goals of a match must not change when later matches are removed.

    The same rule as for the Elo ratings (see ``test_models.py``): the history
    is cut short at several points, including just before and after the start
    of a season, and the matches still present must get exactly the same values.
    """
    matches = synthetic_league(seasons=3, teams=4)  # 12 matches per season
    full = PoissonModel().add_features(matches)
    for cut in (5, 12, 13, 20, 30):
        partial = PoissonModel().add_features(matches.iloc[:cut])
        pd.testing.assert_frame_equal(partial, full.iloc[:cut])


def test_only_the_very_first_week_has_no_expected_goals() -> None:
    """Before any match is played there is nothing to learn from; from the second week on there is.

    The made-up league starts on Friday 20 August 2010 with a match every
    three days, so its first week holds a single match: the next one is on
    Monday the 23rd, when a new week begins. Every later match has expected
    goals, including those of the rest of the first season, learned from the
    weeks before them.
    """
    matches = synthetic_league(seasons=2)
    table = PoissonModel().add_features(matches)

    first_week = table["date"] < pd.Timestamp("2010-08-23")
    assert first_week.sum() == 1
    assert table.loc[first_week, GOAL_COLUMNS].isna().all().all()
    assert (table.loc[~first_week, GOAL_COLUMNS] > 0).all().all()


def test_the_model_keeps_up_during_the_season() -> None:
    """A result changes the expectations of the following weeks, not of the earlier ones.

    The model is refitted every week on the matches played before it, so a
    surprising result in mid-season is taken into account straight away.
    """
    matches = synthetic_league(seasons=2)
    changed = matches.copy()
    middle = changed.index[changed["season"] == "2011-12"][15]
    changed.at[middle, "home_goals"] = 9
    changed.at[middle, "away_goals"] = 0
    changed.at[middle, "result"] = "H"

    before = PoissonModel().add_features(matches)[GOAL_COLUMNS]
    after = PoissonModel().add_features(changed)[GOAL_COLUMNS]

    week_later = changed["date"] >= changed.loc[middle, "date"] + pd.Timedelta(days=7)
    earlier = changed.index <= middle
    pd.testing.assert_frame_equal(before[earlier], after[earlier])
    assert not np.allclose(before[week_later], after[week_later])


def _promoted_team_first_home_goals(replaced: str) -> float:
    """Expected goals of a promoted team in its first home match.

    In a two-season made-up league, ``replaced`` is relegated after the first
    season and its place taken by "Newcomer", which has never played before.
    """
    matches = synthetic_league(seasons=2)
    second = matches["season"] == "2011-12"
    for side in ("home_team", "away_team"):
        matches.loc[second & (matches[side] == replaced), side] = "Newcomer"
    table = PoissonModel().add_features(matches)
    first_home = table[table["home_team"] == "Newcomer"].iloc[0]
    return float(first_home["home_goals_expected"])


def test_a_promoted_team_starts_from_the_team_it_replaces() -> None:
    """A newcomer replacing a weak team is expected to score less than one replacing a strong one.

    Team A is the weakest of the made-up league and team F the strongest.
    The newcomer has no matches at all, so only its prior, the strength of
    the relegated team, can make the difference.
    """
    assert _promoted_team_first_home_goals("Team A") < _promoted_team_first_home_goals("Team F")


def test_poisson_model_learns_that_strength_and_home_matter() -> None:
    """On the made-up league, the model beats the 1/3 baseline and favours strong home sides."""
    matches = synthetic_league(seasons=6, teams=8, seed=3)
    seasons = [Season(2014), Season(2015)]

    forecast = walk_forward(matches, PoissonModel(), seasons)
    uniform = walk_forward(matches, UniformModel(), seasons)
    model_rps = score_forecast(forecast, matches["result"])["rps"].mean()
    uniform_rps = score_forecast(uniform, matches["result"])["rps"].mean()
    assert model_rps < uniform_rps - 0.02

    test = matches.loc[forecast.index]
    strong_at_home = forecast[(test["home_team"] == "Team H") & (test["away_team"] == "Team A")]
    weak_at_home = forecast[(test["home_team"] == "Team A") & (test["away_team"] == "Team H")]
    assert (strong_at_home["p_home"] > 0.6).all()
    assert (weak_at_home["p_home"] < strong_at_home["p_home"].min()).all()


def test_poisson_model_refuses_meaningless_settings() -> None:
    """A wrong setting is caught when the model is created."""
    with pytest.raises(ValueError, match="ridge"):
        PoissonModel(ridge=0)
    with pytest.raises(ValueError, match="window"):
        PoissonModel(window_days=0)


def test_over_forecast_follows_the_expected_goals() -> None:
    """The chance of more than 2.5 goals grows with the goals expected; none without them."""
    table = pd.DataFrame(
        {"home_goals_expected": [1.0, 2.0, np.nan], "away_goals_expected": [1.0, 1.5, np.nan]}
    )

    over = over_forecast(table)

    assert over.iloc[0] == pytest.approx(1 - 5 * np.exp(-2), abs=1e-6)  # 2 goals expected in all
    assert over.iloc[1] > over.iloc[0]
    assert np.isnan(over.iloc[2])


def _home_edge_in_last_season(model: PoissonModel, matches: pd.DataFrame) -> float:
    """The average home advantage the model applies in the last season, on the log scale.

    For every match, log(home goals expected / away goals expected) is the
    home advantage plus the strength difference of the two teams; averaged
    over a whole season, in which every pairing is played both ways, the
    strength differences cancel out and the home advantage is what remains.
    """
    table = model.add_features(matches)
    last = table[table["season"] == table["season"].iloc[-1]]
    return float(np.log(last["home_goals_expected"] / last["away_goals_expected"]).mean())


def test_decay_follows_a_fading_home_advantage() -> None:
    """With old matches fading, the model notices that the home advantage has gone.

    The same scenario as for the Elo model in phase 4: a large home advantage
    for six seasons, none in the last two. With a window long enough to see
    all eight seasons, the model without decay keeps much of the old
    advantage; with a short half-life, it drops most of it.
    """
    matches = synthetic_league(seasons=8, teams=8, seed=5, home_advantage=[0.6] * 6 + [0.0] * 2)

    equal = _home_edge_in_last_season(PoissonModel(window_days=4000), matches)
    decayed = _home_edge_in_last_season(PoissonModel(window_days=4000, half_life_days=120), matches)

    assert equal > 0.3
    assert decayed < equal - 0.15


def test_a_very_long_half_life_changes_nothing() -> None:
    """A half-life of centuries weighs every match the same, like no decay at all."""
    matches = synthetic_league(seasons=2)

    plain = PoissonModel().add_features(matches)[GOAL_COLUMNS]
    long_memory = PoissonModel(half_life_days=1e7).add_features(matches)[GOAL_COLUMNS]

    pd.testing.assert_frame_equal(plain, long_memory, atol=1e-4)


def test_poisson_model_refuses_a_meaningless_half_life() -> None:
    """The half-life is checked when the model is created, like the other settings."""
    with pytest.raises(ValueError, match="half-life"):
        PoissonModel(half_life_days=-1)


# --- Covariates ------------------------------------------------------------------------


def _simulated_with_covariate(
    rounds: int, seed: int, own: float, opponent: float
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Matches whose goals also depend on one known covariate per side.

    Each side has a value x (think of how rested it is). A side's expected
    goals are multiplied by exp(own * its own x + opponent * the other side's
    x), on top of the strengths of the module's true model.
    """
    rng = np.random.default_rng(seed)
    rows, home_x, away_x = [], [], []
    for _ in range(rounds):
        for home, away in itertools.permutations(TEAMS, 2):
            x_home, x_away = rng.normal(), rng.normal()
            home_mean, away_mean = _true_means(home, away)
            home_mean *= np.exp(own * x_home + opponent * x_away)
            away_mean *= np.exp(own * x_away + opponent * x_home)
            rows.append(
                {
                    "home_team": home,
                    "away_team": away,
                    "home_goals": rng.poisson(home_mean),
                    "away_goals": rng.poisson(away_mean),
                }
            )
            home_x.append([x_home])
            away_x.append([x_away])
    return pd.DataFrame(rows), np.array(home_x), np.array(away_x)


def test_covariate_effects_are_recovered() -> None:
    """A covariate's effect on the side's own goals and on its opponent's are both learned."""
    matches, home_x, away_x = _simulated_with_covariate(400, seed=12, own=0.2, opponent=-0.1)

    strengths = fit_poisson(matches, ridge=0.01, covariates=(home_x, away_x))

    assert strengths.own_effects[0] == pytest.approx(0.2, abs=0.03)
    assert strengths.opponent_effects[0] == pytest.approx(-0.1, abs=0.03)
    assert strengths.home_advantage == pytest.approx(HOME, abs=0.03)


def test_covariates_of_zero_change_nothing() -> None:
    """A covariate that is always 0 carries no information: the fit is the plain one."""
    matches = _simulated_matches(rounds=5, seed=13)
    zeros = np.zeros((len(matches), 2))

    plain = fit_poisson(matches, ridge=2.0)
    with_zeros = fit_poisson(matches, ridge=2.0, covariates=(zeros, zeros))

    assert _strength_values(with_zeros) == pytest.approx(_strength_values(plain), abs=1e-4)
    assert with_zeros.own_effects == pytest.approx((0.0, 0.0), abs=1e-6)


def test_expected_goals_apply_the_covariate_effects() -> None:
    """Expected goals add own x times the own effect, and the opponent's x times the other."""
    strengths = TeamStrengths(
        attack={"A": 0.0, "B": 0.0},
        defence={"A": 0.0, "B": 0.0},
        home_advantage=0.0,
        intercept=0.0,
        own_effects=(0.5,),
        opponent_effects=(-0.25,),
    )

    home, away = strengths.expected_goals(
        ["A"], ["B"], home_covariates=np.array([[1.0]]), away_covariates=np.array([[2.0]])
    )

    assert home[0] == pytest.approx(np.exp(0.5 * 1.0 - 0.25 * 2.0))
    assert away[0] == pytest.approx(np.exp(0.5 * 2.0 - 0.25 * 1.0))


@pytest.mark.parametrize(
    "covariates",
    [
        (np.zeros((11, 1)), np.zeros((12, 1))),  # one row short
        (np.zeros((12, 1)), np.zeros((12, 2))),  # different number of columns
        (np.full((12, 1), np.nan), np.zeros((12, 1))),  # missing values
    ],
)
def test_covariates_must_line_up(covariates: tuple[np.ndarray, np.ndarray]) -> None:
    """One finite value per match and per covariate, the same covariates for both sides."""
    with pytest.raises(ValueError, match="covariate"):
        fit_poisson(_simulated_matches(rounds=1, seed=14), covariates=covariates)


def test_the_fit_is_exact_wherever_the_search_starts() -> None:
    """Every derivative is zero at the fitted strengths, and the start changes nothing.

    The most likely strengths are unique, so a search that stops at slightly
    different places has stopped too early. The heavy weights imitate the
    past-odds model, whose evidence counts hundreds of matches.
    """
    matches = synthetic_league(seasons=3, teams=8)
    weights = 300.0 * 0.5 ** (np.arange(len(matches))[::-1] / 20.0) + 0.01
    other = fit_poisson(synthetic_league(seasons=1, teams=8, seed=9), ridge=1.0)

    fits = [fit_poisson(matches, ridge=1.0, weights=weights, start=s) for s in (None, other)]
    for fit in fits:
        home, away = fit.expected_goals(
            matches["home_team"].tolist(), matches["away_team"].tolist()
        )
        home_gap = weights * (home - matches["home_goals"].to_numpy(dtype=float))
        away_gap = weights * (away - matches["away_goals"].to_numpy(dtype=float))
        assert home_gap.sum() == pytest.approx(0.0, abs=1e-6)
        assert away_gap.sum() == pytest.approx(0.0, abs=1e-6)
        for team, attack in fit.attack.items():
            slope = (
                home_gap[(matches["home_team"] == team).to_numpy()].sum()
                + away_gap[(matches["away_team"] == team).to_numpy()].sum()
                + attack
            )
            assert slope == pytest.approx(0.0, abs=1e-6)
    assert list(fits[0].attack.values()) == pytest.approx(list(fits[1].attack.values()), abs=1e-9)
