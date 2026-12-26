"""Tests for the simulation of the season (``seriea.simulation``)."""

import numpy as np
import pandas as pd
import pytest

from seriea.models.dixon_coles import RHO_COLUMN
from seriea.models.past_odds import PastOddsModel
from seriea.models.poisson import GOAL_COLUMNS, TeamStrengths
from seriea.models.scores import dixon_coles_correction, result_probabilities, score_probabilities
from seriea.simulation.backtest import backtest_simulation, crps, simulation_report
from seriea.simulation.season import draw_scores, simulate, simulate_rest, strengths_today
from tests.helpers import synthetic_league

TEAMS = ["Ada", "Bea", "Cleo", "Dina", "Eva", "Fia"]
STRENGTHS = TeamStrengths(
    attack=dict(zip(TEAMS, np.linspace(0.4, -0.4, 6), strict=True)),
    defence=dict(zip(TEAMS, np.linspace(0.4, -0.4, 6), strict=True)),
    home_advantage=0.25,
    intercept=0.1,
)
START = pd.Timestamp("2027-01-04")  # a Monday


def _calendar() -> pd.DataFrame:
    """A double round robin of the six teams, a match a day."""
    pairs = [(home, away) for home in TEAMS for away in TEAMS if home != away]
    table = pd.DataFrame(pairs, columns=["home_team", "away_team"])
    table["date"] = [START + pd.Timedelta(days=number) for number in range(len(table))]
    return table


def _nothing_played() -> pd.DataFrame:
    return pd.DataFrame(columns=["home_team", "away_team", "home_goals", "away_goals"])


def test_the_scores_drawn_follow_the_model() -> None:
    """A hundred thousand draws reproduce the Dixon-Coles probabilities, low scores included."""
    home, away, rho = np.full(100_000, 1.4), np.full(100_000, 1.1), -0.12
    home_goals, away_goals = draw_scores(home, away, rho, np.random.default_rng(0))

    one = np.array([1.4]), np.array([1.1])
    expected = dixon_coles_correction(score_probabilities(*one), *one, rho)[0]
    for score in ((0, 0), (0, 1), (1, 0), (1, 1), (2, 1), (0, 3)):
        found = ((home_goals == score[0]) & (away_goals == score[1])).mean()
        assert found == pytest.approx(expected[score], abs=0.005)


def test_a_season_already_over_has_only_one_ending() -> None:
    """With nothing left to play every probability is 0 or 1."""
    played = _calendar().assign(home_goals=0, away_goals=0)
    strength = {team: number for number, team in enumerate(TEAMS)}
    better = played["home_team"].map(strength) < played["away_team"].map(strength)
    played["home_goals"], played["away_goals"] = better.astype(int), (~better).astype(int)

    odds = simulate(played, _calendar().iloc[:0], STRENGTHS, 0.0, START, simulations=50)

    summary = odds.summary()
    assert summary.index.tolist() == TEAMS
    assert summary["title"].tolist() == [1, 0, 0, 0, 0, 0]
    assert summary["relegation"].tolist() == [0, 0, 0, 1, 1, 1]
    assert summary["points"].tolist() == summary["expected_points"].tolist()


def test_probabilities_add_up_to_the_places() -> None:
    """One title, four places in the Champions League, three relegations: in every season."""
    summary = simulate(
        _nothing_played(), _calendar(), STRENGTHS, -0.05, START, simulations=500
    ).summary()
    assert summary["title"].sum() == pytest.approx(1)
    assert summary["top_4"].sum() == pytest.approx(4)
    assert summary["relegation"].sum() == pytest.approx(3)
    assert summary["title"].idxmax() == "Ada" and summary["relegation"].idxmax() == "Fia"


def test_the_expected_points_are_the_exact_ones() -> None:
    """Without drift, the average of many seasons is what the probabilities say by themselves."""
    calendar = _calendar()
    odds = simulate(_nothing_played(), calendar, STRENGTHS, -0.05, START, 20_000, drift=0.0)

    means = STRENGTHS.expected_goals(calendar["home_team"].tolist(), calendar["away_team"].tolist())
    results = result_probabilities(
        dixon_coles_correction(score_probabilities(*means), *means, -0.05)
    )
    home_points, away_points = results @ [3, 1, 0], results @ [0, 1, 3]
    exact = [
        home_points[calendar["home_team"] == team].sum()
        + away_points[calendar["away_team"] == team].sum()
        for team in TEAMS
    ]
    np.testing.assert_allclose(odds.points.mean(axis=0), exact, atol=0.1)


def test_drift_widens_the_range_and_grows_with_time() -> None:
    """The further the match, the less today's strength says about it."""
    settings = (_nothing_played(), _calendar(), STRENGTHS, 0.0, START, 4000)
    still = simulate(*settings, drift=0.0).points.std(axis=0).mean()
    moving = simulate(*settings, drift=0.2).points.std(axis=0).mean()
    assert moving > still * 1.1

    # In the first week the strengths are today's: the drift changes nothing.
    first_week = _calendar().iloc[:7]
    a, b = (
        simulate(_nothing_played(), first_week, STRENGTHS, 0.0, START, 200, drift=drift).points
        for drift in (0.0, 0.2)
    )
    np.testing.assert_array_equal(a, b)


def test_the_same_seed_gives_the_same_seasons() -> None:
    """Two runs on the same day must print the same numbers."""
    settings = (_nothing_played(), _calendar(), STRENGTHS, 0.0, START, 100)
    np.testing.assert_array_equal(simulate(*settings).points, simulate(*settings).points)


def test_the_model_keeps_the_strengths_of_every_week() -> None:
    """They must be the very ones its forecasts come from."""
    league = synthetic_league(seasons=2)
    model = PastOddsModel()
    table = model.add_features(league)
    last = table.iloc[-1]
    week = last["date"] - pd.Timedelta(days=last["date"].day_of_week)
    strengths, extras = model.weekly_strengths[week]
    home, away = strengths.expected_goals([last["home_team"]], [last["away_team"]])
    assert [home[0], away[0]] == [last[column] for column in GOAL_COLUMNS]
    assert extras == (last[RHO_COLUMN],)


def test_the_rest_of_the_season_starts_from_the_matches_played() -> None:
    """Points in hand are certain; every fixture without a result is simulated."""
    league = synthetic_league(seasons=2)
    played, coming = league.iloc[:-10], league.iloc[-10:]
    season = league[league["season"] == league["season"].iloc[-1]]
    fixtures = season[["season", "home_team", "away_team"]].assign(
        round=1, kickoff=season["date"].dt.tz_localize("UTC"), finished=False, confirmed=True
    )
    now = coming["date"].iloc[0].tz_localize("UTC")

    summary = simulate_rest(played, fixtures, now, simulations=200).summary()

    assert summary["played"].sum() == 2 * (len(season) - 10)
    assert (summary["expected_points"] >= summary["points"]).all()
    assert (summary["expected_points"] <= summary["points"] + 3 * (10 - summary["played"])).all()


def test_the_crps_of_a_certain_forecast_is_its_error() -> None:
    """The score generalises the absolute error: a sure "50" that ends at 53 is worth 3."""
    assert crps(np.full((10, 1), 50.0), np.array([53.0])).tolist() == [3.0]
    # And an honest spread around the truth beats a sure mistake.
    spread = np.arange(47.0, 60.0)[:, None]
    assert crps(spread, np.array([53.0]))[0] < 3


def test_the_backtest_knows_nothing_of_what_came_after() -> None:
    """Rewriting the results after the checkpoint changes the outcome, not the simulation."""
    league = synthetic_league(seasons=3)
    season = str(league["season"].iloc[-1])
    settings = {"seasons": [season], "checkpoints": (0.5,), "simulations": 100}
    one = backtest_simulation(league, **settings)  # type: ignore[arg-type]
    other = league.copy()
    other.loc[other.index[-5:], ["home_goals", "away_goals"]] = [7, 0]
    two = backtest_simulation(other, **settings)  # type: ignore[arg-type]

    forecast = ["team", "expected_points", "title", "top_4", "relegation"]
    pd.testing.assert_frame_equal(one[forecast], two[forecast])
    assert not one["final_points"].equals(two["final_points"])


def test_the_report_compares_with_the_table_alone() -> None:
    """In the made-up league the strengths matter: knowing them must beat knowing the points."""
    league = synthetic_league(seasons=4)
    seasons = [str(season) for season in league["season"].unique()[2:]]
    found = backtest_simulation(league, seasons, checkpoints=(0.0, 0.5), simulations=200)
    report = simulation_report(found)
    assert list(report.index) == ["past-odds", "points only"]
    ours, points_only = report["crps"].tolist()
    assert ours < points_only
    assert {"inside_80", "title", "top_4", "relegation"} <= set(report.columns)


def test_the_strengths_can_be_computed_once_and_used_again() -> None:
    """They take most of the time: an app that has them already need not wait twice."""
    league = synthetic_league(seasons=2)
    season = league[league["season"] == league["season"].iloc[-1]]
    played = league.iloc[:-10]
    fixtures = season[["season", "home_team", "away_team"]].assign(
        kickoff=season["date"].dt.tz_localize("UTC")
    )
    now = league["date"].iloc[-10].tz_localize("UTC")

    today = strengths_today(played, fixtures, now)
    assert set(season["home_team"]) <= set(today.strengths.attack)
    assert today.week <= now.tz_localize(None) < today.week + pd.Timedelta(days=7)

    again = simulate_rest(played, fixtures, now, simulations=100, today=today).summary()
    pd.testing.assert_frame_equal(
        again, simulate_rest(played, fixtures, now, simulations=100).summary()
    )
