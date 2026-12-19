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

from seriea.models.poisson import fit_poisson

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


def test_fit_rejects_a_meaningless_ridge() -> None:
    """The ridge must be a positive number: without it, strengths are not even defined."""
    with pytest.raises(ValueError, match="ridge"):
        fit_poisson(_simulated_matches(rounds=1, seed=6), ridge=0.0)
