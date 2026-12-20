"""Tests for the score distribution (``seriea.models.scores``).

These functions turn the expected goals of the two sides into the
probability of every score, and those into the probability of a home win, a
draw or an away win, or of more than 2.5 goals. The expected values below
come from the Poisson formula worked out by hand.
"""

import math

import numpy as np
import pytest

from seriea.models.scores import (
    dixon_coles_correction,
    fit_rho,
    over_probability,
    result_probabilities,
    rho_bounds,
    score_probabilities,
)


def test_score_probabilities_follow_the_poisson_formula() -> None:
    """With one expected goal per side, 0-0 has probability e^-2 and 1-0 the same."""
    scores = score_probabilities(np.array([1.0]), np.array([1.0]))

    assert scores.shape == (1, 11, 11)  # 0 to 10 goals for each side
    assert scores[0, 0, 0] == pytest.approx(math.exp(-2), abs=1e-6)
    assert scores[0, 1, 0] == pytest.approx(math.exp(-2), abs=1e-6)
    assert scores[0, 2, 1] == pytest.approx(math.exp(-2) / 2, abs=1e-6)
    assert scores.sum() == pytest.approx(1.0)


def test_results_from_scores() -> None:
    """Between equals the home and away win are equally likely; the draw is a known number.

    With one expected goal each, P(draw) = e^-2 * (1 + 1 + 1/4 + 1/36 + ...),
    about 0.3085. A side expected to score more wins more often.
    """
    scores = score_probabilities(np.array([1.0, 2.0]), np.array([1.0, 0.5]))

    probabilities = result_probabilities(scores)

    assert probabilities.sum(axis=1) == pytest.approx([1.0, 1.0])
    home, draw, away = probabilities[0]
    assert home == pytest.approx(away)
    assert draw == pytest.approx(0.3085, abs=1e-4)
    assert probabilities[1, 0] > 0.6
    assert probabilities[1, 0] > probabilities[0, 0]


def test_over_probability() -> None:
    """More than 2.5 goals in total: with 2 expected in all, 1 - 5 e^-2, about 0.3233."""
    scores = score_probabilities(np.array([1.0, 2.5]), np.array([1.0, 1.5]))

    over = over_probability(scores, line=2.5)

    assert over[0] == pytest.approx(1 - 5 * math.exp(-2), abs=1e-6)
    assert over[1] > over[0]  # four expected goals make a high-scoring match likelier


@pytest.mark.parametrize("bad", [-0.5, math.nan, math.inf])
def test_impossible_goal_averages_are_refused(bad: float) -> None:
    """An expected number of goals must be a finite number, zero or more."""
    with pytest.raises(ValueError, match="expected goals"):
        score_probabilities(np.array([1.0, bad]), np.array([1.0, 1.0]))


# --- Dixon-Coles --------------------------------------------------------------------


def test_rho_zero_changes_nothing() -> None:
    """Without dependence between the two sides' goals, the Poisson table stays as it is."""
    scores = score_probabilities(np.array([1.4]), np.array([0.9]))

    corrected = dixon_coles_correction(scores, np.array([1.4]), np.array([0.9]), 0.0)

    np.testing.assert_allclose(corrected, scores)


def test_negative_rho_moves_probability_to_low_draws() -> None:
    """With one expected goal each and rho = -0.1: 0-0 and 1-1 gain 10%, 1-0 and 0-1 lose 10%.

    The four factors are 1 - h*a*rho, 1 + h*rho, 1 + a*rho and 1 - rho. Every other score
    is untouched, and the total stays exactly 1, so draws become likelier.
    """
    means = np.array([1.0])
    scores = score_probabilities(means, means)

    corrected = dixon_coles_correction(scores, means, means, -0.1)

    assert corrected[0, 0, 0] == pytest.approx(1.1 * scores[0, 0, 0])
    assert corrected[0, 1, 1] == pytest.approx(1.1 * scores[0, 1, 1])
    assert corrected[0, 1, 0] == pytest.approx(0.9 * scores[0, 1, 0])
    assert corrected[0, 0, 1] == pytest.approx(0.9 * scores[0, 0, 1])
    np.testing.assert_allclose(corrected[0, 2:, :], scores[0, 2:, :])
    assert corrected.sum() == pytest.approx(1.0)
    assert result_probabilities(corrected)[0, 1] > result_probabilities(scores)[0, 1]


def test_rho_outside_its_bounds_is_refused() -> None:
    """A rho that would make a probability negative has no meaning.

    With 2 and 1.5 expected goals, 1 - h*a*rho stays positive only for rho below
    1/3, and 1 + h*rho only for rho above -0.5.
    """
    home, away = np.array([2.0]), np.array([1.5])
    low, high = rho_bounds(home, away)
    assert (low, high) == pytest.approx((-0.5, 1 / 3))

    scores = score_probabilities(home, away)
    with pytest.raises(ValueError, match="rho"):
        dixon_coles_correction(scores, home, away, 0.4)


def test_fit_rho_recovers_a_known_value() -> None:
    """Scores simulated with rho = -0.15 give back (nearly) -0.15."""
    rng = np.random.default_rng(11)
    count = 30_000
    home, away = np.full(count, 1.4), np.full(count, 1.1)
    table = dixon_coles_correction(
        score_probabilities(home[:1], away[:1]), home[:1], away[:1], -0.15
    )
    flat = table[0].ravel()
    drawn = rng.choice(flat.size, size=count, p=flat / flat.sum())
    home_goals, away_goals = np.divmod(drawn, table.shape[2])

    rho = fit_rho(home, away, home_goals, away_goals)

    assert rho == pytest.approx(-0.15, abs=0.03)


def test_fit_rho_with_weights_ignores_zero_weight_matches() -> None:
    """Weights work as everywhere else: a match with weight 0 does not count."""
    home, away = np.full(4, 1.2), np.full(4, 1.0)
    home_goals, away_goals = np.array([0, 1, 0, 3]), np.array([0, 1, 1, 0])

    with_weights = fit_rho(home, away, home_goals, away_goals, weights=np.array([1, 1, 0, 1.0]))
    dropped = fit_rho(
        home[[0, 1, 3]], away[[0, 1, 3]], home_goals[[0, 1, 3]], away_goals[[0, 1, 3]]
    )

    assert with_weights == pytest.approx(dropped, abs=1e-6)
