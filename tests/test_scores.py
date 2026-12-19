"""Tests for the score distribution (``seriea.models.scores``).

These functions turn the expected goals of the two sides into the
probability of every score, and those into the probability of a home win, a
draw or an away win, or of more than 2.5 goals. The expected values below
come from the Poisson formula worked out by hand.
"""

import math

import numpy as np
import pytest

from seriea.models.scores import over_probability, result_probabilities, score_probabilities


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
