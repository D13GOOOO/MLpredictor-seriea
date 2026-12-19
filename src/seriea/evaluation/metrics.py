"""How good is a forecast? Scores that compare probabilities with what happened.

A forecast says, for example, "home win 50%, draw 30%, away win 20%". Then
the match is played and exactly one of the three happens. How do we judge the
forecast? Not by asking whether the most likely outcome happened: a forecast
that says 50% is *supposed* to be wrong half the time. What we can check is
whether, over many matches, the probabilities were well chosen.

That is the job of a **scoring rule**: a formula that gives each forecast a
penalty based on the probabilities it gave and the outcome that happened.
Averaged over many matches, a lower penalty means better forecasts. All three
scores below are *proper*, the technical term for an important guarantee: a
forecaster gets the best average score by stating the probabilities they truly
believe, never by exaggerating or hedging them. That is why we do not use
accuracy (the share of matches where the favourite won): it rewards nothing
but picking the favourite, and says nothing about whether 60% should have been
70%.

* **Log loss**: minus the logarithm of the probability given to what
  happened. A forecast that gave the actual result 50% pays 0.69, one that gave
  it 10% pays 2.30, one that gave it 1% pays 4.61. It punishes confident
  mistakes very hard. Guessing 1/3 each time scores 1.0986.
* **Ranked probability score (RPS)**: the standard score in football research.
  It knows that the outcomes are *ordered* (home win, draw, away win): if the
  home side wins, a forecast that leaned towards a draw is "less wrong" than
  one that leaned towards an away win. It ranges from 0 (perfect) to 1.
* **Brier score**: the sum of the squared differences between each
  probability and what happened (1 for the outcome that occurred, 0 for the
  others). It ranges from 0 to 2.

Scores only tell part of the story, so this module also builds
**calibration tables**: when a forecast says 30%, does the event happen about
30% of the time?

All the scores are returned *per match*, not just as averages, because the
per-match values are needed to tell whether one model is really better than
another or just lucky (see :func:`paired_difference`).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from seriea.forecasts import PROBABILITY_COLUMNS, RESULTS

SCORES: list[str] = ["log_loss", "rps", "brier"]
"""The names of the scores, as they appear in the tables of this module."""

_SMALLEST_PROBABILITY = 1e-15
"""The floor for a probability inside a logarithm.

The logarithm of 0 is minus infinity: a model that gives an outcome exactly 0%
and then sees it happen would get an infinite log loss, which would swamp
every other match. Raising zeros to this tiny value keeps the penalty huge but
finite."""


def outcome_matrix(results: pd.Series) -> np.ndarray:
    """Turn results such as ``"H"`` into rows of zeros and ones.

    Each match becomes a row of three numbers in the order of
    :data:`~seriea.forecasts.RESULTS`: a home win is ``[1, 0, 0]``, a draw
    ``[0, 1, 0]``, an away win ``[0, 0, 1]``. In this form an outcome can be
    compared directly with a row of probabilities.

    Raises:
        ValueError: If a result is not one of ``"H"``, ``"D"`` or ``"A"``.
    """
    values = results.astype(str).to_numpy()
    unknown = sorted(set(values) - set(RESULTS))
    if unknown:
        raise ValueError(f"Unknown results: {unknown}")
    return np.column_stack([values == result for result in RESULTS]).astype(float)


def log_loss(probabilities: np.ndarray, outcomes: np.ndarray) -> np.ndarray:
    """Return the log loss of every match (natural logarithm; lower is better).

    Args:
        probabilities: One row per match, three columns (home, draw, away).
        outcomes: The matching rows of zeros and ones from :func:`outcome_matrix`.
    """
    given_to_result = (probabilities * outcomes).sum(axis=1)
    return np.asarray(-np.log(np.maximum(given_to_result, _SMALLEST_PROBABILITY)), dtype=float)


def ranked_probability_score(probabilities: np.ndarray, outcomes: np.ndarray) -> np.ndarray:
    """Return the ranked probability score of every match (lower is better).

    The RPS compares *cumulative* probabilities: first "home win", then "home
    win or draw" (the third step, "any result", is always 1 for both the
    forecast and the outcome, so it adds nothing). For each step it takes the
    squared gap between forecast and outcome, and averages the two steps.

    Example: the home side wins and the forecast was 50/30/20. The cumulative
    forecast is 0.5 and 0.8, the cumulative outcome 1 and 1, so the RPS is
    ((1 - 0.5)² + (1 - 0.8)²) / 2 = 0.145. Had the forecast been 50/20/30,
    the same amount on "not a home win" but leaning towards the away side, the
    RPS would be ((0.5)² + (0.3)²) / 2 = 0.17: worse, because it leaned towards
    the outcome furthest from what happened.
    """
    cumulative_forecast = np.cumsum(probabilities, axis=1)[:, :2]
    cumulative_outcome = np.cumsum(outcomes, axis=1)[:, :2]
    return np.asarray(
        ((cumulative_forecast - cumulative_outcome) ** 2).sum(axis=1) / 2, dtype=float
    )


def brier_score(probabilities: np.ndarray, outcomes: np.ndarray) -> np.ndarray:
    """Return the Brier score of every match: the sum of squared errors (lower is better)."""
    return np.asarray(((probabilities - outcomes) ** 2).sum(axis=1), dtype=float)


def score_forecast(forecast: pd.DataFrame, results: pd.Series) -> pd.DataFrame:
    """Score a forecast against the actual results, match by match.

    Args:
        forecast: A forecast (see :mod:`seriea.forecasts`).
        results: The ``result`` column of the same matches (same index).

    Returns:
        A table with the forecast's index and the columns of :data:`SCORES`.
        Matches the forecast left empty get empty scores, so that averages
        simply skip them.
    """
    results = results.loc[forecast.index]
    probabilities = forecast[PROBABILITY_COLUMNS].to_numpy(dtype=float)
    outcomes = outcome_matrix(results)
    scores = pd.DataFrame(
        {
            "log_loss": log_loss(probabilities, outcomes),
            "rps": ranked_probability_score(probabilities, outcomes),
            "brier": brier_score(probabilities, outcomes),
        },
        index=forecast.index,
    )
    # A missing probability already makes the arithmetic above produce a
    # missing score, but that is a side effect of how numpy treats NaN. This
    # line states the rule explicitly: a match without a forecast gets no score.
    scores[forecast[PROBABILITY_COLUMNS].isna().any(axis=1)] = np.nan
    return scores


def score_binary_forecast(probability: pd.Series, happened: pd.Series) -> pd.DataFrame:
    """Score yes/no forecasts, such as "more than 2.5 goals", match by match.

    The same ideas as for results, with two outcomes instead of three: the
    log loss is minus the log of the probability given to what happened, and
    the Brier score is the squared distance between the probability and what
    happened (1 if it did, 0 if not). For yes/no questions the Brier score is
    usually written with this single term, so its values run from 0 to 1 and
    a 50% forecast always scores 0.25.

    Args:
        probability: The forecast probability that the event happens.
        happened: Whether it happened, for the same matches (same index).

    Returns:
        A table with the columns ``log_loss`` and ``brier``; matches without
        a forecast get empty scores.
    """
    p = probability.to_numpy(dtype=float)
    outcome = happened.loc[probability.index].to_numpy(dtype=float)
    given_to_outcome = np.where(outcome == 1.0, p, 1.0 - p)
    scores = pd.DataFrame(
        {
            "log_loss": -np.log(np.maximum(given_to_outcome, 1e-15)),
            "brier": (p - outcome) ** 2,
        },
        index=probability.index,
    )
    scores[np.isnan(p)] = np.nan  # no forecast, no score
    return scores


def calibration_table(forecast: pd.DataFrame, results: pd.Series, bins: int = 10) -> pd.DataFrame:
    """Check whether the probabilities mean what they say.

    For each outcome (home win, draw, away win), the matches are grouped by
    the probability the forecast gave to it, in bands of equal width: 0-10%,
    10-20% and so on with the default ten bins. For each band we then compare
    the average probability given with how often the outcome really happened.
    A well-calibrated forecast has the two numbers close together in every
    band: of all the matches where it said "about 30%", about 30% went that way.

    Bands with few matches are noisy: with 20 matches, an observed frequency
    can easily be 10 points away from the truth just by chance, which is why
    the table also shows how many matches fall in each band.

    Args:
        forecast: A forecast; empty rows are left out.
        results: The ``result`` column of the same matches.
        bins: How many bands to split the 0-1 range into.

    Returns:
        A table with one row per (outcome, band) that contains at least one
        match, and the columns ``matches``, ``predicted`` (the average
        probability given) and ``observed`` (the share of matches where the
        outcome happened).
    """
    complete = forecast.dropna()
    outcomes = outcome_matrix(results.loc[complete.index])
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows = []
    for position, (result, column) in enumerate(zip(RESULTS, PROBABILITY_COLUMNS, strict=True)):
        probability = complete[column].to_numpy()
        # np.digitize gives each probability the number of its band. Values of
        # exactly 1.0 would land in an extra band of their own, so they are
        # pushed into the last regular one.
        band = np.minimum(np.digitize(probability, edges[1:-1]), bins - 1)
        for number in np.unique(band):
            inside = band == number
            rows.append(
                {
                    "outcome": result,
                    "band": f"{edges[number]:.0%}-{edges[number + 1]:.0%}",
                    "matches": int(inside.sum()),
                    "predicted": float(probability[inside].mean()),
                    "observed": float(outcomes[inside, position].mean()),
                }
            )
    return pd.DataFrame(rows).set_index(["outcome", "band"])


def paired_difference(scores: pd.Series, reference: pd.Series) -> tuple[float, float]:
    """How much better or worse a model scores than a reference, and how sure we can be.

    Comparing two averages is not enough: over a few hundred matches, one model
    can beat another by luck alone. Because both models forecast *the same*
    matches, we can look at the difference match by match; its average is the
    gap between the models, and its *standard error* says how much that average
    would wobble if we had seen a different but similar set of matches. As a
    rule of thumb, a gap smaller than about two standard errors could be
    chance.

    (The standard error assumes that matches are independent, which is close
    enough here; matches played on the same weekend share some conditions, so
    the true uncertainty is a little larger.)

    Args:
        scores: Per-match scores of the model under study.
        reference: Per-match scores of the reference model, for the same matches.

    Returns:
        ``(mean difference, standard error)``. With scores where lower is
        better, a negative difference means the model beats the reference.
        With no match in common both are NaN; with a single match the
        standard error is NaN, since one value says nothing about spread.
    """
    difference = (scores - reference).dropna()
    if difference.empty:
        return float("nan"), float("nan")
    if len(difference) == 1:
        return float(difference.iloc[0]), float("nan")
    standard_error = float(difference.std(ddof=1)) / math.sqrt(len(difference))
    return float(difference.mean()), standard_error
