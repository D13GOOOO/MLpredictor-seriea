"""Putting models side by side.

After a backtest, each model has a forecast for many matches. This module
turns those forecasts into the tables that answer the real questions: which
model is best overall, by how much, whether the gap could be luck, and how the
picture changes from season to season.

**A fair comparison** needs every model to be judged on *the same matches*.
Some models cannot forecast every match (the bookmakers' model, for
instance, has nothing to say when the odds were not recorded), and a model
excused from the hardest matches would look better than it is. So every table
here first finds the matches that *all* the models forecast
(:func:`common_matches`) and scores everyone on those alone.

Besides results, models of goals can be judged on a second question: *will
there be more than 2.5 goals?* (:func:`compare_over_under`). The bookmakers
price it too, so there is a benchmark for that as well.
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from seriea.evaluation.metrics import (
    SCORES,
    paired_difference,
    score_binary_forecast,
    score_forecast,
)
from seriea.forecasts import PROBABILITY_COLUMNS


def common_matches(forecasts: Mapping[str, pd.DataFrame]) -> pd.Index:
    """Return the index of the matches that every forecast has probabilities for."""
    indexes = [forecast.dropna(subset=PROBABILITY_COLUMNS).index for forecast in forecasts.values()]
    common = indexes[0]
    for index in indexes[1:]:
        common = common.intersection(index, sort=False)
    return common


def _scores(
    forecasts: Mapping[str, pd.DataFrame], matches: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """Score every forecast on the common matches only."""
    common = common_matches(forecasts)
    return {
        name: score_forecast(forecast.loc[common], matches["result"])
        for name, forecast in forecasts.items()
    }


def compare_models(
    forecasts: Mapping[str, pd.DataFrame],
    matches: pd.DataFrame,
    reference: str | None = None,
) -> pd.DataFrame:
    """Score several models on the same matches and rank them.

    Args:
        forecasts: The forecasts to compare, by model name.
        matches: The match table, for the actual results.
        reference: The name of the model to measure the others against,
            typically the bookmakers. ``None`` to skip that comparison.

    Returns:
        One row per model, best first by RPS, with the number of matches and
        the average of each score. With a ``reference``, two more columns
        give the RPS difference from it (negative: better than the
        reference) and the standard error of that difference (see
        :func:`~seriea.evaluation.metrics.paired_difference`).

    Raises:
        ValueError: If the forecasts have no match in common, or ``reference``
            is not one of them.
    """
    if reference is not None and reference not in forecasts:
        raise ValueError(f"The reference model {reference!r} is not among the forecasts")
    scores = _scores(forecasts, matches)
    if not len(next(iter(scores.values()))):
        raise ValueError("The forecasts have no match in common")

    rows = []
    for name, table in scores.items():
        row: dict[str, object] = {"model": name, "matches": len(table)}
        row.update({score: float(table[score].mean()) for score in SCORES})
        if reference is not None:
            difference, error = paired_difference(table["rps"], scores[reference]["rps"])
            row["rps_vs_reference"] = difference
            row["standard_error"] = error
        rows.append(row)
    return pd.DataFrame(rows).set_index("model").sort_values("rps")


def scores_by_season(
    forecasts: Mapping[str, pd.DataFrame], matches: pd.DataFrame, score: str = "rps"
) -> pd.DataFrame:
    """Return the average of one score for each model in each season.

    Season-by-season numbers show whether a model is consistently good or
    owes its average to one lucky year. Seasons differ in how predictable they
    are (a season with many upsets is hard for everyone), so the useful
    reading is across a row, not down a column.

    Returns:
        One row per season and one column per model, plus ``matches``.
    """
    scores = _scores(forecasts, matches)
    seasons = matches["season"]
    table = pd.DataFrame(
        {
            name: values[score].groupby(seasons.loc[values.index]).mean()
            for name, values in scores.items()
        }
    )
    any_scores = next(iter(scores.values()))
    table.insert(0, "matches", any_scores.groupby(seasons.loc[any_scores.index]).size())
    table.index.name = "season"
    return table


def compare_over_under(
    probabilities: Mapping[str, pd.Series], matches: pd.DataFrame, line: float = 2.5
) -> pd.DataFrame:
    """Score several forecasts of "more than ``line`` goals" on the same matches.

    Args:
        probabilities: For each model, its probability of more than ``line``
            goals in each match (empty where it has no opinion).
        matches: The match table, for the goals actually scored.
        line: The number of goals to beat.

    Returns:
        One row per model, best first by log loss, with the number of matches
        (those every model forecast), the average log loss and Brier score,
        and the average probability given to "over" next to the share of
        matches that really had more goals: a quick check of calibration.
    """
    known = pd.concat(probabilities, axis=1).dropna().index
    goals = matches.loc[known, "home_goals"] + matches.loc[known, "away_goals"]
    happened = goals > line
    rows = []
    for name, probability in probabilities.items():
        scores = score_binary_forecast(probability.loc[known], happened)
        rows.append(
            {
                "model": name,
                "matches": len(known),
                "log_loss": float(scores["log_loss"].mean()),
                "brier": float(scores["brier"].mean()),
                "predicted_share": float(probability.loc[known].mean()),
                "observed_share": float(happened.mean()),
            }
        )
    # A stable sort keeps the given order between models that score the same.
    return pd.DataFrame(rows).set_index("model").sort_values("log_loss", kind="stable")
