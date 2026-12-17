"""The shape of a forecast: three probabilities for every match.

Every model in this project, from the simplest baseline to the bookmakers,
answers the same question about a match: *how likely is a home win, a draw
and an away win?* This module fixes the format of that answer, so that models
and the code that evaluates them can be written independently and still fit
together.

A **forecast** is a pandas DataFrame with:

* the same index as the matches it is about, so it can be lined up with the
  match table (and its results) simply by index;
* three columns, :data:`PROBABILITY_COLUMNS`: ``p_home``, ``p_draw`` and
  ``p_away``, in this order, each between 0 and 1 and adding up to 1 on every
  row.

A row may also be entirely empty (all three values missing) when a model has
no opinion about a match: for example, the bookmakers' model for a match whose
odds were not recorded. A row with only *some* values missing is always a
bug, and :func:`check_forecast` rejects it.

The order home, draw, away is not arbitrary: it follows the natural order of
the outcomes, from best to worst for the home team. One of the evaluation
metrics (the ranked probability score) relies on that order.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

RESULTS: tuple[str, str, str] = ("H", "D", "A")
"""The three possible results, as written in the ``result`` column of the match
table: home win, draw, away win. Their order matches :data:`PROBABILITY_COLUMNS`."""

PROBABILITY_COLUMNS: list[str] = ["p_home", "p_draw", "p_away"]
"""The columns of a forecast, in the same order as :data:`RESULTS`."""

_SUM_TOLERANCE = 1e-6
"""How far from 1 the three probabilities of a row may add up to.

Computers store decimals with a tiny rounding error, so a sum of exactly 1.0
cannot be required; a millionth is far below anything that would matter."""


def make_forecast(index: pd.Index, probabilities: np.ndarray) -> pd.DataFrame:
    """Wrap a table of probabilities into a forecast and check it.

    Models do their arithmetic on plain numpy arrays, which is simpler and
    faster; this function turns the result into the standard forecast format.

    Args:
        index: The index of the matches the probabilities are about, in the
            same order as the rows of ``probabilities``.
        probabilities: An array with one row per match and three columns
            (home win, draw, away win).

    Returns:
        The forecast, already checked with :func:`check_forecast`.
    """
    forecast = pd.DataFrame(probabilities, index=index, columns=PROBABILITY_COLUMNS, dtype=float)
    check_forecast(forecast, index)
    return forecast


def check_forecast(forecast: pd.DataFrame, index: pd.Index) -> None:
    """Make sure that ``forecast`` is a valid forecast for the matches in ``index``.

    The checks are cheap and catch the classic mistakes of a new model:
    rows in the wrong order or missing, probabilities that do not add up,
    negative numbers, half-filled rows.

    Raises:
        ValueError: Describing the first problem found.
    """
    if list(forecast.columns) != PROBABILITY_COLUMNS:
        raise ValueError(
            f"A forecast needs exactly the columns {PROBABILITY_COLUMNS}, "
            f"got {list(forecast.columns)}"
        )
    if not forecast.index.equals(index):
        raise ValueError("The forecast's rows do not match the matches it should be about")

    values = forecast.to_numpy(dtype=float)
    missing = np.isnan(values)
    # A row must be either complete or entirely empty.
    partly_missing = missing.any(axis=1) & ~missing.all(axis=1)
    if partly_missing.any():
        raise ValueError(f"{int(partly_missing.sum())} forecast rows are only partly filled")

    filled = values[~missing.any(axis=1)]
    if ((filled < 0) | (filled > 1)).any():
        raise ValueError("Forecast probabilities must lie between 0 and 1")
    if (np.abs(filled.sum(axis=1) - 1.0) > _SUM_TOLERANCE).any():
        raise ValueError("Forecast probabilities must add up to 1 on every row")
