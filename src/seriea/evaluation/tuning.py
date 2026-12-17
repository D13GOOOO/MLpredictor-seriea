"""Choosing the Elo settings without fooling ourselves.

The Elo system has a few settings (see
:class:`~seriea.ratings.elo.EloSettings`): how fast ratings react to a result,
how much home advantage the updates assume, how much of a rating survives the
summer. Standard values from the literature are a fine start, but the best
values for Serie A are an empirical question, which this module answers by
brute force. It tries every combination on a grid, backtests the Elo model
with each one, and ranks them by the score of their forecasts.

**The catch, and how we avoid it.** Choosing settings is itself a form of
learning. If we picked the settings that score best on the very seasons we
then report results for, those results would be flattered: among many
combinations, the winner is partly the one that got lucky on those particular
matches. So the seasons are split in two:

* **tuning seasons** (by default 2005-06 to 2014-15), on which the settings
  are chosen;
* **test seasons** (2015-16 onwards), on which the chosen settings are then
  evaluated against the other models, and which played no part in the choice.

The ``seriea tune-elo`` command runs the search; its winner became the
default values of :class:`~seriea.ratings.elo.EloSettings`. The results are
recorded in ``docs/ratings.md``.
"""

from __future__ import annotations

import dataclasses
import itertools
import logging
from collections.abc import Mapping, Sequence

import pandas as pd

from seriea.evaluation.backtest import walk_forward
from seriea.evaluation.metrics import score_forecast
from seriea.models.elo import EloModel
from seriea.ratings.elo import EloSettings
from seriea.seasons import Season

log = logging.getLogger(__name__)

TUNING_SEASONS: tuple[Season, Season] = (Season(2005), Season(2014))
"""The first and last season used to choose the settings (2005-06 to 2014-15).

They start in 2005-06 because the twelve seasons before give the ratings
time to settle and the model something to train on, and they end before
2015-16, the first season of the test period."""

TEST_SEASONS_START = Season(2015)
"""The first season of the test period (2015-16): from here on, seasons are
only used to evaluate models, never to choose their settings."""

DEFAULT_GRID: Mapping[str, Sequence[float]] = {
    "k_factor": (10, 15, 20, 25, 30, 40),
    "home_advantage": (20, 40, 60, 80, 100),
    "carry_over": (0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
}
"""The values tried for each setting: 6 x 5 x 6 = 180 combinations.

The ranges are wide around the usual values, so that the best combination
falls inside the grid rather than at its edge (a winner at the edge would
suggest the range was too narrow). The starting rating is not tuned: only
differences between ratings matter, so its value changes nothing."""


def tune_elo(
    matches: pd.DataFrame,
    seasons: Sequence[Season],
    grid: Mapping[str, Sequence[float]] = DEFAULT_GRID,
) -> pd.DataFrame:
    """Backtest the Elo model with every combination of settings in ``grid``.

    Args:
        matches: The full match table, sorted by date.
        seasons: The seasons on which to score each combination.
        grid: For each setting to vary (a field name of
            :class:`~seriea.ratings.elo.EloSettings`), the values to try.
            Settings not mentioned keep their default.

    Returns:
        One row per combination, best first: the settings, then the average
        ``rps`` and ``log_loss`` of the forecasts over ``seasons``. The rows are
        numbered from 1 (the ``rank`` index).

    Raises:
        ValueError: If the grid names a setting that does not exist.
    """
    known = {field.name for field in dataclasses.fields(EloSettings)}
    unknown = sorted(set(grid) - known)
    if unknown:
        raise ValueError(f"Unknown Elo settings: {unknown}; known: {sorted(known)}")

    names = list(grid)
    combinations = list(itertools.product(*grid.values()))
    rows = []
    for number, values in enumerate(combinations, start=1):
        chosen = dict(zip(names, values, strict=True))
        forecast = walk_forward(matches, EloModel(EloSettings(**chosen)), seasons)
        averages = score_forecast(forecast, matches["result"]).mean()
        rows.append({**chosen, "rps": averages["rps"], "log_loss": averages["log_loss"]})
        log.debug("%d/%d %s: rps %.5f", number, len(combinations), chosen, averages["rps"])

    table = pd.DataFrame(rows).sort_values(["rps", "log_loss"], ignore_index=True)
    table.index = pd.RangeIndex(1, len(table) + 1, name="rank")
    return table
