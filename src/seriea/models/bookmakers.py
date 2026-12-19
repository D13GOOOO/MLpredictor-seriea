"""The bookmakers' view of each match, turned into probabilities.

**Why bookmakers are the benchmark.** Betting markets gather the opinion of
professional traders, of their models and, through the bets placed, of
everyone willing to put money on their own view. Decades of research show
that their prices are very hard to beat. A model whose probabilities come
close to the bookmakers' is a good model; one that is clearly better than
them over thousands of matches would be remarkable (and a reason to check
twice for mistakes before believing it).

**From odds to probabilities.** Decimal odds of 2.50 pay back 2.50 for every
1 staked, so they correspond to a probability of 1 / 2.50 = 40%: at that
probability the bet would break even. For a whole match, though, the three
"probabilities" add up to *more* than 100%, typically 105-108% for the
average bookmaker. The excess is the **margin**: the bookmaker's built-in
profit. To recover a forecast we must remove it. We use the simplest method,
dividing each of the three numbers by their sum, so that they add up to 1::

    odds 2.50 / 3.40 / 3.00  ->  0.400 + 0.294 + 0.333 = 1.027 (2.7% margin)
                             ->  0.389 / 0.286 / 0.324

More refined methods exist (Shin's method, the power method), because
bookmakers tend to load more of their margin onto the long shots; the
difference they make is small next to the differences between models, so we
keep the method that anyone can check with a calculator.

**Which odds.** The match table holds several sets (see ``docs/data.md``):
``avg`` (average of many bookmakers, a few days before the match, available
since 2005-06) is the default because it covers every test season; the
closing odds (``avg_close``, ``pinnacle_close``) are set at kick-off, contain
the most information and are the hardest benchmark, but only exist for some
seasons. ``max`` (the best price on each outcome, possibly from different
bookmakers) does not describe any single bookmaker's view and is best avoided.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from seriea.data.football_data import SCHEMA
from seriea.evaluation.backtest import Model
from seriea.forecasts import make_forecast

ODDS_SOURCES: tuple[str, ...] = tuple(
    column.removeprefix("odds_").removesuffix("_home")
    for column in SCHEMA
    if column.startswith("odds_") and column.endswith("_home")
)
"""The sets of match-result odds available in the match table: ``avg``,
``max``, ``avg_close``, ``pinnacle_close`` and so on. They are read from the
table's schema, so a bookmaker added there is available here too."""


OVER_UNDER_SOURCES: tuple[str, ...] = tuple(
    column.removeprefix("odds_").removesuffix("_over_2_5")
    for column in SCHEMA
    if column.startswith("odds_") and column.endswith("_over_2_5")
)
"""The sets of odds on more or fewer than 2.5 goals in the match table
(``avg`` and ``avg_close``), read from its schema like :data:`ODDS_SOURCES`."""


def odds_columns(source: str) -> list[str]:
    """Return the three columns (home, draw, away) of one set of odds, e.g. ``"avg"``.

    Raises:
        ValueError: If there is no such set of odds.
    """
    if source not in ODDS_SOURCES:
        raise ValueError(f"Unknown odds {source!r}; available: {', '.join(ODDS_SOURCES)}")
    return [f"odds_{source}_{outcome}" for outcome in ("home", "draw", "away")]


def implied_probabilities(odds: pd.DataFrame) -> np.ndarray:
    """Turn rows of three decimal odds into probabilities, removing the margin.

    Args:
        odds: A table with three columns of decimal odds: home, draw, away.

    Returns:
        An array with one row per match and three probabilities adding up to
        1. Rows with a missing price, or a price of 1 or less (which would mean
        a bet that cannot lose), are left empty (NaN).
    """
    values = odds.to_numpy(dtype=float)
    usable = (values > 1.0).all(axis=1)  # NaN > 1 is False, so missing prices fail too
    inverse = 1.0 / np.where(usable[:, None], values, np.nan)
    return inverse / inverse.sum(axis=1, keepdims=True)


def margin(odds: pd.DataFrame) -> pd.Series:
    """Return the bookmaker's margin on each match: how far the implied
    probabilities add up beyond 100% (0.05 means 5%)."""
    return (1.0 / odds).sum(axis=1, min_count=3) - 1.0


def implied_over_probability(matches: pd.DataFrame, source: str = "avg") -> pd.Series:
    """The bookmakers' probability of more than 2.5 goals, margin removed, for each match.

    Over/under odds have a margin too, removed the same way as for results:
    the two inverse odds are divided by their sum. Matches without usable
    odds get no probability (NaN).

    Args:
        matches: The match table.
        source: Which set of over/under odds to use (one of
            :data:`OVER_UNDER_SOURCES`).

    Raises:
        ValueError: If there is no such set of odds.
    """
    if source not in OVER_UNDER_SOURCES:
        raise ValueError(
            f"Unknown over/under odds {source!r}; available: {', '.join(OVER_UNDER_SOURCES)}"
        )
    columns = [f"odds_{source}_over_2_5", f"odds_{source}_under_2_5"]
    return pd.Series(implied_probabilities(matches[columns])[:, 0], index=matches.index)


class BookmakerModel(Model):
    """Forecasts every match with the bookmakers' odds, margin removed.

    Args:
        source: Which set of odds to use (one of :data:`ODDS_SOURCES`);
            ``"avg"`` by default.
    """

    def __init__(self, source: str = "avg") -> None:
        self.columns = odds_columns(source)
        self.name = f"bookmakers ({source})"

    def fit(self, train: pd.DataFrame) -> None:
        """Nothing to learn: the bookmakers did the work."""

    def predict(self, test: pd.DataFrame) -> pd.DataFrame:
        """Return the probabilities implied by the odds; empty rows where odds are missing."""
        return make_forecast(test.index, implied_probabilities(test[self.columns]))
