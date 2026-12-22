"""Walk-forward backtesting: testing a model the way it would really have been used.

**The problem.** The easiest way to fool yourself in sports forecasting is to
test a model on matches it has already seen. A model trained on the whole
history and then "tested" on 2020-21 knows how 2020-21 ended: its score looks
great and means nothing. The original notebook this project replaced made
exactly that mistake.

**The method.** A *walk-forward* backtest replays history season by season.
To forecast season 2020-21, the model is trained only on the seasons before
it, then asked for probabilities for every match of 2020-21. Then it moves one
season forward and starts again, now also trained on 2020-21. Every forecast
is therefore made with only the information that existed before the season
began, exactly as if we had run the model at the time.

**Two safety nets** make cheating hard even by accident:

1. The test matches are handed to the model *without their outcome*:
   :func:`hide_results` removes the score, the result and every statistic
   recorded during the match (shots, xG, cards...). What is left is what was
   known before kick-off: who plays whom, when, and the bookmakers' odds.
2. Some models need information that changes *during* a season, such as Elo
   ratings, which move after every match. Re-training the model after every
   matchday would be slow, so instead such a model computes that information
   in :meth:`Model.add_features`, for the whole table in one go, under a strict
   rule: the value attached to a match may only depend on matches played
   before it. The tests check this rule for each model by recomputing the
   features on a truncated history and verifying that nothing changes.

The model's *parameters* (for the Elo model, how a rating gap turns into
probabilities) are fitted once per season on past seasons only; the *features*
keep up with every match. That combination is both honest and fast.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import pandas as pd

from seriea.data.football_data import SCHEMA
from seriea.data.understat import XG_COLUMNS
from seriea.forecasts import check_forecast
from seriea.seasons import Season

PRE_MATCH_COLUMNS: tuple[str, ...] = (
    "match_id",
    "season",
    "date",
    "time",
    "home_team",
    "away_team",
)
"""The columns of the match table that describe a match without revealing how it went.

Together with every bookmaker odds column (``odds_*``), which by definition
were set before kick-off, they are all a model may see of a match it has to
forecast."""

POST_MATCH_COLUMNS: tuple[str, ...] = tuple(
    column
    for column in (*SCHEMA, *XG_COLUMNS)
    if column not in PRE_MATCH_COLUMNS and not column.startswith("odds_")
)
"""Every column of the match table that is only known once the match is over:
goals, result, statistics, xG. They are built from the table's schema, so a
column added in the future is hidden by default unless it is declared above as
pre-match information."""


class BacktestError(ValueError):
    """A backtest was asked for something impossible, such as a season with no matches."""


class Model(ABC):
    """What every forecasting model provides, so that it can be backtested.

    A model is written as a small class with up to three methods, which the
    backtest calls in this order:

    1. :meth:`add_features`, once, on the whole match table: adds columns of
       pre-match information computed from earlier matches (optional; the
       default adds nothing).
    2. :meth:`fit`, once per test season, on the matches of earlier seasons
       only: the model learns its parameters.
    3. :meth:`predict`, right after, on the matches of the test season with
       their outcomes hidden: the model returns a forecast.

    Subclasses must set :attr:`name`, a short label used in reports.
    """

    name: str = "model"

    def add_features(self, matches: pd.DataFrame) -> pd.DataFrame:
        """Return ``matches`` with any extra pre-match columns this model needs.

        The rule (checked by the tests of each model): the value added to a
        row may only depend on the matches *before* it in the table, which is
        sorted by date. The default implementation adds nothing.
        """
        return matches

    @abstractmethod
    def fit(self, train: pd.DataFrame) -> None:
        """Learn the model's parameters from ``train``, the matches of earlier seasons."""

    @abstractmethod
    def predict(self, test: pd.DataFrame) -> pd.DataFrame:
        """Return a forecast (see :mod:`seriea.forecasts`) for the matches in ``test``.

        ``test`` contains no outcomes: see :func:`hide_results`.
        """


def hide_results(matches: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``matches`` without the columns that reveal how each match went."""
    return matches.drop(columns=[c for c in POST_MATCH_COLUMNS if c in matches.columns])


def recent_seasons(matches: pd.DataFrame, count: int | None) -> pd.DataFrame:
    """Keep only the matches of the last ``count`` seasons in ``matches``.

    Several models train on recent seasons only, because football changes: the
    home advantage, for instance, has shrunk over the decades (and vanished for
    a while when matches were played without fans in 2020-21). ``None`` keeps
    everything.
    """
    if count is None:
        return matches
    keep = sorted(matches["season"].unique())[-count:]
    return matches[matches["season"].isin(keep)]


class Prepared(Model):
    """A model run on a table that already holds its features: it does not add them again.

    Fitting the weekly strengths is by far the slowest part of a backtest.
    When the same features serve twice, compute them once with
    ``model.add_features`` and pass the result to :func:`walk_forward` with
    this wrapper.
    """

    def __init__(self, model: Model) -> None:
        self.model = model
        self.name = model.name

    def fit(self, train: pd.DataFrame) -> None:
        self.model.fit(train)

    def predict(self, test: pd.DataFrame) -> pd.DataFrame:
        return self.model.predict(test)


def walk_forward(matches: pd.DataFrame, model: Model, seasons: Sequence[Season]) -> pd.DataFrame:
    """Backtest ``model`` on ``seasons``, training it only on what came before each one.

    Args:
        matches: The full match table, sorted by date, as ``load_matches()``
            returns it. It must also contain the seasons *before* the first
            test season, since those are what the model trains on.
        model: The model to test.
        seasons: The seasons to forecast, each with a model trained on all the
            seasons before it.

    Returns:
        A forecast with one row per match of the test seasons (the index of
        those matches in ``matches``), in the order of the table.

    Raises:
        BacktestError: If a test season has no matches, or no earlier season to
            learn from.
    """
    table = model.add_features(matches)
    if not table.index.equals(matches.index):
        raise BacktestError(f"{model.name}: add_features must keep every match, in order")

    # Season labels such as "2015-16" become Season objects, which compare by
    # year, so "before this season" is a simple comparison.
    labels = table["season"].unique()
    season_of = table["season"].map({label: Season.parse(label) for label in labels})

    forecasts = []
    # Seasons are taken in order, and each only once. Since the table is sorted
    # by date, the forecasts then come out in the same order as the table.
    for season in sorted(set(seasons)):
        in_season = season_of == season
        if not in_season.any():
            raise BacktestError(f"No matches for season {season} in the match table")
        train = table[season_of < season]
        if train.empty:
            raise BacktestError(f"No seasons before {season} to train {model.name} on")

        test = table[in_season]
        model.fit(train)
        forecast = model.predict(hide_results(test))
        check_forecast(forecast, test.index)
        forecasts.append(forecast)
    return pd.concat(forecasts)
