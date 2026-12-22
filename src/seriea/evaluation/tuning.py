"""Choosing the Elo settings without fooling ourselves.

The Elo system has a few settings (see
:class:`~seriea.ratings.elo.EloSettings`): how fast ratings react to a result,
how much home advantage the updates assume, how much of a rating survives the
summer. The Elo *model* adds two options of its own (see
:class:`~seriea.models.elo.EloModel`): how many past seasons it learns from,
and how fast old matches fade (the half-life). Standard values from the
literature are a fine start, but the best values for Serie A are an empirical
question, which this module answers by brute force. It tries every
combination on a grid, backtests the Elo model with each one, and ranks them
by the score of their forecasts.

**The catch, and how we avoid it.** Choosing settings is itself a form of
learning. If we picked the settings that score best on the very seasons we
then report results for, those results would be flattered: among many
combinations, the winner is partly the one that got lucky on those particular
matches. So the seasons are split in two:

* **tuning seasons** (by default 2005-06 to 2014-15), on which the settings
  are chosen;
* **test seasons** (2015-16 onwards), on which the chosen settings are then
  evaluated against the other models, and which played no part in the choice.

These commands run the search, one grid each, all on the same engine
(:func:`grid_search`):

* ``seriea tune-elo`` for the rating settings (:data:`DEFAULT_GRID`), whose
  winner became the defaults of :class:`~seriea.ratings.elo.EloSettings`;
* ``seriea tune-recency`` for the Elo model's options (:data:`RECENCY_GRID`),
  whose winner became the defaults of :class:`~seriea.models.elo.EloModel`.
  Searching these two grids one after the other, instead of all combinations
  at once, keeps the search fast; it is reasonable because the options only
  change how the model is fitted, not the ratings themselves;
* ``seriea tune-poisson`` for the Poisson model (:data:`POISSON_GRID`), whose
  winner became the defaults of :class:`~seriea.models.poisson.PoissonModel`;
* ``seriea tune-dixon-coles`` for the Dixon-Coles model
  (:data:`DIXON_COLES_GRID`), which shares the Poisson model's settings and
  adds the half-life of the time-decay weights to the search;
* ``seriea tune-xg`` for the expected goals model
  (:data:`EXPECTED_GOALS_GRID`), which adds the share of the chances created.
  The tuning seasons have no xG, so there the chances are shots on target.

**Seasons that must do both jobs.** The real xG only exists from 2015-16, in
the test period, so a setting that depends on it cannot be chosen on the
tuning seasons. ``seriea tune-xg-forward`` uses each season twice without
cheating: the settings are chosen again before every season, looking only at
the seasons before it (:func:`choose_season_by_season`), so no season is
judged with settings chosen on it.

The results are recorded in ``docs/ratings.md``, ``docs/goals.md`` and
``docs/xg.md``.
"""

from __future__ import annotations

import dataclasses
import itertools
import logging
import math
from collections.abc import Callable, Mapping, Sequence

import pandas as pd

from seriea.evaluation.backtest import Model, walk_forward
from seriea.evaluation.metrics import score_forecast
from seriea.models.elo import EloModel
from seriea.models.expected_goals import ExpectedGoalsModel
from seriea.models.poisson import PoissonModel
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


RECENCY_GRID: Mapping[str, Sequence[float]] = {
    "seasons": (5, 10, 15, 20),
    "half_life_days": (90, 180, 365, 730, 1095, 1460, 2190, math.inf),
}
"""The values tried for the Elo model's options: 4 x 8 = 32 combinations.

Half-lives run from three months to six years, plus infinity, which means no
decay at all: the way the model was fitted before. The windows of 5 to 20
seasons bound how far back the model looks at all; with a short half-life,
the oldest seasons of a long window hardly count anyway. (A first search
stopped at 15 seasons, which won: the range was widened so that the winner
would not sit at its edge.)"""

POISSON_GRID: Mapping[str, Sequence[float]] = {
    "window_days": (365, 548, 730, 1095),
    "ridge": (1, 3, 10, 30),
}
"""The values tried for the Poisson model: 4 x 4 = 16 combinations.

Windows of one to three years (548 days is a year and a half); ridges from
a light pull, worth about one goal of evidence, to a strong one worth
thirty."""

DIXON_COLES_GRID: Mapping[str, Sequence[float]] = {
    "window_days": (1460, 2920, 4380, 5840),
    "ridge": (1, 3, 10),
    "half_life_days": (270, 365, 540, math.inf),
}
"""The values tried for the Dixon-Coles model: 4 x 3 x 4 = 48 combinations.

They are the outcome of three searches, each moving past the edges of the
one before, as the tuning rule requires (the numbers are in
``docs/goals.md``):

1. windows of 730 to 1460 days, ridges of 3 to 30, half-lives of 180 to 730
   days or none: won by 1460 days, ridge 3, half-life 365, at the edge of
   the grid for the window and the ridge;
2. windows of 1095 to 2920 days, ridges of 1 to 10, half-lives of 270 to 540
   days or none: won by 2920 days, ridge 3, half-life 365, still at the edge
   for the window;
3. windows of 2920, 4380 and 5840 days with ridge 3 and half-life 365:
   4380 and 5840 days score the same to the fifth decimal, slightly better
   than 2920. With a half-life of a year, matches older than twelve years
   count less than 0.03%: the window has stopped mattering, and the decay
   decides how much the past counts.

Infinity, no decay, stays in the grid for comparison."""

EXPECTED_GOALS_GRID: Mapping[str, Sequence[float]] = {
    "share": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
    "half_life_days": (180, 270, 365, 540),
    "ridge": (1, 3, 10),
}
"""The values tried for the expected goals model: 6 x 4 x 3 = 72 combinations.

The half-life and the ridge are searched again together with the share,
because a steadier signal may deserve a shorter memory. The window stays at
the Dixon-Coles default, which the decay has made irrelevant. The grid was
fixed in ``docs/xg.md`` before the first search."""

XG_FORWARD_GRID: Mapping[str, Sequence[float]] = {
    "share": (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
    "half_life_days": (120, 180, 270, 365, 540, 730),
    "ridge": (1, 3, 10),
}
"""The values tried on the seasons with real xG: 11 x 6 x 3 = 198 combinations.

Finer and wider than :data:`EXPECTED_GOALS_GRID`, and fixed in ``docs/xg.md``
before the search."""

XG_CHOICE_SEASONS = 3
"""How many seasons with xG are only used to choose, before the first one judged."""

GOALS_SETTINGS = frozenset({"window_days", "ridge", "half_life_days"})
"""The settings shared by the Poisson and Dixon-Coles models."""

MODEL_OPTIONS: tuple[str, ...] = ("seasons", "half_life_days")
"""The options of :class:`~seriea.models.elo.EloModel` that a grid may vary,
besides the rating settings of :class:`~seriea.ratings.elo.EloSettings`."""

_SCORES = ("rps", "log_loss")
"""The columns of a tuning table that hold scores rather than settings."""


def _build_model(chosen: Mapping[str, float]) -> EloModel:
    """Create the Elo model for one combination of the grid.

    Each name of ``chosen`` is either a rating setting or a model option; what
    the combination does not mention keeps its default.
    """
    settings = {name: value for name, value in chosen.items() if name not in MODEL_OPTIONS}
    defaults = EloModel()
    return EloModel(
        EloSettings(**settings),
        # A number of seasons must be a whole number, even if the grid stores
        # it alongside decimal settings.
        seasons=int(chosen["seasons"]) if "seasons" in chosen else defaults.seasons,
        half_life_days=chosen.get("half_life_days", defaults.half_life_days),
    )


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
            :class:`~seriea.ratings.elo.EloSettings`, or one of
            :data:`MODEL_OPTIONS`), the values to try. Settings not mentioned
            keep their default. A half-life of ``math.inf`` means no decay.

    Returns:
        One row per combination, best first: the settings, then the average
        ``rps`` and ``log_loss`` of the forecasts over ``seasons``. The rows are
        numbered from 1 (the ``rank`` index).

    Raises:
        ValueError: If the grid names a setting that does not exist.
    """
    known = {field.name for field in dataclasses.fields(EloSettings)} | set(MODEL_OPTIONS)
    _check_grid(grid, known, "Elo")
    return grid_search(matches, seasons, grid, _build_model)


def tune_poisson(
    matches: pd.DataFrame,
    seasons: Sequence[Season],
    grid: Mapping[str, Sequence[float]] = POISSON_GRID,
    model: type[PoissonModel] = PoissonModel,
) -> pd.DataFrame:
    """Backtest a goals model with every combination of settings in ``grid``.

    The same as :func:`tune_elo`, for the settings of
    :class:`~seriea.models.poisson.PoissonModel` (:data:`GOALS_SETTINGS`),
    which its variants such as
    :class:`~seriea.models.dixon_coles.DixonColesModel` share.

    Args:
        matches: The full match table, sorted by date.
        seasons: The seasons on which to score each combination.
        grid: For each setting to vary, the values to try. A half-life of
            ``math.inf`` means no decay.
        model: Which goals model to tune.

    Raises:
        ValueError: If the grid names a setting that does not exist.
    """
    # The settings belong to the whole Poisson family, hence the name.
    _check_grid(grid, set(GOALS_SETTINGS), "Poisson")

    def build(chosen: Mapping[str, float]) -> Model:
        defaults = model()
        return model(
            # A window is a whole number of days, even if the grid stores it
            # alongside decimal settings.
            window_days=int(chosen.get("window_days", defaults.window_days)),
            ridge=chosen.get("ridge", defaults.ridge),
            half_life_days=chosen.get("half_life_days", defaults.half_life_days),
        )

    return grid_search(matches, seasons, grid, build)


def tune_expected_goals(
    matches: pd.DataFrame,
    seasons: Sequence[Season],
    grid: Mapping[str, Sequence[float]] = EXPECTED_GOALS_GRID,
) -> pd.DataFrame:
    """Backtest the expected goals model with every combination of settings in ``grid``.

    The same as :func:`tune_poisson`, with one more setting: the ``share`` of
    the chances in the mix the strengths are fitted on (see
    :class:`~seriea.models.expected_goals.ExpectedGoalsModel`).

    Raises:
        ValueError: If the grid names a setting that does not exist.
    """
    _check_grid(grid, {*GOALS_SETTINGS, "share"}, "expected goals")
    return grid_search(matches, seasons, grid, _build_expected_goals)


def _build_expected_goals(chosen: Mapping[str, float]) -> Model:
    """Create the expected goals model for one combination; what it omits keeps its default."""
    defaults = ExpectedGoalsModel()
    return ExpectedGoalsModel(
        share=chosen.get("share", defaults.share),
        window_days=int(chosen.get("window_days", defaults.window_days)),
        ridge=chosen.get("ridge", defaults.ridge),
        half_life_days=chosen.get("half_life_days", defaults.half_life_days),
    )


def expected_goals_scores(
    matches: pd.DataFrame,
    seasons: Sequence[Season],
    grid: Mapping[str, Sequence[float]] = XG_FORWARD_GRID,
) -> pd.DataFrame:
    """The RPS of every match with every combination of settings in ``grid``.

    :func:`tune_expected_goals` keeps only the averages; choosing season by
    season needs the score of each match.

    Returns:
        One row per match of ``seasons`` and one column per combination,
        labelled by the values of its settings.

    Raises:
        ValueError: If the grid names a setting that does not exist.
    """
    _check_grid(grid, {*GOALS_SETTINGS, "share"}, "expected goals")
    names = list(grid)
    scores = {}
    for values in itertools.product(*grid.values()):
        model = _build_expected_goals(dict(zip(names, values, strict=True)))
        scores[values] = score_forecast(walk_forward(matches, model, seasons), matches["result"])[
            "rps"
        ]
    table = pd.DataFrame(scores)
    table.columns = pd.MultiIndex.from_tuples(list(scores), names=names)
    return table


def choose_season_by_season(
    scores: pd.DataFrame, seasons: pd.Series, first: Season
) -> tuple[pd.Series, pd.Series]:
    """Choose the settings again before each season, looking only at the seasons before it.

    This is how the settings would really have been chosen at the time. The
    scores it returns are honest even though the same seasons are used both
    to choose and to judge, because no season is judged with settings chosen
    on it.

    Args:
        scores: One row per match and one column per combination of settings
            (see :func:`expected_goals_scores`); lower is better.
        seasons: The season of each match, as in the match table.
        first: The first season to judge. The ones before it are only used to
            choose.

    Returns:
        The combination chosen for each season, and the score of every match
        from ``first`` onwards with the combination of its season.

    Raises:
        ValueError: If there are no scores before ``first``.
    """
    labels = seasons.loc[scores.index]
    parsed = labels.map({label: Season.parse(label) for label in labels.unique()})
    if not (parsed < first).any():
        raise ValueError(f"No scores before {first} to choose the settings on")

    chosen, parts = {}, []
    for season in sorted(set(parsed[parsed >= first])):
        # The best average over everything already played when the season begins.
        best = scores[parsed < season].mean().idxmin()
        chosen[str(season)] = best
        parts.append(scores.loc[parsed == season, best])
    # The combinations may be tuples, which pandas would unpack without dtype=object.
    choices = pd.Series(list(chosen.values()), index=list(chosen), dtype=object)
    return choices, pd.concat(parts).rename("rps")


def _check_grid(grid: Mapping[str, Sequence[float]], known: set[str], model: str) -> None:
    """Refuse a grid that names settings the model does not have.

    Raises:
        ValueError: Listing the unknown settings and the known ones.
    """
    unknown = sorted(set(grid) - known)
    if unknown:
        raise ValueError(f"Unknown {model} settings: {unknown}; known: {sorted(known)}")


def grid_search(
    matches: pd.DataFrame,
    seasons: Sequence[Season],
    grid: Mapping[str, Sequence[float]],
    build: Callable[[Mapping[str, float]], Model],
) -> pd.DataFrame:
    """Backtest one model per combination of the grid and rank them by their scores.

    This is the engine shared by every ``tune_*`` function: they only differ
    in how a model is built from a combination of settings.

    Args:
        matches: The full match table, sorted by date.
        seasons: The seasons on which to score each combination.
        grid: For each setting, the values to try.
        build: Creates the model for one combination, given as a mapping from
            setting name to value.

    Returns:
        One row per combination, best first: the settings, then the average
        ``rps`` and ``log_loss`` of the forecasts over ``seasons``. The rows are
        numbered from 1 (the ``rank`` index).
    """
    names = list(grid)
    combinations = list(itertools.product(*grid.values()))
    rows = []
    for number, values in enumerate(combinations, start=1):
        chosen = dict(zip(names, values, strict=True))
        forecast = walk_forward(matches, build(chosen), seasons)
        averages = score_forecast(forecast, matches["result"]).mean()
        rows.append({**chosen, "rps": averages["rps"], "log_loss": averages["log_loss"]})
        log.debug("%d/%d %s: rps %.5f", number, len(combinations), chosen, averages["rps"])

    table = pd.DataFrame(rows).sort_values(["rps", "log_loss"], ignore_index=True)
    table.index = pd.RangeIndex(1, len(table) + 1, name="rank")
    return table


def goals_defaults(model: type[PoissonModel] = PoissonModel) -> dict[str, float | None]:
    """The value of every tunable setting in a default goals model of class ``model``."""
    defaults = model()
    return {
        "window_days": defaults.window_days,
        "ridge": defaults.ridge,
        "half_life_days": defaults.half_life_days,
    }


def expected_goals_defaults() -> dict[str, float | None]:
    """The value of every tunable setting in a default :class:`ExpectedGoalsModel`."""
    return {**goals_defaults(ExpectedGoalsModel), "share": ExpectedGoalsModel().share}


def elo_defaults() -> dict[str, float | None]:
    """The value of every tunable setting and option in a default :class:`EloModel`."""
    model = EloModel()
    values: dict[str, float | None] = dict(dataclasses.asdict(model.settings))
    values["seasons"] = model.seasons
    values["half_life_days"] = model.half_life_days
    return values


def rank_of_defaults(table: pd.DataFrame, defaults: Mapping[str, float | None]) -> int | None:
    """Find where the settings in use rank in a table made by :func:`tune_elo`.

    Args:
        table: The ranked combinations.
        defaults: The value of each setting in use, such as
            :func:`elo_defaults` or :func:`goals_defaults`.

    Returns:
        The rank of the row whose every setting matches ``defaults``, or
        ``None`` if the grid did not contain that combination.
    """
    matching = pd.Series(True, index=table.index)
    for column in (column for column in table.columns if column not in _SCORES):
        value = defaults.get(column)
        # The model writes "no decay" as None, the grid as an infinite half-life.
        if column == "half_life_days" and value is None:
            value = math.inf
        matching &= table[column] == value
    return int(table.index[matching][0]) if matching.any() else None
