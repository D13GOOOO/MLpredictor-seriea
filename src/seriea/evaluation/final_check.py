"""The sealed final check: the one time the sealed matches are looked at.

:mod:`seriea.evaluation.holdout` keeps the matches from 1 January 2027 out of
every evaluation. This module is the other half: at the end of the season it
opens them, and judges on them the models chosen in the meantime. The plan, with
the reasons and the numbers behind it, is in ``docs/final-check.md``; it was
written the day before the first of those matches.

**It opens once the season is over** (:func:`open_seal`), and not a match
earlier. Looking at a half-finished check is how one ends up stopping when the
numbers look good.

**It asks questions that can be answered** (:func:`verdicts`). With about 220
matches nobody can tell whether the best model is better or worse than the
bookmakers, so that is not asked. These are, for each of the two models:

1. does it know football? It must beat the historical frequencies;
2. does it keep its promise? Its distance from the bookmakers must be the one
   seen in the past, give or take;
3. are its probabilities honest (:func:`overconfidence`)?

**The models are frozen.** ``tests/test_final_check.py`` fails if their settings
or their forecasts change.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
import pandas as pd

from seriea.context.absences import add_absences
from seriea.evaluation import holdout
from seriea.evaluation.backtest import BacktestError, Model, Prepared, walk_forward
from seriea.evaluation.metrics import paired_difference, score_forecast
from seriea.evaluation.report import common_matches
from seriea.forecasts import PROBABILITY_COLUMNS
from seriea.models.absences import ABSENCE_WEIGHTS, SQUAD_WEIGHTS, AbsencesModel
from seriea.models.baselines import FrequencyModel
from seriea.models.bookmakers import BookmakerModel, odds_columns
from seriea.models.calibration import calibrated_past_odds, two_speed_with_elo
from seriea.seasons import Season

FINAL_SEASON = "2026-27"
"""The season whose second half is sealed."""

PROMISED_GAPS: dict[str, float] = {
    "past-odds + calibration + absences": 0.0018,
    "two-speed + elo + absences": 0.0043,
}
"""The models judged, the one that decides first, and how far behind the
bookmakers' early odds each should be, in RPS: its average gap from January to
May in the seasons from 2015-16 to 2025-26."""

TOLERANCE = 2.0
"""How many standard errors make a difference that is unlikely to be luck."""

_FREQUENCIES = "frequencies"
_BOOKMAKERS = "bookmakers (avg)"


def open_seal(
    matches: pd.DataFrame, season: str = FINAL_SEASON, start: pd.Timestamp | None = None
) -> pd.Index:
    """The sealed matches of a season, if it is over.

    Args:
        matches: The match table.
        season: The season to judge.
        start: The first sealed day; that of the seal if omitted.

    Returns:
        The index of the matches of ``season`` played from ``start`` onwards.

    Raises:
        BacktestError: If at least one match of the season is not in the table
            yet. How the others went is not revealed.
    """
    start = holdout.HOLDOUT_START if start is None else start
    games = matches[matches["season"] == season]
    teams = games["home_team"].nunique()
    expected = teams * (teams - 1)  # everyone plays everyone else twice, once at home
    if games.empty or len(games) < expected:
        raise BacktestError(
            f"The matches from {start.day} {start:%B %Y} stay sealed until the season is over: "
            f"{len(games)} of the {expected} matches of {season} are in the match table"
        )
    return games.index[games["date"] >= start]


def final_forecasts(
    matches: pd.DataFrame, lineups: pd.DataFrame, opened: pd.Index, season: str = FINAL_SEASON
) -> dict[str, pd.DataFrame]:
    """What the frozen models and their yardsticks say of the matches just opened.

    They walk forward through the season as in every backtest: the forecast of
    a match knows only the matches of the weeks before.

    Args:
        matches: The match table.
        lineups: The table of line-ups. A match without the ones it needs is
            forecast without the correction for the missing regulars.
        opened: The matches to judge, from :func:`open_seal`.
        season: Their season.

    Returns:
        The forecasts by model: the two models corrected for the squads of the
        last match ("+ absences") and of the match itself ("+ squads"), the
        historical frequencies, the bookmakers' early odds and, if the table has
        them, the closing ones.
    """
    seasons = [Season.parse(season)]
    forecasts = {}
    for base in (calibrated_past_odds(), two_speed_with_elo()):
        # The slow part, the strengths of every week, serves both corrections.
        table = base.add_features(matches)
        for squad, weights in (("last", ABSENCE_WEIGHTS), ("today", SQUAD_WEIGHTS)):
            model = AbsencesModel(base, weights[base.name], lineups, squad)
            corrected = add_absences(table, lineups, squad)
            forecasts[model.name] = walk_forward(corrected, Prepared(model), seasons)
    yardsticks: list[Model] = [FrequencyModel(), BookmakerModel("avg")]
    if set(odds_columns("avg_close")) <= set(matches.columns):
        yardsticks.append(BookmakerModel("avg_close"))
    for yardstick in yardsticks:
        forecasts[yardstick.name] = walk_forward(matches, yardstick, seasons)
    return {name: forecast.loc[opened] for name, forecast in forecasts.items()}


def overconfidence(forecast: pd.DataFrame, results: pd.Series) -> float:
    """How much worse than it expected a forecast did, in standard errors.

    Whoever says 50/30/20 and means it knows how large a log loss to expect on
    average: that of a world where the three results happen with exactly those
    probabilities. It is called the *entropy* of the forecast. If the
    probabilities are honest, over many matches the real log loss lands near the
    expected one. Well above it, the model is too sure of itself; well below,
    too shy.

    Args:
        forecast: A forecast; empty rows are left out.
        results: The ``result`` column of the same matches.

    Returns:
        The distance between the two, divided by the size that luck alone would
        give it: between -2 and 2 about 95 times out of 100 for an honest model.
    """
    complete = forecast.dropna()
    probabilities = complete[PROBABILITY_COLUMNS].to_numpy(dtype=float)
    penalties = -np.log(probabilities)  # what each of the three results would cost
    expected = (probabilities * penalties).sum(axis=1)
    variance = (probabilities * penalties**2).sum(axis=1) - expected**2
    real = score_forecast(complete, results)["log_loss"].to_numpy(dtype=float)
    return float((real - expected).sum() / math.sqrt(variance.sum()))


def verdicts(forecasts: Mapping[str, pd.DataFrame], matches: pd.DataFrame) -> pd.DataFrame:
    """Answer the three questions of the plan for each of the models judged.

    Args:
        forecasts: Those of :func:`final_forecasts`.
        matches: The match table, for the results.

    Returns:
        One row per model and question, with the ``value`` measured, the
        ``limit`` it had to respect (a minimum for the first question, a maximum
        for the other two, whatever the sign for the last) and whether it
        ``passed``.
    """
    needed = [*PROMISED_GAPS, _FREQUENCIES, _BOOKMAKERS]
    common = common_matches({name: forecasts[name] for name in needed})
    results = matches["result"]
    rps = {name: score_forecast(forecasts[name].loc[common], results)["rps"] for name in needed}
    rows: list[tuple[str, str, float, float, bool]] = []
    for name, promised in PROMISED_GAPS.items():
        gain, error = paired_difference(rps[_FREQUENCIES], rps[name])
        least = TOLERANCE * error
        rows.append((name, "gain over the frequencies", gain, least, gain >= least))
        gap, error = paired_difference(rps[name], rps[_BOOKMAKERS])
        most = promised + TOLERANCE * error
        rows.append((name, "gap from the bookmakers", gap, most, gap <= most))
        excess = overconfidence(forecasts[name].loc[common], results)
        rows.append((name, "overconfidence", excess, TOLERANCE, abs(excess) <= TOLERANCE))
    columns = ["model", "question", "value", "limit", "passed"]
    return pd.DataFrame(rows, columns=columns).set_index(["model", "question"])


def latest_recorded(record: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """The last forecast written down for each match before it was played.

    Args:
        record: The record of the forecasts (:mod:`seriea.record`), which only
            accepts matches not started yet.
        matches: The matches wanted, from the match table.

    Returns:
        A forecast with the index of ``matches``, without those never recorded.
    """
    names = ["season", "home_team", "away_team"]
    last = record.sort_values("made_at", kind="stable").drop_duplicates(names, keep="last")
    wanted = matches[names].astype(str).assign(match=matches.index)
    found = wanted.merge(last.astype(dict.fromkeys(names, str)), on=names)
    return found.set_index("match")[PROBABILITY_COLUMNS].astype(float).rename_axis(None)
