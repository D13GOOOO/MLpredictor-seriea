"""Forecasting the next round: the models applied to matches still to be played.

The backtest (:mod:`seriea.evaluation.backtest`) forecasts matches whose result
we already know, pretending not to. Here nobody knows it yet. Everything else
is the same on purpose: the same models, with the same settings, learning
from the same kind of information. A test checks that a match gets here
exactly the probabilities the backtest would give it, so the scores of
``seriea evaluate`` say how good these forecasts are.

**Which model.** The best of those that do not need the match's own odds, the
past-odds model (:mod:`seriea.models.past_odds`) with its draws put right
(:mod:`seriea.models.calibration`), corrected for the missing regulars
(:mod:`seriea.models.absences`) as well as the moment allows:

* once the squads are announced, about an hour before kick-off, with those;
* before, with the squads of each side's last match;
* with neither, the forecast is left as it is.

The bookmakers' forecast stands beside ours when their odds are out.

**When.** A round may run from Friday to Monday, across two of the weeks by
which the models refit the strengths. On Thursday nobody knows Sunday's
results, so every match of the round is forecast with the strengths of the
week of its first one.
"""

from __future__ import annotations

import pandas as pd

from seriea.context.absences import MISSING_COLUMNS, add_absences
from seriea.evaluation.backtest import Model, Prepared, hide_results
from seriea.forecasts import PROBABILITY_COLUMNS
from seriea.models.absences import ABSENCE_WEIGHTS, SQUAD_WEIGHTS, AbsencesModel
from seriea.models.bookmakers import BookmakerModel, odds_columns
from seriea.models.calibration import calibrated_past_odds
from seriea.models.dixon_coles import RHO_COLUMN
from seriea.models.poisson import GOAL_COLUMNS

MAX_ROUND_LENGTH = pd.Timedelta(days=4)
"""A match of the round further than this from the first one was postponed."""

BOOKMAKER_COLUMNS = ["bookmakers_home", "bookmakers_draw", "bookmakers_away"]
"""The bookmakers' probabilities in the table of :func:`forecast_round`."""

_MATCH = ["season", "home_team", "away_team"]


class SeasonOverError(ValueError):
    """There is no match left to forecast in the fixture list."""


def next_round(fixtures: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """The matches of the next round, sorted by kick-off.

    That is, the round of the first match still to start, without those
    already started or postponed to another time, and with any match of an
    older round that is recovered in the same days.

    Args:
        fixtures: The fixture list (:mod:`seriea.data.fixtures`).
        now: The current moment, with its time zone.

    Raises:
        SeasonOverError: If every match has been played.
    """
    coming = fixtures[~fixtures["finished"] & (fixtures["kickoff"] > now)].sort_values("kickoff")
    if coming.empty:
        raise SeasonOverError(
            "The fixture list has no match left to play: run `seriea update` when the "
            "calendar of the next season is out"
        )
    first = coming.iloc[0]
    near: pd.DataFrame = coming[coming["kickoff"] <= first["kickoff"] + MAX_ROUND_LENGTH]
    end = near.loc[near["round"] == first["round"], "kickoff"].max()
    chosen: pd.DataFrame = near[near["kickoff"] <= end].reset_index(drop=True)
    return chosen


def unknown_results(matches: pd.DataFrame, fixtures: pd.DataFrame) -> pd.DataFrame:
    """The matches that are over but not yet in the match table.

    The sources are not updated at the same time. A forecast made without
    these results is valid, only a little older than it looks.
    """
    known = pd.MultiIndex.from_frame(matches[_MATCH].astype(str))
    listed = pd.MultiIndex.from_frame(fixtures[_MATCH].astype(str))
    return fixtures[fixtures["finished"] & ~listed.isin(known)]


def forecast_round(
    matches: pd.DataFrame,
    fixtures: pd.DataFrame,
    lineups: pd.DataFrame | None = None,
    announced: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Forecast matches still to be played.

    Args:
        matches: The match table, with every match played so far.
        fixtures: The matches to forecast, from :func:`next_round`.
        lineups: The table of past line-ups (:mod:`seriea.data.lineups`), if
            there is one.
        announced: The squads just announced, in the same format.

    Returns:
        A copy of ``fixtures`` with, for each match: our probabilities
        (``p_home``, ``p_draw``, ``p_away``); the bookmakers', empty until
        their odds are out; the share of missing regulars of each side
        (``home_missing``, ``away_missing``); and ``squads``, where that share
        was read: ``"announced"``, ``"last match"`` or ``"unknown"``.
        The goals each side is expected to score and the dependence between
        low scores (``low_score_rho``) are there too: they give the
        probability of every score (:mod:`seriea.models.scores`), as the goals
        model sees it before the corrections of the three probabilities.
    """
    base = calibrated_past_odds()
    bookmakers = BookmakerModel("avg")
    table = base.add_features(with_fixtures(matches, fixtures))
    coming = table.index[len(matches) :]
    season = fixtures["season"].iloc[0]
    base.fit(table[table["season"] < season])

    def forecast(model: Model, features: pd.DataFrame) -> pd.DataFrame:
        found = Prepared(model).predict(hide_results(features.loc[coming]))
        return found.set_axis(fixtures.index)

    ours, theirs = forecast(base, table), forecast(bookmakers, table)
    missing = pd.DataFrame(float("nan"), index=fixtures.index, columns=list(MISSING_COLUMNS))
    squads = pd.Series("unknown", index=fixtures.index)
    if lineups is not None:
        # The shares only look back within the season: no need for the others.
        current = table[table["season"] == season]
        features = add_absences(current, lineups)
        known = _known(features.loc[coming], fixtures.index)
        ours = forecast(AbsencesModel(base, ABSENCE_WEIGHTS[base.name], lineups), features)
        missing = missing.where(~known, _values(features.loc[coming], fixtures.index))
        squads = squads.where(~known, "last match")
        if announced is not None and not announced.empty:
            together = pd.concat([lineups, announced], ignore_index=True)
            features = add_absences(current, together, "today")
            known = _known(features.loc[coming], fixtures.index)
            for model, table_of in ((base, ours), (bookmakers, theirs)):
                weight = SQUAD_WEIGHTS[model.name]
                corrected = forecast(AbsencesModel(model, weight, together, "today"), features)
                table_of.loc[known] = corrected[known]
            missing = missing.where(~known, _values(features.loc[coming], fixtures.index))
            squads = squads.where(~known, "announced")

    return fixtures.assign(
        **{name: ours[name] for name in PROBABILITY_COLUMNS},
        **{
            name: theirs[column]
            for name, column in zip(BOOKMAKER_COLUMNS, PROBABILITY_COLUMNS, strict=True)
        },
        **{name: missing[name] for name in MISSING_COLUMNS},
        squads=squads,
        **{name: table.loc[coming, name].to_numpy() for name in (*GOAL_COLUMNS, RHO_COLUMN)},
    )


def with_fixtures(matches: pd.DataFrame, fixtures: pd.DataFrame) -> pd.DataFrame:
    """The match table with the fixtures at the end, everything about their outcome empty."""
    new = pd.RangeIndex(matches.index.max() + 1, matches.index.max() + 1 + len(fixtures))
    table = matches.reindex(matches.index.append(new))
    for column in fixtures.columns.intersection(matches.columns):
        table.loc[new, column] = fixtures[column].to_numpy()
    # One date for the whole round (see the module's description).
    table.loc[new, "date"] = fixtures["kickoff"].min().tz_localize(None).normalize()
    # Without odds the columns may be missing altogether.
    return table.reindex(columns=table.columns.union(odds_columns("avg"), sort=False))


def _known(features: pd.DataFrame, index: pd.Index) -> pd.Series:
    """Which matches have a value for both sides: only those are corrected."""
    return _values(features, index).notna().all(axis=1)


def _values(features: pd.DataFrame, index: pd.Index) -> pd.DataFrame:
    """The shares of missing regulars, with the index of the fixtures."""
    return features[list(MISSING_COLUMNS)].set_axis(index)
