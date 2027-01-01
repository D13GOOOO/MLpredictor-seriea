"""The ``seriea`` command, used from a terminal.

Installing the project creates a ``seriea`` command (it is declared in
``pyproject.toml`` under ``[project.scripts]``). This module defines what that
command understands. It is a thin layer: it reads the options the user typed,
calls the functions that do the real work elsewhere in the package, and prints
the outcome. No data logic lives here.

Examples::

    seriea update                     # download/refresh all seasons and rebuild the table
    seriea update --from 2010-11      # only from 2010-11 onwards
    seriea update --refresh           # ignore the download cache
    seriea info                       # what is in the table, season by season
    seriea ratings                    # current Elo ratings of the teams
    seriea evaluate                   # backtest the models, compare with the bookmakers
    seriea evaluate --odds avg_close  # same, against the closing odds
    seriea tune-elo                   # search the best Elo settings (about a minute)
    seriea tune-recency               # search how fast old matches should fade
    seriea tune-poisson               # search the Poisson model's window and ridge
    seriea tune-dixon-coles           # search the Dixon-Coles settings, half-life included
    seriea tune-xg                    # how much the strengths should learn from chances, not goals
    seriea tune-xg-forward            # the same on the real xG, choosing again before every season
    seriea features                   # build the feature table, for the machine learning models
    seriea features --check           # and verify that no feature looks ahead
    seriea select-context             # which context features clearly help, on past seasons
    seriea tune-market                # does the model add anything to the bookmakers' odds?
    seriea predict                    # forecast the next round
    seriea predict --squads           # the same an hour before kick-off, with the announced squads
    seriea simulate                   # the title, top four and relegation odds
    seriea evaluate-simulation        # were past simulations right?
    seriea tune-drift                 # how much strengths change during a season
    seriea final-check                # judge the final models on the sealed matches, in May 2027
    seriea import-lineups FOLDER      # past line-ups, from a dataset you downloaded (research)
    seriea -v update                  # same as update, with detailed log messages

Each sub-command (``update``, ``info``, ``evaluate``...) is handled by a ``cmd_*`` function that
returns the program's *exit code*: 0 for success, anything else for failure,
as is customary for command-line programs.
"""

from __future__ import annotations

import argparse
import logging
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import pandas as pd

from seriea import __version__
from seriea.context import CONTEXT_GROUPS, add_context
from seriea.context.absences import MISSING_COLUMNS, add_absences
from seriea.data import load_matches, update_matches
from seriea.data.cups import FIRST_SEASON as FIRST_CUP_SEASON
from seriea.data.cups import load_cup_matches, update_cup_matches
from seriea.data.fixtures import CREDIT, load_fixtures, update_fixtures
from seriea.data.fixtures import KEY_VARIABLE as FIXTURES_KEY_VARIABLE
from seriea.data.football_data import FIRST_SEASON, DataFormatError
from seriea.data.http import DownloadError
from seriea.data.lineups import (
    KEY_VARIABLE,
    MATCH_COLUMNS,
    announced_squads,
    import_research_lineups,
    load_lineups,
    update_lineups,
)
from seriea.data.squads import FIRST_SEASON as FIRST_SQUAD_SEASON
from seriea.data.squads import load_squads, update_squads
from seriea.data.summary import season_overview
from seriea.data.validation import DataValidationError
from seriea.data.weather import load_weather, update_weather
from seriea.evaluation import final_check, holdout
from seriea.evaluation.backtest import BacktestError, Model, Prepared, walk_forward
from seriea.evaluation.metrics import calibration_table, paired_difference
from seriea.evaluation.report import (
    common_matches,
    compare_models,
    compare_over_under,
    scores_by_season,
)
from seriea.evaluation.selection import (
    MARKET_WEIGHTS,
    compare_feature_groups,
    compare_market_weights,
    gain_over,
    is_selected,
)
from seriea.evaluation.tuning import (
    DEFAULT_GRID,
    DIXON_COLES_GRID,
    EXPECTED_GOALS_GRID,
    POISSON_GRID,
    RECENCY_GRID,
    TEST_SEASONS_START,
    TUNING_SEASONS,
    XG_CHOICE_SEASONS,
    XG_FORWARD_GRID,
    choose_season_by_season,
    elo_defaults,
    expected_goals_defaults,
    expected_goals_scores,
    goals_defaults,
    rank_of_defaults,
    tune_elo,
    tune_expected_goals,
    tune_poisson,
)
from seriea.features.table import (
    GROUPS,
    build_features,
    columns_looking_ahead,
    coverage,
    days_to_check,
    load_sources,
    save_features,
)
from seriea.models.absences import ABSENCE_WEIGHTS, SQUAD_WEIGHTS, AbsencesModel
from seriea.models.baselines import FrequencyModel, UniformModel
from seriea.models.bookmakers import (
    ODDS_SOURCES,
    OVER_UNDER_SOURCES,
    BookmakerModel,
    implied_over_probability,
)
from seriea.models.calibration import calibrated_past_odds, two_speed_with_elo
from seriea.models.dixon_coles import DixonColesModel
from seriea.models.elo import EloModel
from seriea.models.expected_goals import ExpectedGoalsModel
from seriea.models.market import MARKET_SOURCES, MarketModel
from seriea.models.past_odds import PastOddsModel
from seriea.models.poisson import PoissonModel, over_forecast
from seriea.models.two_speed import TwoSpeedModel
from seriea.ratings.elo import final_ratings
from seriea.record import RecordError, load_record, record_forecasts
from seriea.seasons import Season
from seriea.simulation.backtest import (
    BACKTEST_SIMULATIONS,
    backtest_simulation,
    event_calibration,
    simulation_report,
    tune_drift,
)
from seriea.simulation.season import SIMULATIONS, WEEKLY_DRIFT, simulate_rest
from seriea.tables import forecast_table, season_table
from seriea.teams import UnknownTeamError
from seriea.upcoming import SeasonOverError, forecast_round, next_round, unknown_results
from seriea.web import server

log = logging.getLogger("seriea")


class MissingKeyError(RuntimeError):
    """A command needs a key that is not in the environment."""


_EXPECTED_ERRORS = (
    BacktestError,
    DataFormatError,
    DataValidationError,
    DownloadError,
    FileNotFoundError,
    MissingKeyError,
    RecordError,
    SeasonOverError,
    UnknownTeamError,
    server.WebAppError,
)
"""Errors that can happen in normal use and whose message explains them well.

For these, the command prints the message alone and exits with code 1. Any
other error is not caught: it signals a bug, and the full traceback that
Python prints is exactly what is needed to find it.
"""


def _season(text: str) -> Season:
    """Turn a season typed on the command line (e.g. ``2010-11``) into a :class:`Season`.

    ``argparse`` calls this for the ``--from`` and ``--to`` options. Raising
    ``ArgumentTypeError`` makes it print a clean usage error instead of a
    traceback.
    """
    try:
        return Season.parse(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _positive(text: str) -> int:
    """Read a whole number above zero from the command line."""
    if not text.isdecimal() or int(text) == 0:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number above zero")
    return int(text)


def cmd_update(args: argparse.Namespace) -> int:
    """``seriea update``: download what is needed and rebuild the match table.

    After the matches it downloads the weather at each of them (see
    :mod:`seriea.data.weather`): one request per stadium, about a minute the
    first time, and only for the new matches afterwards.
    Then the matches the clubs played in the European cups, the Coppa Italia
    and the Supercoppa (see :mod:`seriea.data.cups`): a few hundred articles
    of Wikipedia the first time, about fifteen minutes, and only those of
    the running season afterwards. Last, the summer squad changes of every
    club (see :mod:`seriea.data.squads`), from Italian Wikipedia: twenty
    articles a season, about ten minutes the first time. The forecasts use none
    of these three: if a source is down, the update says so and goes on.

    Two more steps need a free key each, and are skipped without it. With
    ``FOOTBALL_DATA_ORG_KEY``, the fixture list of the season and the odds of
    the coming matches (see :mod:`seriea.data.fixtures`), which ``seriea
    predict`` needs. With ``HIGHLIGHTLY_KEY``, the line-ups
    of the current season follow (see :mod:`seriea.data.lineups`), as many as
    a day's free quota allows: the first times, run it on a few days in a row.
    """
    matches = update_matches(args.first, args.last, refresh=args.refresh)
    seasons = matches["season"].nunique()
    print(f"OK: {len(matches)} matches across {seasons} seasons.")
    cup_seasons = Season.span(max(args.first, FIRST_CUP_SEASON), args.last or Season.current())
    # Each season's squad changes need the scorers of the season before.
    first_squads = max(Season(args.first.start_year + 1), FIRST_SQUAD_SEASON)
    squad_seasons = Season.span(first_squads, args.last or Season.current())
    _update_side_source("weather", lambda: update_weather(matches, refresh=args.refresh))
    _update_side_source(
        "cup matches",
        lambda: update_cup_matches(cup_seasons, matches=matches, refresh=args.refresh),
    )
    _update_side_source(
        "summer squad changes",
        lambda: update_squads(squad_seasons, matches=matches, refresh=args.refresh),
    )
    season = Season.current()
    key = os.environ.get(FIXTURES_KEY_VARIABLE, "").strip()
    if key:
        fixtures = update_fixtures(season, key)
        left = int((~fixtures["finished"]).sum())
        print(f"OK: fixtures of {season}, {left} matches still to be played. {CREDIT}.")
    else:
        print(f"SKIPPED: fixtures of the season ({FIXTURES_KEY_VARIABLE} is not set).")
    key = os.environ.get(KEY_VARIABLE, "").strip()
    if key:
        lineups = update_lineups(season, key)
        found = _count_matches(lineups[lineups["season"] == str(season)])
        print(f"OK: line-ups of {found} matches of {season}.")
    else:
        print(f"SKIPPED: line-ups of the current season ({KEY_VARIABLE} is not set).")
    return 0


def _update_side_source(name: str, update: Callable[[], pd.DataFrame]) -> None:
    """Update a table the forecasts do not use, going on if its source is down.

    The weather, the cup matches and the transfers were tried and did not
    improve the forecasts (``docs/context.md``): only the feature table and the
    study of the context read them. A site that does not answer must not keep
    the fixtures and the line-ups from being downloaded. What was saved before
    stays as it was.

    Args:
        name: What the table holds, for the message.
        update: The function that downloads and saves it.
    """
    try:
        print(f"OK: {name}, {len(update())} rows.")
    except DownloadError as error:
        print(
            f"NOT UPDATED: {name}. The forecasts do not need it, and the next update "
            f"will try again.\n  {error}"
        )


def _count_matches(lineups: pd.DataFrame) -> int:
    """How many matches a table of line-ups covers."""
    return len(lineups[list(MATCH_COLUMNS)].drop_duplicates())


def cmd_import_lineups(args: argparse.Namespace) -> int:
    """``seriea import-lineups``: read the past line-ups from the research dataset.

    The dataset (``transfermarkt-datasets``, CC0) is only used to evaluate the
    correction for the missing regulars on past seasons; ``docs/players.md``
    says where to download its files.
    """
    count = _count_matches(import_research_lineups(args.folder))
    print(f"OK: line-ups of {count} {'match' if count == 1 else 'matches'}.")
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    """``seriea predict``: forecast the next round.

    It uses the data of the last ``seriea update``. With ``--squads`` it also
    asks Highlightly for the squads of the matches that start within two
    hours, which make the forecast clearly better (``docs/players.md``).
    Every forecast is added to the record (:mod:`seriea.record`).
    It takes less than a minute: the model walks through the whole history,
    exactly as in the backtest.
    """
    matches = load_matches()
    fixtures = load_fixtures()
    coming = next_round(fixtures, pd.Timestamp.now(tz="UTC"))
    announced = None
    if args.squads:
        key = os.environ.get(KEY_VARIABLE, "").strip()
        if not key:
            raise MissingKeyError(f"--squads needs your Highlightly key in {KEY_VARIABLE}")
        announced = announced_squads(Season.parse(coming["season"].iloc[0]), key)
    try:
        lineups = load_lineups()
    except FileNotFoundError:
        lineups = None
    forecast = forecast_round(matches, coming, lineups, announced)
    made_at = pd.Timestamp.now(tz="UTC")

    number = coming["round"].mode().iloc[0]
    print(f"Round {number}, Italian time. 1 = home win, X = draw, 2 = away win.\n")
    print(forecast_table(forecast).to_string(index=False))
    if forecast["bookmakers_home"].isna().all():
        print("\nThe bookmakers' odds are not out yet: they come a few days before the round.")
    if (forecast["squads"] == "unknown").all():
        print(
            "\nThe missing regulars are not known (docs/players.md): "
            "the forecast does not count them."
        )
    else:
        print(
            "\nmissing: share of the recent minutes of each side played by those not in the\n"
            "squad, read in the squads announced for the match or, before that, in the last ones."
        )
    _print_unknown_results(matches, fixtures)
    print(f"\n{CREDIT}. Odds: football-data.co.uk.")
    # Last, so that the forecasts are shown even if they cannot be recorded.
    recorded = record_forecasts(forecast, made_at)
    print(f"{recorded} forecasts recorded in data/forecasts.csv, before kick-off.")
    return 0


def cmd_simulate(args: argparse.Namespace) -> int:
    """``seriea simulate``: how the season may end, from thousands of simulated ones.

    It uses the data of the last ``seriea update`` and takes about a minute
    (see :mod:`seriea.simulation.season`).
    """
    matches, fixtures = load_matches(), load_fixtures()
    odds = simulate_rest(matches, fixtures, pd.Timestamp.now(tz="UTC"), args.simulations)
    summary = odds.summary()
    left = len(fixtures) - int(summary["played"].sum()) // 2
    print(
        f"{fixtures['season'].iloc[0]}: {left} matches still to be played, "
        f"{args.simulations} simulated seasons.\n"
    )
    print(season_table(summary).to_string())
    print(
        "\nfinal points: the average, and the range that holds 80% of the simulated seasons.\n"
        "The chances are about places in the table, as decided on the pitch; "
        '"-" means in no simulated season.'
    )
    _print_unknown_results(matches, fixtures)
    print(f"\n{CREDIT}. Odds: football-data.co.uk.")
    return 0


def cmd_web(args: argparse.Namespace) -> int:
    """``seriea web``: the forecasts, the season and the teams in a browser.

    It serves the pages to this computer only, until it is stopped with
    Ctrl+C (see :mod:`seriea.web`).
    """
    print(f"The web app is at http://127.0.0.1:{args.port} (Ctrl+C to stop it)", flush=True)
    server.run(args.port)
    return 0


def _finished_seasons(args: argparse.Namespace, matches: pd.DataFrame) -> list[str]:
    """The seasons asked for that are over: only those can be judged."""
    sizes = matches.groupby("season").agg(size=("date", "size"), teams=("home_team", "nunique"))
    complete = set(sizes.index[sizes["size"] == sizes["teams"] * (sizes["teams"] - 1)])
    asked = Season.span(args.first, args.last or _latest_season(matches))
    seasons = [str(season) for season in asked if str(season) in complete]
    if not seasons:
        raise BacktestError("None of the seasons asked for is over")
    return seasons


def cmd_evaluate_simulation(args: argparse.Namespace) -> int:
    """``seriea evaluate-simulation``: judge the simulations of past seasons.

    Every season is simulated from six moments, each time knowing only the
    matches played before (see :mod:`seriea.simulation.backtest`).
    """
    matches = _load_unsealed_matches()
    seasons = _finished_seasons(args, matches)
    found = backtest_simulation(matches, seasons, simulations=args.simulations)
    print(
        f"{seasons[0]} to {seasons[-1]}, simulated from six moments of each season.\n"
        "crps: average error on the final points, in points. inside_80: how often the final\n"
        "points fell in the 80% range. The others are log losses. Lower is better, but for\n"
        "inside_80, which should be 0.80.\n"
    )
    _print_table(simulation_report(found))
    print("\nThe error on the final points, by share of the season already played:\n")
    _print_table(found.pivot_table(index="share", columns="model", values="crps"), 2)
    print("\nTitle, top four and relegation: predicted against observed frequency:\n")
    _print_table(event_calibration(found), 3)
    return 0


def cmd_tune_drift(args: argparse.Namespace) -> int:
    """``seriea tune-drift``: how much strengths change during a season."""
    matches = _load_unsealed_matches()
    seasons = _finished_seasons(args, matches)
    _print_table(tune_drift(matches, seasons, simulations=args.simulations))
    print(f"\nThe simulation uses {WEEKLY_DRIFT} (docs/simulation.md).")
    return 0


def _print_unknown_results(matches: pd.DataFrame, fixtures: pd.DataFrame) -> None:
    """Warn if matches already played are missing from the match table."""
    late = unknown_results(matches, fixtures)
    if len(late):
        print(
            f"\nNOTE: {len(late)} matches already played are not in the match table yet, and "
            "the forecast\ndoes not know their results. Run `seriea update` again."
        )


def cmd_info(args: argparse.Namespace) -> int:
    """``seriea info``: print an overview of the match table, one line per season."""
    matches = load_matches()
    first, last = matches["date"].min(), matches["date"].max()
    print(f"{len(matches)} matches, {first:%Y-%m-%d} to {last:%Y-%m-%d}\n")
    _print_table(season_overview(matches), 2)
    return 0


def cmd_features(args: argparse.Namespace) -> int:
    """``seriea features``: build and save the feature table (see :mod:`seriea.features.table`).

    It takes about a minute, nearly all for the forecasts of the two models.
    With ``--check`` the table is built again three times, each time with
    everything from a certain day onwards replaced by nonsense, to verify
    that no feature looks ahead; the exit code is 1 if one does.

    The sealed matches (:mod:`seriea.evaluation.holdout`) are in the table
    like the others: computing their features judges no model, and the
    coming matches need them.
    """
    matches, sources = load_matches(), load_sources()
    features = build_features(matches, sources)
    save_features(matches, features)
    print(f"OK: {len(matches)} matches, {features.shape[1]} features.\n")
    print("The groups, and the share of their values that is known:\n")
    _print_table(_feature_overview(matches, features), 2)
    left_out = [name for name in GROUPS if name not in sources.available_groups()]
    if left_out:
        needed = sorted({str(GROUPS[name].needs) for name in left_out})
        print(f"\nLeft out: {', '.join(left_out)}. Tables never built: {', '.join(needed)}.")
    if not args.check:
        return 0

    print()
    found = False
    for day in days_to_check(matches):
        ahead = columns_looking_ahead(matches, sources, day, features)
        found |= bool(ahead)
        verdict = f"THESE LOOK AHEAD: {', '.join(ahead)}" if ahead else "no feature looks ahead"
        print(f"Nonsense from {day:%Y-%m-%d} onwards: {verdict}.")
    return int(found)


def _feature_overview(matches: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """One row per group: when it is known, how much of it in each period, and what it is."""
    shares = coverage(matches, features)
    seasons = [str(season) for season in shares.columns]
    (first, last), test, latest = TUNING_SEASONS, TEST_SEASONS_START, seasons[-1]
    periods = {
        f"before {first}": [s for s in seasons if Season.parse(s) < first],
        f"{first} to {last}": [s for s in seasons if first <= Season.parse(s) <= last],
        f"from {test}": [s for s in seasons if Season.parse(s) >= test],
        latest: [latest],
    }
    groups = [GROUPS[str(name)] for name in shares.index]
    return pd.DataFrame(
        {
            "known": [str(group.known) for group in groups],
            **{
                period: shares.loc[:, chosen].mean(axis=1).to_numpy()
                for period, chosen in periods.items()
                if chosen
            },
            "what": [group.about for group in groups],
        },
        index=shares.index,
    )


def cmd_ratings(args: argparse.Namespace) -> int:
    """``seriea ratings``: print the current Elo ranking of the teams in the latest season."""
    matches = load_matches()
    table = final_ratings(matches)
    latest = matches.iloc[-1]
    print(f"Elo ratings after {latest['date']:%Y-%m-%d} ({latest['season']}):\n")
    print(table.round(0).astype({"elo": int}).to_string())
    return 0


def _print_table(table: pd.DataFrame, decimals: int = 4) -> None:
    """Print a whole table, with numbers rounded to ``decimals`` places.

    By default pandas abbreviates wide or long tables with "..."; here we want
    to see every row and column, so we lift those limits for this print only.
    """
    with pd.option_context(
        *("display.max_rows", None, "display.max_columns", None),
        *("display.width", 200, "display.max_colwidth", None),
    ):
        print(table.round(decimals))


def _load_unsealed_matches() -> pd.DataFrame:
    """Load the match table without the sealed matches, saying how many were left out.

    Every command that evaluates or tunes models starts here, so that the
    sealed final check (see :mod:`seriea.evaluation.holdout`) cannot be
    looked at by accident.
    """
    matches = load_matches()
    unsealed = holdout.seal(matches)
    left_out = len(matches) - len(unsealed)
    if left_out:
        start = holdout.HOLDOUT_START
        print(
            f"{left_out} matches from {start.day} {start:%B %Y} onwards are sealed "
            "for the final check and left out.\n"
        )
    return unsealed


def _latest_season(matches: pd.DataFrame) -> Season:
    """The season of the most recent match in the table."""
    return Season.parse(str(matches["season"].iloc[-1]))


def cmd_evaluate(args: argparse.Namespace) -> int:
    """``seriea evaluate``: backtest every model and compare them on the same matches.

    The models are the two baselines (uniform, historical frequencies), the
    Elo model, the goals models (Poisson, Dixon-Coles, expected goals,
    two-speed and past-odds, which learns from the odds of earlier matches),
    the last two calibrated (:mod:`seriea.models.calibration`) and the
    bookmakers. Each is trained only on the seasons before the one it
    forecasts, or for the goals models on the weeks before (see
    :mod:`seriea.evaluation.backtest`). Four tables follow: the overall
    comparison, the RPS season by season, the calibration of the Elo and goals
    models, and the goals models' forecasts of more than 2.5 goals against the
    bookmakers' over/under odds. Last, apart, the model + market track (see
    :mod:`seriea.models.market`). It takes a few minutes on the full table.
    """
    matches = _load_unsealed_matches()
    seasons = Season.span(args.first, args.last or _latest_season(matches))
    bookmakers = BookmakerModel(args.odds)
    goals_models = [
        PoissonModel(),
        DixonColesModel(),
        ExpectedGoalsModel(),
        TwoSpeedModel(),
        PastOddsModel(),
    ]
    # The goals models' pre-match expected goals take most of the time and are
    # needed twice, for the results and for the over/under: compute them once.
    tables = {model.name: model.add_features(matches) for model in goals_models}
    over = {name: over_forecast(table) for name, table in tables.items()}
    # The calibrated models start from the same expected goals; one needs Elo too.
    past_odds, with_elo = calibrated_past_odds(), two_speed_with_elo()
    tables[past_odds.name] = tables[past_odds.base.name]
    tables[with_elo.name] = EloModel().add_features(tables[with_elo.base.name])
    prepared: list[Model] = [*goals_models, past_odds, with_elo]
    simple: list[Model] = [UniformModel(), FrequencyModel(), EloModel()]
    forecasts = {
        **{model.name: walk_forward(matches, model, seasons) for model in simple},
        **{
            model.name: walk_forward(tables[model.name], Prepared(model), seasons)
            for model in prepared
        },
        bookmakers.name: walk_forward(matches, bookmakers, seasons),
    }
    lineups = _load_lineups()
    if lineups is not None:
        forecasts |= _corrected(prepared, ABSENCE_WEIGHTS, tables, lineups, seasons, "last")

    common = common_matches(forecasts)
    print(
        f"Walk-forward backtest, {seasons[0]} to {seasons[-1]}: "
        f"{len(common)} matches forecast by every model.\n"
        "Lower is better for every score. rps_vs_reference is the gap from the "
        f"{bookmakers.name}:\na gap smaller than about two standard errors could be luck.\n"
    )
    _print_table(compare_models(forecasts, matches, reference=bookmakers.name))
    print("\nRanked probability score by season:\n")
    _print_table(scores_by_season(forecasts, matches))
    for name in ("elo", *(model.name for model in prepared)):
        print(f"\nCalibration of the {name} model (predicted vs observed frequency):\n")
        _print_table(calibration_table(forecasts[name].loc[common], matches["result"]), 3)

    # The goals models forecast goals too, from the same expected goals.
    test = matches.loc[common]
    over_source = args.odds if args.odds in OVER_UNDER_SOURCES else "avg"
    over = {name: forecast.loc[common] for name, forecast in over.items()}
    over[f"bookmakers ({over_source})"] = implied_over_probability(test, over_source)
    print("\nMore than 2.5 goals: the goals models against the over/under odds:\n")
    _print_table(compare_over_under(over, matches))
    if lineups is not None:
        tables[bookmakers.name] = matches
        models = [*prepared, bookmakers]
        with_squads = _corrected(models, SQUAD_WEIGHTS, tables, lineups, seasons, "today")
        plain = {m.name: forecasts[m.name] for m in models if m.name in SQUAD_WEIGHTS}
        print(
            "\nAn hour before kick-off, with the squads just published (reported apart: "
            "the early odds do not know them, --odds avg_close does):\n"
        )
        _print_table(
            compare_models(
                {**plain, bookmakers.name: forecasts[bookmakers.name], **with_squads},
                matches,
                reference=bookmakers.name,
            )
        )
    _evaluate_market_track(matches, seasons, args.odds)
    return 0


def cmd_final_check(args: argparse.Namespace) -> int:
    """``seriea final-check``: judge the final models on the sealed matches, once.

    The plan, written before the first of those matches was played, is in
    ``docs/final-check.md``; the work is done by
    :mod:`seriea.evaluation.final_check`. Until every match of the season is in
    the table it stops with an explanation and shows no score.

    First come the verdicts, then what is only described: every model side by
    side, the forecasts of the last hour, those written down before the
    matches, and the simulation of the season as it stood at the seal.
    """
    matches, season = load_matches(), final_check.FINAL_SEASON
    opened = final_check.open_seal(matches, season)
    lineups, record = load_lineups(), load_record()
    forecasts = final_check.final_forecasts(matches, lineups, opened, season)
    sealed = matches.loc[opened]

    found = final_check.verdicts(forecasts, matches)
    decides = next(iter(final_check.PROMISED_GAPS))
    passed = bool(found["passed"].xs(decides, level="model").all())
    print(
        f"The sealed final check: {len(opened)} matches, "
        f"{sealed['date'].min():%Y-%m-%d} to {sealed['date'].max():%Y-%m-%d}.\n\n"
        f"{'PASSED' if passed else 'NOT PASSED'}, as decided by {decides}.\n"
        "The gain must be at least the limit, the gap at most; the overconfidence can\n"
        "be as far from zero as the limit, on either side (docs/final-check.md).\n"
    )
    _print_table(found)

    early, closing = BookmakerModel("avg").name, BookmakerModel("avg_close").name
    last_hour = {name for name in forecasts if name.endswith("+ squads")} | {closing}
    days_before = {name: table for name, table in forecasts.items() if name not in last_hour}
    print("\nDays before the matches, every model:\n")
    _print_table(compare_models(days_before, matches, reference=early))

    reference = closing if closing in forecasts else early
    an_hour_before = {name: forecasts[name] for name in forecasts if name in last_hour}
    an_hour_before[reference] = forecasts[reference]
    shares = add_absences(matches, lineups, "today").loc[opened, list(MISSING_COLUMNS)]
    print(
        "\nAn hour before kick-off, with the squads just published, known for "
        f"{int(shares.notna().all(axis=1).sum())} matches:\n"
    )
    _print_table(compare_models(an_hour_before, matches, reference=reference))

    written = final_check.latest_recorded(record, sealed)
    print(f"\nForecasts written down before the matches: {len(written)} of {len(opened)}.\n")
    if len(written):
        compared = {"written down": written, decides: forecasts[decides], early: forecasts[early]}
        _print_table(compare_models(compared, matches, reference=early))

    in_season = matches["season"] == season
    share = 1 - len(opened) / int(in_season.sum())
    simulated = backtest_simulation(matches, [season], [share], args.simulations)
    print("\nThe final table, as simulated when the seal began:\n")
    _print_table(simulation_report(simulated)[["crps", "inside_80"]])
    return 0


def _load_lineups() -> pd.DataFrame | None:
    """The table of line-ups, or ``None``, saying so, if it was never built."""
    try:
        return load_lineups()
    except FileNotFoundError:
        print("No line-ups: the corrections for the missing regulars are not evaluated.\n")
        return None


def _corrected(
    models: Sequence[Model],
    weights: Mapping[str, float],
    tables: Mapping[str, pd.DataFrame],
    lineups: pd.DataFrame,
    seasons: Sequence[Season],
    squad: str,
) -> dict[str, pd.DataFrame]:
    """Forecasts of the models corrected for the missing regulars.

    Args:
        models: The models to correct; those without a tested weight are left
            out.
        weights: The weights, by the model's name.
        tables: The match table with the features of each model, by its name.
        lineups: The table of line-ups.
        seasons: The seasons to forecast.
        squad: ``"last"`` or ``"today"`` (:mod:`seriea.context.absences`).
    """
    forecasts = {}
    for base in models:
        if base.name in weights:
            model = AbsencesModel(base, weights[base.name], lineups, squad)
            table = add_absences(tables[base.name], lineups, squad)
            forecasts[model.name] = walk_forward(table, Prepared(model), seasons)
    return forecasts


def _evaluate_market_track(matches: pd.DataFrame, seasons: Sequence[Season], odds: str) -> None:
    """Print the model + market track, apart from the models built on football data alone.

    The track's forecast (the market's expected goals, with the model's share
    chosen by ``seriea tune-market``) is compared with the bookmakers'
    probabilities it starts from.
    """
    source = odds if odds in MARKET_SOURCES else "avg"
    track = MarketModel(source=source)
    # The track reads the odds with the margin removed in proportion, so its
    # reference does too: the difference is then the translation into goals alone.
    reference = BookmakerModel(source, margin="proportional")
    forecasts = {model.name: walk_forward(matches, model, seasons) for model in (track, reference)}
    print(
        "\nModel + market track (reported apart: it uses the odds). "
        f"{track.name} against {reference.name}:\n"
    )
    _print_table(compare_models(forecasts, matches, reference=reference.name))


def _run_tuning(
    args: argparse.Namespace,
    search: Callable[[pd.DataFrame, Sequence[Season]], pd.DataFrame],
    defaults: Mapping[str, float | None],
    model: str,
) -> int:
    """Run a grid search and print the best combinations.

    Shared by every ``tune-*`` command, which differ only in the search they
    run. After the ranking, it says where the current ``defaults`` stand, if
    the grid contains them: a default far from the top would be worth
    changing.
    """
    matches = _load_unsealed_matches()
    seasons = Season.span(args.first, args.last)
    print(f"Backtesting the {model} model on {seasons[0]} to {seasons[-1]} with every setting...\n")
    table = search(matches, seasons)
    _print_table(table.head(args.top), 5)

    rank = rank_of_defaults(table, defaults)
    if rank is not None:
        print(f"\nThe current defaults rank {rank} of {len(table)}.")
    return 0


def cmd_tune_elo(args: argparse.Namespace) -> int:
    """``seriea tune-elo``: try many Elo rating settings and rank them.

    The method, and why it uses only seasons before 2015-16, is explained in
    :mod:`seriea.evaluation.tuning`.
    """
    return _run_tuning(
        args,
        lambda matches, seasons: tune_elo(matches, seasons, DEFAULT_GRID),
        elo_defaults(),
        "Elo",
    )


def cmd_tune_recency(args: argparse.Namespace) -> int:
    """``seriea tune-recency``: try many training windows and half-lives and rank them.

    The rating settings stay at their (already tuned) defaults; only how the
    model weighs past matches changes. A half-life of ``inf`` means no decay.
    """
    return _run_tuning(
        args,
        lambda matches, seasons: tune_elo(matches, seasons, RECENCY_GRID),
        elo_defaults(),
        "Elo",
    )


def cmd_tune_poisson(args: argparse.Namespace) -> int:
    """``seriea tune-poisson``: try many windows and ridges for the Poisson model and rank them.

    Each combination takes about ten seconds, so the whole grid a few minutes.
    """
    return _run_tuning(
        args,
        lambda matches, seasons: tune_poisson(matches, seasons, POISSON_GRID),
        goals_defaults(PoissonModel),
        "Poisson",
    )


def cmd_tune_dixon_coles(args: argparse.Namespace) -> int:
    """``seriea tune-dixon-coles``: try many windows, ridges and half-lives for Dixon-Coles.

    Each combination takes about fifteen seconds, so the whole grid about ten
    minutes.
    """
    return _run_tuning(
        args,
        lambda matches, seasons: tune_poisson(
            matches, seasons, DIXON_COLES_GRID, model=DixonColesModel
        ),
        goals_defaults(DixonColesModel),
        "Dixon-Coles",
    )


def cmd_tune_xg(args: argparse.Namespace) -> int:
    """``seriea tune-xg``: how much the strengths should learn from the chances created.

    Two steps, both fixed in advance in ``docs/xg.md``: rank every
    combination of share, half-life and ridge; then compare the current
    defaults, which are the winner of that search, with the Dixon-Coles
    model, and let the selection rule say whether to keep them. The tuning
    seasons have no xG, so shots on target stand in for it. About half
    an hour.
    """
    _run_tuning(
        args,
        lambda matches, seasons: tune_expected_goals(matches, seasons, EXPECTED_GOALS_GRID),
        expected_goals_defaults(),
        "expected goals",
    )
    seasons = Season.span(args.first, args.last)
    result = gain_over(
        holdout.seal(load_matches()), seasons, ExpectedGoalsModel(), DixonColesModel()
    )
    print(
        f"\nThe defaults score {result.rps:.5f}, Dixon-Coles {result.reference_rps:.5f}: "
        f"a gain of {result.gain:.5f} +/- {result.standard_error:.5f}."
    )
    verdict = "the chances help, keep them" if result.selected else "not enough to be kept"
    print(f"Verdict: {verdict}.")
    return 0


def cmd_tune_xg_forward(args: argparse.Namespace) -> int:
    """``seriea tune-xg-forward``: choose the expected goals settings on the real xG.

    The seasons with xG are test seasons, so the settings are chosen again
    before each of them, on the seasons before it only (see
    :func:`seriea.evaluation.tuning.choose_season_by_season`), and the
    forecasts put together this way are compared with the current defaults.
    The rule was fixed in ``docs/xg.md``. It backtests 198 combinations, one
    after the other: about two hours.
    """
    matches = _load_unsealed_matches()
    seasons = Season.span(args.first, args.last or _latest_season(matches))
    first = Season(args.first.start_year + XG_CHOICE_SEASONS)
    scores = expected_goals_scores(matches, seasons, XG_FORWARD_GRID)
    chosen, rps = choose_season_by_season(scores, matches["season"], first)
    names = list(XG_FORWARD_GRID)
    print(f"Settings chosen before each season, on the seasons from {args.first}:\n")
    _print_table(pd.DataFrame(chosen.tolist(), index=chosen.index, columns=names))

    defaults = expected_goals_defaults()
    combinations: list[object] = list(scores.columns)
    in_use = combinations.index(tuple(defaults[name] for name in names))
    current = scores.loc[rps.index].iloc[:, in_use]
    difference, error = paired_difference(rps, current)
    print(
        f"\nChosen season by season {rps.mean():.5f}, current defaults {current.mean():.5f}: "
        f"a gain of {-difference:.5f} +/- {error:.5f} on {len(rps)} matches."
    )
    winner = scores.columns[int(scores.mean().to_numpy().argmin())]
    best = ", ".join(f"{name} {value:g}" for name, value in zip(names, winner, strict=True))
    if is_selected(-difference, error):
        print(f"Verdict: choosing on the real xG helps; the best settings overall: {best}.")
    else:
        print("Verdict: choosing on the real xG does not clearly help, keep the defaults.")
    return 0


def cmd_select_context(args: argparse.Namespace) -> int:
    """``seriea select-context``: which groups of context features clearly help.

    Each group of :data:`~seriea.context.CONTEXT_GROUPS` is added to the
    Dixon-Coles model on its own and compared with the model without it, on
    the tuning seasons by default; the selection rule (see
    :mod:`seriea.evaluation.selection`) says which to keep. Each group costs
    one backtest of about a minute.
    """
    matches = add_context(
        _load_unsealed_matches(), load_weather(), load_cup_matches(), load_squads()
    )
    seasons = Season.span(args.first, args.last)
    print(
        f"Dixon-Coles with and without each group of context features, "
        f"{seasons[0]} to {seasons[-1]}.\n"
        "rps_gain > 0 means the group helps; it is selected if the gain is at least "
        "one standard error.\n"
    )
    _print_table(compare_feature_groups(matches, seasons, CONTEXT_GROUPS), 5)
    return 0


def cmd_tune_market(args: argparse.Namespace) -> int:
    """``seriea tune-market``: the model's share in the model + market track.

    The Dixon-Coles model's expected goals are combined with the market's
    (see :mod:`seriea.models.market`) with each share of
    :data:`~seriea.evaluation.selection.MARKET_WEIGHTS`, on the tuning
    seasons by default, and compared with the market alone; the selection
    rule says whether the model adds anything. About two minutes.
    """
    matches = _load_unsealed_matches()
    seasons = Season.span(args.first, args.last)
    print(
        f"The market's expected goals combined with Dixon-Coles, {seasons[0]} to {seasons[-1]}.\n"
        "weight is the model's share (0: the market alone); rps_gain > 0 means better than "
        "the market alone.\n"
    )
    table = compare_market_weights(matches, seasons, MARKET_WEIGHTS)
    _print_table(table, 5)
    best = table.index[int(table["rps"].to_numpy().argmin())]
    if table.loc[best, "selected"]:
        verdict = f"the model adds to the market: share {best:g} passes the rule."
    else:
        verdict = "no share of the model passes the rule: the market alone stays."
    print(f"\nVerdict: {verdict}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Describe the options and sub-commands the ``seriea`` command accepts.

    ``argparse`` (part of Python's standard library) uses this description to
    read what the user typed, to reject invalid input and to generate the
    ``--help`` text. Each sub-command records the function that handles it in
    the ``handler`` attribute, which :func:`main` then calls.
    """
    parser = argparse.ArgumentParser(prog="seriea", description="Serie A predictor.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="show debug messages")
    commands = parser.add_subparsers(dest="command", required=True)

    update = commands.add_parser("update", help="download data and rebuild the match table")
    update.add_argument(
        "--from",
        dest="first",
        type=_season,
        default=FIRST_SEASON,
        help=f"first season, e.g. 2010-11 (default: {FIRST_SEASON})",
    )
    update.add_argument(
        "--to",
        dest="last",
        type=_season,
        default=None,
        help="last season (default: the current one)",
    )
    update.add_argument("--refresh", action="store_true", help="download again even if cached")
    update.set_defaults(handler=cmd_update)

    predict = commands.add_parser("predict", help="forecast the next round")
    predict.add_argument(
        "--squads",
        action="store_true",
        help="use the squads just announced (an hour before kick-off; needs HIGHLIGHTLY_KEY)",
    )
    predict.set_defaults(handler=cmd_predict)

    simulate = commands.add_parser("simulate", help="simulate the rest of the season")
    simulate.add_argument(
        "--simulations",
        type=_positive,
        default=SIMULATIONS,
        help=f"how many seasons to simulate (default: {SIMULATIONS})",
    )
    simulate.set_defaults(handler=cmd_simulate)

    for name, help_text, handler, first, last in (
        (
            "evaluate-simulation",
            "were past simulations right?",
            cmd_evaluate_simulation,
            TEST_SEASONS_START,
            None,
        ),
        (
            "tune-drift",
            "search how much strengths change during a season",
            cmd_tune_drift,
            *TUNING_SEASONS,
        ),
    ):
        judge = commands.add_parser(name, help=help_text)
        judge.add_argument(
            "--from",
            dest="first",
            type=_season,
            default=first,
            help=f"first season to simulate (default: {first})",
        )
        judge.add_argument(
            "--to",
            dest="last",
            type=_season,
            default=last,
            help=f"last season to simulate (default: {last or 'the latest one over'})",
        )
        judge.add_argument(
            "--simulations",
            type=_positive,
            default=BACKTEST_SIMULATIONS,
            help=f"simulated seasons for each moment (default: {BACKTEST_SIMULATIONS})",
        )
        judge.set_defaults(handler=handler)

    web = commands.add_parser("web", help="open the web app in the browser")
    web.add_argument(
        "--port",
        type=_positive,
        default=server.DEFAULT_PORT,
        help=f"the port of this computer to use (default: {server.DEFAULT_PORT})",
    )
    web.set_defaults(handler=cmd_web)

    info = commands.add_parser("info", help="summarize the match table")
    info.set_defaults(handler=cmd_info)

    features = commands.add_parser(
        "features", help="build the feature table for the machine learning models"
    )
    features.add_argument(
        "--check",
        action="store_true",
        help="also verify that no feature looks ahead (a few minutes)",
    )
    features.set_defaults(handler=cmd_features)

    ratings = commands.add_parser("ratings", help="show the current Elo ratings")
    ratings.set_defaults(handler=cmd_ratings)

    evaluate = commands.add_parser(
        "evaluate", help="backtest the models on past seasons and compare them"
    )
    evaluate.add_argument(
        "--from",
        dest="first",
        type=_season,
        default=TEST_SEASONS_START,
        help=f"first season to forecast (default: {TEST_SEASONS_START})",
    )
    evaluate.add_argument(
        "--to",
        dest="last",
        type=_season,
        default=None,
        help="last season to forecast (default: the latest in the table)",
    )
    evaluate.add_argument(
        "--odds",
        choices=ODDS_SOURCES,
        default="avg",
        help="which bookmaker odds to compare with (default: avg)",
    )
    evaluate.set_defaults(handler=cmd_evaluate)

    final = commands.add_parser(
        "final-check", help="judge the final models on the sealed matches (from May 2027)"
    )
    final.add_argument(
        "--simulations",
        type=_positive,
        default=BACKTEST_SIMULATIONS,
        help=f"how many seasons to simulate (default: {BACKTEST_SIMULATIONS})",
    )
    final.set_defaults(handler=cmd_final_check)

    lineups = commands.add_parser(
        "import-lineups", help="read the past line-ups from the research dataset"
    )
    lineups.add_argument("folder", type=Path, help="the folder with the dataset's files")
    lineups.set_defaults(handler=cmd_import_lineups)

    # The tuning and selection commands take the same options.
    tuning_commands = (
        ("tune-elo", "search the best Elo settings on past seasons", cmd_tune_elo),
        ("tune-recency", "search how fast old matches should fade", cmd_tune_recency),
        ("tune-poisson", "search the Poisson model's window and ridge", cmd_tune_poisson),
        ("tune-dixon-coles", "search the Dixon-Coles model's settings", cmd_tune_dixon_coles),
        ("tune-xg", "how much to learn from chances, not goals", cmd_tune_xg),
        ("select-context", "which context features clearly help", cmd_select_context),
        ("tune-market", "does the model add anything to the market", cmd_tune_market),
    )
    for name, help_text, handler in tuning_commands:
        tune = commands.add_parser(name, help=help_text)
        tune.add_argument(
            "--from",
            dest="first",
            type=_season,
            default=TUNING_SEASONS[0],
            help=f"first season to score (default: {TUNING_SEASONS[0]})",
        )
        tune.add_argument(
            "--to",
            dest="last",
            type=_season,
            default=TUNING_SEASONS[1],
            help=f"last season to score (default: {TUNING_SEASONS[1]})",
        )
        tune.add_argument("--top", type=int, default=10, help="how many settings to show")
        tune.set_defaults(handler=handler)

    # The search on the real xG runs on the seasons that have it, not on the tuning seasons.
    forward = commands.add_parser(
        "tune-xg-forward", help="choose the expected goals settings on the real xG, honestly"
    )
    forward.add_argument(
        "--from",
        dest="first",
        type=_season,
        default=TEST_SEASONS_START,
        help=f"first season to choose on (default: {TEST_SEASONS_START})",
    )
    forward.add_argument(
        "--to",
        dest="last",
        type=_season,
        default=None,
        help="last season to judge (default: the latest in the table)",
    )
    forward.set_defaults(handler=cmd_tune_xg_forward)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the ``seriea`` command and return its exit code.

    Args:
        argv: The command-line arguments, without the program name. Leave it
            empty to read the ones the user actually typed; tests pass a list
            such as ``["info"]`` instead.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    # A check that involves two options together, which argparse cannot express
    # on its own. parser.error prints the message and exits with code 2.
    first, last = getattr(args, "first", None), getattr(args, "last", None)
    if first is not None and last is not None and first > last:
        parser.error(f"--from {first} comes after --to {last}")

    # Messages from the whole package go through the standard "logging" module.
    # Here we decide how much of it is shown: everything with -v, otherwise
    # only INFO and more important messages.
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    handler: Callable[[argparse.Namespace], int] = args.handler
    try:
        return handler(args)
    except _EXPECTED_ERRORS as exc:
        log.error("%s", exc)
        return 1
