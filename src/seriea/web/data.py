"""What the pages show, computed once and kept until the data change.

Streamlit runs a page again at every click, and a forecast takes the better
part of a minute: the model walks through thirty years of matches, exactly as
in the backtest. So the slow results are kept in memory. What tells one result
from another is the *key* of each function below: when the files were last
written, and which matches are still to come. After a ``seriea update``, or
once a match has started, the key changes and the result is computed again.

The results are kept in memory only, never on disk.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from seriea import config
from seriea.data import load_matches
from seriea.data.fixtures import load_fixtures
from seriea.data.lineups import load_lineups
from seriea.ratings.elo import rating_history
from seriea.simulation.season import (
    SIMULATIONS,
    SimulatedSeason,
    TodayStrengths,
    simulate_rest,
    strengths_today,
)
from seriea.upcoming import forecast_round, next_round

Stamp = tuple[float, ...]
"""When each of the tables was last written."""

_TABLES = ("matches.parquet", "fixtures.parquet", "lineups.parquet")

_SLOW = "Reading thirty years of matches... (up to a minute, only the first time)"


def now() -> pd.Timestamp:
    """The current moment. A function of its own, so that tests can choose it."""
    return pd.Timestamp.now(tz="UTC")


def _stamp() -> Stamp:
    paths = [config.processed_dir() / name for name in _TABLES]
    return tuple(path.stat().st_mtime if path.exists() else 0.0 for path in paths)


def matches() -> pd.DataFrame:
    """The match table.

    Raises:
        FileNotFoundError: If it was never built.
    """
    return _matches(_stamp())


def fixtures() -> pd.DataFrame:
    """The fixture list of the season in progress.

    Raises:
        FileNotFoundError: If it was never downloaded.
    """
    return _fixtures(_stamp())


def coming() -> pd.DataFrame:
    """The fixtures of the next round. Same errors as :func:`round_forecast`."""
    return next_round(fixtures(), now())


def round_forecast() -> pd.DataFrame:
    """The forecasts of the next round (:func:`seriea.upcoming.forecast_round`).

    The missing regulars are counted if there are line-ups, as in ``seriea
    predict``. The squads announced an hour before kick-off are not: asking for
    them spends the user's daily requests, so only the command does it.

    Raises:
        FileNotFoundError: If a table is missing.
        SeasonOverError: If there is no match left.
    """
    played = matches()
    matches_ahead = coming()
    which = tuple(matches_ahead["home_team"] + matches_ahead["away_team"])
    return _round_forecast(_stamp(), which, played, matches_ahead)


def strengths() -> TodayStrengths:
    """The strengths of the teams today. Same errors as :func:`round_forecast`."""
    return _strengths(_stamp(), _today(), matches(), fixtures())


def simulated_season() -> SimulatedSeason:
    """Thousands of endings of this season. Same errors as :func:`round_forecast`."""
    return _simulated_season(_stamp(), _today(), matches(), fixtures(), strengths())


def ratings() -> pd.DataFrame:
    """The Elo ratings of every team, day by day."""
    return _ratings(_stamp(), matches())


def forget() -> None:
    """Throw away everything that was kept."""
    st.cache_data.clear()


def _today() -> str:
    """The day, for the results that depend on it but not on the minute."""
    return f"{now():%Y-%m-%d}"


# Streamlit makes the key from the arguments, except those whose name starts
# with an underscore: big tables that the other arguments already identify.


@st.cache_data(show_spinner=False, max_entries=1)
def _matches(stamp: Stamp) -> pd.DataFrame:
    return load_matches()


@st.cache_data(show_spinner=False, max_entries=1)
def _fixtures(stamp: Stamp) -> pd.DataFrame:
    return load_fixtures()


@st.cache_data(show_spinner=_SLOW, max_entries=1)
def _round_forecast(
    stamp: Stamp, which: tuple[str, ...], _played: pd.DataFrame, _coming: pd.DataFrame
) -> pd.DataFrame:
    try:
        lineups = load_lineups()
    except FileNotFoundError:
        lineups = None
    return forecast_round(_played, _coming, lineups)


@st.cache_data(show_spinner=_SLOW, max_entries=1)
def _strengths(
    stamp: Stamp, day: str, _played: pd.DataFrame, _calendar: pd.DataFrame
) -> TodayStrengths:
    return strengths_today(_played, _calendar, now())


@st.cache_data(show_spinner="Playing the rest of the season...", max_entries=1)
def _simulated_season(
    stamp: Stamp,
    day: str,
    _played: pd.DataFrame,
    _calendar: pd.DataFrame,
    _strengths_now: TodayStrengths,
) -> SimulatedSeason:
    return simulate_rest(_played, _calendar, now(), SIMULATIONS, today=_strengths_now)


@st.cache_data(show_spinner=False, max_entries=1)
def _ratings(stamp: Stamp, _played: pd.DataFrame) -> pd.DataFrame:
    return rating_history(_played)
