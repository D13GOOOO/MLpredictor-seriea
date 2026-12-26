"""Forecasts and simulated seasons as people read them.

Inside the package a probability is a number such as 0.4837261 and a moment
is in universal time. Nobody wants to read that. The functions here turn the
tables of the package into tables for people: whole percentages, Italian time,
no column without a single value. The command line prints them and the web app
shows them, so the two always say the same thing.
"""

from __future__ import annotations

import pandas as pd

ITALY = "Europe/Rome"
"""The time zone of the kick-offs, as people read them."""


def chance(value: float) -> str:
    """A chance as a whole percentage: "<1%" is not "never", and "-" is.

    Args:
        value: A share of the simulated seasons, from 0 to 1.
    """
    if value in (0.0, 1.0):
        return "-" if value == 0.0 else "100%"
    return "<1%" if value < 0.01 else ">99%" if value > 0.99 else f"{value:.0%}"


def forecast_table(forecast: pd.DataFrame) -> pd.DataFrame:
    """The forecasts as people read them: whole percentages, Italian time.

    The bookmakers' probabilities and the absences appear only if at least
    one match has them.

    Args:
        forecast: The table of :func:`seriea.upcoming.forecast_round`.

    Returns:
        A row per match. A kick-off followed by "(?)" is only a provisional
        date.
    """
    kickoff = forecast["kickoff"].dt.tz_convert(ITALY)
    when = kickoff.dt.strftime("%a %d %b %H:%M")
    provisional = kickoff.dt.strftime("%a %d %b") + "  (?)"

    def percent(column: str) -> pd.Series:
        return forecast[column].map(lambda value: "-" if pd.isna(value) else f"{value:.0%}")

    table = {
        "kick-off": when.where(forecast["confirmed"], provisional),
        "match": forecast["home_team"] + " - " + forecast["away_team"],
        "1": percent("p_home"),
        "X": percent("p_draw"),
        "2": percent("p_away"),
    }
    if forecast["bookmakers_home"].notna().any():
        table |= {
            "bookmakers 1": percent("bookmakers_home"),
            "bookmakers X": percent("bookmakers_draw"),
            "bookmakers 2": percent("bookmakers_away"),
        }
    if (forecast["squads"] != "unknown").any():
        table |= {
            "missing home": percent("home_missing"),
            "missing away": percent("away_missing"),
            "squads": forecast["squads"],
        }
    return pd.DataFrame(table)


def season_table(summary: pd.DataFrame) -> pd.DataFrame:
    """The simulated season as people read it: "<1%" is not "never".

    Args:
        summary: The table of
            :meth:`seriea.simulation.season.SimulatedSeason.summary`.

    Returns:
        A row per team, in the same order. The final points are the average
        and, in brackets, the range that holds 80% of the simulated seasons;
        "-" means in no simulated season.
    """
    points = summary["expected_points"].round().astype(int).astype(str)
    around = summary["low"].astype(int).astype(str) + "-" + summary["high"].astype(int).astype(str)
    return pd.DataFrame(
        {
            "played": summary["played"],
            "points": summary["points"],
            "final points": points + " (" + around + ")",
            "title": summary["title"].map(chance),
            "top 4": summary["top_4"].map(chance),
            "top 6": summary["top_6"].map(chance),
            "relegation": summary["relegation"].map(chance),
        }
    ).rename_axis(None)
