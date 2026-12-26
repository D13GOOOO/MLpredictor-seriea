"""Tests for the tables as people read them (``seriea.tables``)."""

import numpy as np
import pandas as pd

from seriea.tables import forecast_table, season_table


def _forecast() -> pd.DataFrame:
    """Two matches: one with a settled kick-off, one with a provisional date."""
    return pd.DataFrame(
        {
            "kickoff": pd.to_datetime(["2027-01-02 11:30", "2027-01-31 14:00"], utc=True),
            "confirmed": [True, False],
            "home_team": ["Cagliari", "Roma"],
            "away_team": ["Genoa", "Lecce"],
            "p_home": [0.34, 0.717],
            "p_draw": [0.29, 0.15],
            "p_away": [0.37, 0.133],
            "bookmakers_home": [np.nan, np.nan],
            "bookmakers_draw": [np.nan, np.nan],
            "bookmakers_away": [np.nan, np.nan],
            "home_missing": [np.nan, np.nan],
            "away_missing": [np.nan, np.nan],
            "squads": ["unknown", "unknown"],
        }
    )


def test_the_forecasts_are_in_italian_time_and_whole_percentages() -> None:
    """11:30 in universal time is 12:30 in Italy; an unsettled hour is not shown at all."""
    table = forecast_table(_forecast())
    assert table["kick-off"].tolist() == ["Sat 02 Jan 12:30", "Sun 31 Jan  (?)"]
    assert table["match"].tolist() == ["Cagliari - Genoa", "Roma - Lecce"]
    assert table[["1", "X", "2"]].iloc[1].tolist() == ["72%", "15%", "13%"]


def test_columns_without_a_single_value_are_left_out() -> None:
    """No odds and no line-ups yet: no empty columns. One match is enough to show them."""
    forecast = _forecast()
    assert forecast_table(forecast).columns.tolist() == ["kick-off", "match", "1", "X", "2"]

    known = forecast.assign(
        bookmakers_home=[0.4, np.nan],
        bookmakers_draw=[0.3, np.nan],
        bookmakers_away=[0.3, np.nan],
        home_missing=[0.12, np.nan],
        squads=["last match", "unknown"],
    )
    table = forecast_table(known)
    assert table["bookmakers 1"].tolist() == ["40%", "-"]
    assert table["missing home"].tolist() == ["12%", "-"]


def test_almost_never_is_not_never() -> None:
    """A chance of 0.4% is "<1%", one never seen is "-": to a fan they are not the same."""
    summary = pd.DataFrame(
        {
            "played": [20, 20, 20],
            "points": [45, 30, 12],
            "expected_points": [84.4, 58.6, 27.0],
            "low": [77, 50, 20],
            "high": [92, 66, 35],
            "title": [0.996, 0.004, 0.0],
            "top_4": [1.0, 0.25, 0.0],
            "top_6": [1.0, 0.75, 0.0],
            "relegation": [0.0, 0.0, 0.9],
        },
        index=pd.Index(["Inter", "Roma", "Parma"], name="team"),
    )
    table = season_table(summary)
    assert table["title"].tolist() == [">99%", "<1%", "-"]
    assert table["top 4"].tolist() == ["100%", "25%", "-"]
    assert table["final points"].tolist() == ["84 (77-92)", "59 (50-66)", "27 (20-35)"]
