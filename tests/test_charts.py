"""Tests for the charts of the notebooks and of the web app (``seriea.charts``).

Whether a chart is beautiful is for a person to say. What can be tested is
that it tells the truth: that every number of the table is drawn where it
belongs, that no series is left without a name, and that a table it cannot
draw is refused instead of producing something misleading.
"""

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from seriea.charts import SERIES_COLORS, coverage_chart, lines_chart, trend_panels
from seriea.data.summary import season_overview
from tests.helpers import synthetic_league

SEASONS = pd.Index([f"{year}-{(year + 1) % 100:02d}" for year in range(2005, 2025)], name="season")


def _words(figure: Figure) -> set[str]:
    """Every piece of text written on the figure: titles, labels, ticks, legends."""
    figure.canvas.draw()  # the tick labels are only decided when the figure is drawn
    found = {text.get_text() for text in figure.texts}
    for axes in figure.axes:
        found |= {axes.get_title(loc=side) for side in ("left", "center")}
        found |= {axes.get_xlabel(), axes.get_ylabel()} | {text.get_text() for text in axes.texts}
        found |= {label.get_text() for label in (*axes.get_xticklabels(), *axes.get_yticklabels())}
        legend = axes.get_legend()
        found |= {text.get_text() for text in legend.get_texts()} if legend else set()
    return found


def _heights(line: Line2D) -> np.ndarray:
    """The values a line was drawn from."""
    return np.asarray(line.get_ydata(), dtype=float)


def test_trend_panels_draw_each_column_in_its_own_panel() -> None:
    """Measures with different units never share an axis: a panel each, every value in it."""
    table = pd.DataFrame(
        {"goals_per_game": np.linspace(2.5, 3.0, 20), "home_win_%": np.linspace(48, 40, 20)},
        index=SEASONS,
    )
    figure = trend_panels(table, {"goals_per_game": "Goals a match", "home_win_%": "Home wins, %"})
    first, second = figure.axes
    np.testing.assert_allclose(_heights(first.lines[0]), table["goals_per_game"])
    np.testing.assert_allclose(_heights(second.lines[0]), table["home_win_%"])
    assert {"Goals a match", "Home wins, %"} <= _words(figure)


def test_trend_panels_leave_a_gap_where_a_value_is_missing() -> None:
    """A season without data is a hole in the line, not a guess drawn across it."""
    table = pd.DataFrame({"xg": np.arange(20.0)}, index=SEASONS)
    table.loc["2010-11", "xg"] = np.nan
    drawn = _heights(trend_panels(table, {"xg": "xG"}).axes[0].lines[0])
    assert np.isnan(drawn[5]) and np.isfinite(np.delete(drawn, 5)).all()


def test_lines_chart_names_every_series_and_keeps_the_colours_in_order() -> None:
    """Two lines close together at the end get a legend, since labels there would overlap."""
    table = pd.DataFrame({"elo": np.linspace(0.20, 0.19, 20), "odds": 0.19}, index=SEASONS)
    figure = lines_chart(table, "RPS by season", "RPS")
    lines = figure.axes[0].lines
    np.testing.assert_allclose(_heights(lines[0]), table["elo"])
    assert [line.get_color() for line in lines[:2]] == list(SERIES_COLORS[:2])
    assert {"elo", "odds", "RPS by season", "RPS"} <= _words(figure)
    assert figure.axes[0].get_legend() is not None


def test_lines_chart_names_well_separated_lines_at_their_ends() -> None:
    """When there is room, the name goes beside the line and no legend is needed."""
    table = pd.DataFrame({"strong": 1700.0, "weak": 1300.0}, index=SEASONS)
    figure = lines_chart(table, "Elo", "rating")
    assert figure.axes[0].get_legend() is None
    assert {"strong", "weak"} <= _words(figure)


def test_lines_chart_refuses_more_series_than_colours() -> None:
    """A colour used twice would make two lines look like one: better an error."""
    count = len(SERIES_COLORS) + 1
    table = pd.DataFrame(np.ones((20, count)), index=SEASONS, columns=list(range(count)))
    with pytest.raises(ValueError, match="at most"):
        lines_chart(table, "too many", "value")


def test_coverage_chart_shows_the_share_of_each_kind_of_information() -> None:
    """A row per kind of information and a column per season, from the season overview."""
    league = synthetic_league(seasons=3).assign(home_shots=10)
    league.loc[league["season"] == "2010-11", "home_shots"] = np.nan
    for column in ("home_xg_understat", "home_xg", "odds_avg_close_home"):
        league[column] = np.nan
    league["odds_pinnacle_close_home"] = np.nan

    figure = coverage_chart(season_overview(league))
    drawn = np.asarray(figure.axes[0].images[0].get_array(), dtype=float)
    assert drawn.shape == (6, 3)
    assert drawn[0].tolist() == [0, 100, 100]  # the shots, first row
    assert drawn[3].tolist() == [100, 100, 100]  # the odds
    assert {"Shots", "Average odds"} <= _words(figure)
