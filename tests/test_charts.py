"""Tests for the charts of the notebooks and of the web app (``seriea.charts``).

Whether a chart is beautiful is for a person to say. What can be tested is
that it tells the truth: that every number of the table is drawn where it
belongs, that no series is left without a name, and that a table it cannot
draw is refused instead of producing something misleading.
"""

import numpy as np
import pandas as pd
import pytest
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.container import ErrorbarContainer
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from seriea.charts import (
    SERIES_COLORS,
    calibration_chart,
    coverage_chart,
    gap_chart,
    lines_chart,
    places_chart,
    points_chart,
    round_chart,
    score_chart,
    strength_map,
    trend_panels,
)
from seriea.data.summary import season_overview
from seriea.models.poisson import TeamStrengths
from seriea.models.scores import score_probabilities
from seriea.simulation.season import SimulatedSeason
from tests.helpers import synthetic_league

SEASONS = pd.Index([f"{year}-{(year + 1) % 100:02d}" for year in range(2005, 2025)], name="season")


def _words(figure: Figure) -> set[str]:
    """Every piece of text written on the figure: titles, labels, ticks, legends."""
    figure.canvas.draw()  # the tick labels are only decided when the figure is drawn
    found = {text.get_text() for text in figure.texts}
    found |= {text.get_text() for legend in figure.legends for text in legend.get_texts()}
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


def _with_errors(axes: Axes, number: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """The points of a series drawn with error bars, and the two ends of each bar.

    Both have a row per point; the points as (across, up), the ends only along
    the direction of the bar.
    """
    drawn = axes.containers[number]
    assert isinstance(drawn, ErrorbarContainer)
    points, _, (bars,) = drawn.lines
    assert points is not None
    ends = np.array([np.asarray(segment, dtype=float) for segment in bars.get_segments()])
    along = 0 if np.ptp(ends[0][:, 0]) else 1
    return np.asarray(points.get_xydata(), dtype=float), ends[:, :, along]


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
    """Two lines close together at the end get a legend, since labels there would overlap.

    The legend stays outside the chart, where it cannot cover a line.
    """
    table = pd.DataFrame({"elo": np.linspace(0.20, 0.19, 20), "odds": 0.19}, index=SEASONS)
    figure = lines_chart(table, "RPS by season", "RPS")
    lines = figure.axes[0].lines
    np.testing.assert_allclose(_heights(lines[0]), table["elo"])
    assert [line.get_color() for line in lines[:2]] == list(SERIES_COLORS[:2])
    assert {"elo", "odds", "RPS by season", "RPS"} <= _words(figure)
    assert len(figure.legends) == 1 and figure.axes[0].get_legend() is None


def test_lines_chart_names_well_separated_lines_at_their_ends() -> None:
    """When there is room, the name goes beside the line and no legend is needed."""
    table = pd.DataFrame({"strong": 1700.0, "weak": 1300.0}, index=SEASONS)
    figure = lines_chart(table, "Elo", "rating")
    assert not figure.legends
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


def test_score_chart_puts_the_home_goals_on_the_rows() -> None:
    """The home side is much stronger: 3-0 must be darker than 0-3, not the other way round."""
    scores = score_probabilities(np.array([2.4]), np.array([0.6]))[0]
    figure = score_chart(scores, "Inter", "Monza", max_goals=5)
    drawn = np.asarray(figure.axes[0].images[0].get_array(), dtype=float)
    np.testing.assert_allclose(drawn, scores[:6, :6])
    assert drawn[3, 0] > drawn[0, 3]
    words = _words(figure)
    assert {"Goals of Inter", "Goals of Monza", f"{scores[2, 0]:.0%}"} <= words


def test_strength_map_places_every_team_by_attack_and_defence() -> None:
    """One named point per team, attack across and defence up."""
    strengths = TeamStrengths(
        attack={"Ada": 0.3, "Bea": -0.1, "Cleo": -0.2},
        defence={"Ada": 0.2, "Bea": 0.1, "Cleo": -0.3},
        home_advantage=0.2,
        intercept=0.1,
    )
    figure = strength_map(strengths)
    points = np.asarray(figure.axes[0].collections[0].get_offsets(), dtype=float)
    np.testing.assert_allclose(points, [[0.3, 0.2], [-0.1, 0.1], [-0.2, -0.3]])
    assert {"Ada", "Bea", "Cleo"} <= _words(figure)


def test_strength_map_keeps_the_names_of_similar_teams_apart() -> None:
    """Teams almost as strong as each other have points that nearly touch, but not names.

    Six teams in a small cluster, as happens in the middle of the table: no
    name may cover another.
    """
    names = ["Monza", "Sassuolo", "Venezia", "Lecce", "Inter", "Parma"]
    attack = dict(zip(names, [-0.09, -0.06, -0.14, -0.25, 0.58, -0.41], strict=True))
    defence = dict(zip(names, [-0.172, -0.168, -0.113, -0.178, 0.40, -0.25], strict=True))
    figure = strength_map(TeamStrengths(attack, defence, 0.2, 0.1))
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    boxes = [text.get_window_extent(canvas.get_renderer()) for text in figure.axes[0].texts]
    assert len(boxes) == len(names)
    for number, box in enumerate(boxes):
        assert not any(box.overlaps(other) for other in boxes[:number])


def test_strength_map_can_keep_to_some_teams() -> None:
    """The model remembers relegated teams too: a map of this season leaves them out."""
    level = dict.fromkeys(["Ada", "Bea", "Cleo"], 0.0)
    figure = strength_map(TeamStrengths(level, level, 0.2, 0.1), teams=["Cleo", "Ada"])
    assert len(np.asarray(figure.axes[0].collections[0].get_offsets())) == 2
    assert "Bea" not in _words(figure)


def _comparison() -> pd.DataFrame:
    """A comparison of models as ``compare_models`` returns it, best first."""
    return pd.DataFrame(
        {
            "rps": [0.1882, 0.1897, 0.1944],
            "rps_vs_reference": [0.0, 0.0015, 0.0062],
            "standard_error": [0.0, 0.0005, 0.0008],
        },
        index=pd.Index(["bookmakers (avg)", "past-odds", "elo"], name="model"),
    )


def test_gap_chart_draws_two_standard_errors_around_every_gap() -> None:
    """The reference is the line at zero, the others are gaps with their uncertainty."""
    figure = gap_chart(_comparison())
    axes = figure.axes[0]
    points, ends = _with_errors(axes)
    np.testing.assert_allclose(points[:, 0], np.array([0.0015, 0.0062]))
    np.testing.assert_allclose(ends, np.array([[0.0005, 0.0025], [0.0046, 0.0078]]))
    axes.figure.canvas.draw()
    assert [label.get_text() for label in axes.get_yticklabels()] == ["past-odds", "elo"]
    assert "bookmakers (avg)" in " ".join(_words(figure))


def test_gap_chart_needs_a_reference() -> None:
    """Without a reference there are no gaps to draw."""
    with pytest.raises(ValueError, match="reference"):
        gap_chart(_comparison()[["rps"]])


def test_calibration_chart_skips_the_bands_with_too_few_matches() -> None:
    """Three matches out of four say nothing about a probability: they are not drawn."""
    bands = pd.MultiIndex.from_product([["H", "D", "A"], ["20%-30%", "30%-40%"]])
    table = pd.DataFrame(
        {
            "matches": [400, 4, 300, 200, 500, 100],
            "predicted": [0.25, 0.35, 0.27, 0.32, 0.24, 0.36],
            "observed": [0.26, 0.75, 0.30, 0.33, 0.22, 0.40],
        },
        index=bands.set_names(["outcome", "band"]),
    )
    figure = calibration_chart({"elo": table, "past-odds": table}, min_matches=20)
    assert len(figure.axes) == 2
    home, draw, away = (_with_errors(figure.axes[0], number)[0][:, 1] for number in range(3))
    np.testing.assert_allclose(home, np.array([0.26]))
    np.testing.assert_allclose(draw, np.array([0.30, 0.33]))
    np.testing.assert_allclose(away, np.array([0.22, 0.40]))
    assert {"elo", "past-odds"} <= _words(figure)
    legend = {text.get_text() for text in figure.legends[0].get_texts()}
    assert {"home win", "draw", "away win"} <= legend


def _season() -> SimulatedSeason:
    """Four simulated endings for three teams: Bea wins three times, Ada once."""
    points = np.array([[70, 80, 30], [72, 75, 31], [71, 79, 28], [81, 78, 35]])
    return SimulatedSeason(
        teams=("Ada", "Bea", "Cleo"),
        played=np.array([20, 20, 20]),
        current=np.array([35, 40, 15]),
        points=points,
        positions=np.array([[2, 1, 3], [2, 1, 3], [2, 1, 3], [1, 2, 3]]),
    )


def test_places_chart_counts_how_often_each_team_ends_in_each_place() -> None:
    """Best team first; every row adds up to one, since a team always ends somewhere."""
    figure = places_chart(_season())
    drawn = np.asarray(figure.axes[0].images[0].get_array(), dtype=float)
    np.testing.assert_allclose(drawn, np.array([[0.75, 0.25, 0], [0.25, 0.75, 0], [0, 0, 1.0]]))
    figure.canvas.draw()
    assert [label.get_text() for label in figure.axes[0].get_yticklabels()] == [
        "Bea",
        "Ada",
        "Cleo",
    ]
    assert {"75%", "25%"} <= _words(figure)


def test_points_chart_draws_the_average_inside_its_range() -> None:
    """For each team, best at the top: the points now, the average and the 80% range."""
    summary = _season().summary()
    figure = points_chart(summary)
    axes = figure.axes[0]
    points, ends = _with_errors(axes)
    np.testing.assert_allclose(points[:, 0], summary["expected_points"].to_numpy(dtype=float))
    np.testing.assert_allclose(ends, summary[["low", "high"]].to_numpy(dtype=float))
    now = np.asarray(axes.collections[-1].get_offsets(), dtype=float)[:, 0]
    np.testing.assert_allclose(now, summary["points"].to_numpy(dtype=float))
    assert axes.yaxis_inverted()


def test_round_chart_splits_every_match_into_its_three_results() -> None:
    """From left to right home win, draw and away win, together the whole width."""
    forecast = pd.DataFrame(
        {
            "home_team": ["Cagliari", "Roma"],
            "away_team": ["Genoa", "Lecce"],
            "p_home": [0.34, 0.80],
            "p_draw": [0.29, 0.16],
            "p_away": [0.37, 0.04],
        }
    )
    figure = round_chart(forecast)
    axes = figure.axes[0]
    widths = np.array([bar.get_width() for bar in axes.patches]).reshape(3, 2).T  # type: ignore[attr-defined]
    np.testing.assert_allclose(
        widths, forecast[["p_home", "p_draw", "p_away"]].to_numpy(dtype=float)
    )
    words = _words(figure)
    assert {"Cagliari - Genoa", "Roma - Lecce", "34%", "80%", "home win", "away win"} <= words
    assert "4%" not in words  # it would not fit in its slice: the table has it
