"""The charts of the project, drawn from the tables the rest of the package produces.

The notebooks and the web app show the same things: ratings that move,
forecasts, simulated seasons. Their charts are drawn here, once, so that they
look alike and can be tested like any other code. Each function takes a table
or an object the package already returns (a season overview, a comparison of
models, a simulated season) and gives back a figure. Nothing is computed here
that a reader could want as a number: the number is in the table.

**A few rules, the same for every chart:**

* one vertical axis: two measures with different units get a panel each,
  because two scales on one chart suggest links that are not there;
* few colours, always in the same order, chosen so that people who do not see
  all colours can still tell neighbours apart, and never colour alone: every
  series also has its name written;
* a quantity from nothing to a lot goes from light to dark in a single hue;
* uncertainty is drawn wherever it is known. A gap between two models without
  its error bar invites the wrong conclusion.

**A detail for the curious.** The figures are made with matplotlib's
:class:`~matplotlib.figure.Figure` directly and not with ``pyplot``, which
keeps every figure in a global list until it is closed: a web app that forgot
to do so would slowly fill the memory. In a notebook, ``%matplotlib inline``
is enough to see a figure returned by the last line of a cell.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from seriea.forecasts import PROBABILITY_COLUMNS, RESULTS
from seriea.models.poisson import TeamStrengths
from seriea.simulation.season import SimulatedSeason

SERIES_COLORS: tuple[str, ...] = ("#257de0", "#f47230", "#00b894", "#f2a600")
"""The colours of the series, always used in this order: blue, orange, aqua, yellow.

Neighbours in this order stay distinguishable with the common forms of colour
blindness. A chart where any two colours may end up side by side, such as a
scatter of points, should stop at the first three."""

INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e7e7e7", "#ffffff"
"""The colours of what is not data: text, secondary text, grid, background."""

SHADES = LinearSegmentedColormap.from_list(
    "seriea_blues", ["#f1f5fa", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)
"""From nothing (almost white) to a lot (dark blue), for the charts made of coloured cells."""

COVERAGE_NAMES: Mapping[str, str] = {
    "shots_%": "Shots",
    "xg_understat_%": "xG (Understat)",
    "xg_fd_%": "xG (football-data)",
    "odds_%": "Average odds",
    "closing_odds_%": "Closing odds",
    "pinnacle_close_%": "Pinnacle closing odds",
}
"""The columns of the season overview that say how much is known, and their plain names."""

Box = tuple[float, float, float, float]
"""A rectangle: its left, bottom, right and top."""

OUTCOME_NAMES: Mapping[str, str] = {"H": "home win", "D": "draw", "A": "away win"}
"""The results as people say them."""

_WIDTH = 9.0
"""The width of a figure in inches: about that of the text in a notebook."""

_MAX_TICKS = 8
"""How many season names fit under a chart before they run into each other."""


def trend_panels(table: pd.DataFrame, names: Mapping[str, str]) -> Figure:
    """Draw how several measures change over the seasons, one small panel each.

    Args:
        table: One row per season, oldest first.
        names: The columns to draw, each with the title of its panel (the unit
            belongs there).

    Returns:
        A figure with the panels side by side. Seasons without a value are
        left as a gap in the line.
    """
    figure = Figure(figsize=(_WIDTH, 2.9), layout="constrained", facecolor=SURFACE)
    panels = figure.subplots(1, len(names), squeeze=False)[0]
    for axes, (column, title) in zip(panels, names.items(), strict=True):
        _dress(axes, title)
        places = _season_axis(axes, table.index, _MAX_TICKS // len(names) + 1)
        values = table[column].to_numpy(dtype=float)
        axes.plot(places, values, color=SERIES_COLORS[0], linewidth=2)
    return figure


def lines_chart(table: pd.DataFrame, title: str, y_label: str) -> Figure:
    """Draw several series on the same axis: ratings of teams, scores of models.

    Each line is named beside its end when the ends are far enough apart, and
    in a legend under the chart otherwise.

    Args:
        table: One column per series. The index is the horizontal axis: dates,
            numbers, or labels such as seasons.
        title: What the chart shows.
        y_label: What is measured, with its unit.

    Raises:
        ValueError: If there are more series than colours. Past four lines a
            chart is a tangle: choose the ones that matter.
    """
    if len(table.columns) > len(SERIES_COLORS):
        raise ValueError(f"A chart can hold at most {len(SERIES_COLORS)} series")
    figure = Figure(figsize=(_WIDTH, 3.8), layout="constrained", facecolor=SURFACE)
    axes = figure.subplots()
    _dress(axes, title, y_label=y_label)
    ordered = isinstance(table.index, pd.DatetimeIndex) or pd.api.types.is_numeric_dtype(
        table.index
    )
    places = table.index if ordered else _season_axis(axes, table.index, _MAX_TICKS)
    if table.index.name and table.index.name not in ("season", "date"):
        axes.set_xlabel(str(table.index.name), color=MUTED)
    for color, column in zip(SERIES_COLORS, table.columns, strict=False):
        axes.plot(places, table[column], color=color, linewidth=2, label=str(column))

    low, high = axes.get_ylim()
    ends = {str(name): float(values.dropna().iloc[-1]) for name, values in table.items()}
    gaps = np.diff(sorted(ends.values()))
    if len(ends) > 1 and gaps.min() < 0.07 * (high - low):
        _legend_below(figure, axes)
    elif len(ends) > 1:
        for name, end in ends.items():
            axes.annotate(
                name, (1.0, end), xycoords=("axes fraction", "data"), xytext=(4, 0),
                textcoords="offset points", va="center", color=INK, annotation_clip=False,
            )  # fmt: skip
    return figure


def coverage_chart(overview: pd.DataFrame) -> Figure:
    """Draw which kinds of information exist in which seasons.

    Args:
        overview: The table of :func:`seriea.data.summary.season_overview`.

    Returns:
        A row per kind of information, a column per season; the darker the
        cell, the more matches of that season have it.
    """
    shares = overview[list(COVERAGE_NAMES)].to_numpy(dtype=float).T
    figure = Figure(figsize=(_WIDTH, 2.8), layout="constrained", facecolor=SURFACE)
    axes = figure.subplots()
    _dress(axes, "Matches with each kind of information, by season")
    image = axes.imshow(shares, cmap=SHADES, vmin=0, vmax=100, aspect="auto")
    _separate_cells(axes, shares.shape)
    _season_axis(axes, overview.index, _MAX_TICKS)
    axes.set_yticks(range(len(COVERAGE_NAMES)), list(COVERAGE_NAMES.values()))
    bar = figure.colorbar(image, ax=axes, format="%d%%", ticks=[0, 50, 100])
    bar.outline.set_visible(False)
    return figure


def round_chart(forecast: pd.DataFrame) -> Figure:
    """Draw the forecasts of a round: a bar per match, split among its three results.

    Args:
        forecast: The table of :func:`seriea.upcoming.forecast_round`.

    Returns:
        One row per match, in the order of the table: from the left, the
        chance of a home win, of a draw and of an away win. A share too small
        for its number is drawn without it.
    """
    names = [
        f"{home} - {away}"
        for home, away in zip(forecast["home_team"], forecast["away_team"], strict=True)
    ]
    figure, axes = _rows_figure(names, "The chances of each result", "")
    axes.grid(visible=False)
    axes.set_xlim(0, 1)
    axes.set_xticks([])
    start = np.zeros(len(forecast))
    for color, outcome, column in zip(SERIES_COLORS, RESULTS, PROBABILITY_COLUMNS, strict=False):
        share = forecast[column].to_numpy(dtype=float)
        axes.barh(
            range(len(forecast)), share, left=start, height=0.62, color=color,
            edgecolor=SURFACE, linewidth=2, label=OUTCOME_NAMES[outcome],
        )  # fmt: skip
        for row, value in enumerate(share):
            if value >= 0.05:
                middle = start[row] + value / 2
                axes.text(middle, row, f"{value:.0%}", ha="center", va="center", color=SURFACE)
        start = start + share
    _legend_below(figure, axes)
    return figure


def score_chart(scores: np.ndarray, home: str, away: str, max_goals: int = 5) -> Figure:
    """Draw how likely each score of a match is.

    Args:
        scores: The score table of one match, as
            :func:`seriea.models.scores.score_probabilities` gives it:
            ``scores[h, a]`` is the probability of ``h``-``a``. A table of
            observed frequencies in the same shape works too.
        home: The home side.
        away: The away side.
        max_goals: The largest number of goals to show. Higher scores are too
            rare to see.
    """
    shown = scores[: max_goals + 1, : max_goals + 1]
    figure = Figure(figsize=(5.6, 4.4), layout="constrained", facecolor=SURFACE)
    axes = figure.subplots()
    _dress(axes, f"{home} - {away}: the scores", f"Goals of {away}", f"Goals of {home}")
    axes.imshow(shown, cmap=SHADES, vmin=0, aspect="auto")
    _separate_cells(axes, shown.shape)
    axes.set_xticks(range(shown.shape[1]))
    axes.set_yticks(range(shown.shape[0]))
    _write_shares(axes, shown, smallest=0.005)
    return figure


def strength_map(strengths: TeamStrengths, teams: Sequence[str] | None = None) -> Figure:
    """Draw each team as a point: how well it attacks and how well it defends.

    The best teams are at the top right. The strengths are on the scale of
    the model: 0 is an average team, and 0.1 more in attack means about 10%
    more goals scored.

    Args:
        strengths: The fitted strengths.
        teams: The teams to show; all those of the model if omitted.
    """
    names = list(strengths.attack) if teams is None else list(teams)
    attack = [strengths.attack[team] for team in names]
    defence = [strengths.defence[team] for team in names]
    figure = Figure(figsize=(7.5, 5.6), layout="constrained", facecolor=SURFACE)
    axes = figure.subplots()
    _dress(
        axes,
        "Attack and defence of each team",
        "Attack (to the right: scores more)",
        "Defence (higher: concedes less)",
    )
    axes.axhline(0, color=MUTED, linewidth=0.8)
    axes.axvline(0, color=MUTED, linewidth=0.8)
    axes.scatter(attack, defence, s=55, color=SERIES_COLORS[0], edgecolor=SURFACE, zorder=3)
    axes.margins(0.12)
    _name_points(figure, axes, attack, defence, names)
    return figure


def gap_chart(comparison: pd.DataFrame) -> Figure:
    """Draw how far each model is from the reference, with its uncertainty.

    Args:
        comparison: The table of :func:`seriea.evaluation.report.compare_models`,
            made with a reference. Leave out the models far behind, which would
            squeeze the interesting ones together.

    Returns:
        One row per model, best at the top. The bar covers two standard errors
        on each side: where it touches the dashed line of the reference, the
        gap could be luck.

    Raises:
        ValueError: If the table was made without a reference.
    """
    if "rps_vs_reference" not in comparison:
        raise ValueError("The comparison was made without a reference model")
    # The reference is the only model at no distance from itself, without error.
    itself = (comparison["rps_vs_reference"] == 0) & (comparison["standard_error"] == 0)
    others = comparison[~itself]
    figure, axes = _rows_figure(
        list(others.index), "How far from the reference, in RPS", "RPS more than the reference"
    )
    axes.axvline(0, color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)))
    if itself.any():
        axes.annotate(
            str(comparison.index[itself][0]), (0, 1), xycoords=("data", "axes fraction"),
            xytext=(4, -2), textcoords="offset points", va="top", color=MUTED, fontsize=9,
        )  # fmt: skip
    axes.set_ylim(top=-0.9)  # room for the name of the reference
    axes.errorbar(
        others["rps_vs_reference"], range(len(others)), xerr=2 * others["standard_error"],
        fmt="o", markersize=8, color=SERIES_COLORS[0], linewidth=2,
    )  # fmt: skip
    return figure


def calibration_chart(tables: Mapping[str, pd.DataFrame], min_matches: int = 30) -> Figure:
    """Draw how often things happened against how likely they were said to be.

    A model whose 30% happens 30% of the time has its points on the diagonal.
    Above it, the outcome happens more often than the model says; below, less.

    Args:
        tables: For each model, its table from
            :func:`seriea.evaluation.metrics.calibration_table`.
        min_matches: Bands with fewer matches are left out: their frequency
            is mostly chance.

    Returns:
        A panel per model. The bars are two standard errors of the observed
        frequency: how far from the diagonal chance alone could take it.
    """
    figure = Figure(figsize=(_WIDTH, 4.6), layout="constrained", facecolor=SURFACE)
    panels = figure.subplots(1, len(tables), squeeze=False, sharex=True, sharey=True)[0]
    for axes, (name, table) in zip(panels, tables.items(), strict=True):
        _dress(axes, name, "Probability given", "How often it happened")
        axes.plot([0, 1], [0, 1], color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)))
        for color, outcome in zip(SERIES_COLORS, RESULTS, strict=False):
            bands = table.loc[outcome]
            bands = bands[bands["matches"] >= min_matches]
            share = bands["observed"]
            error = 2 * np.sqrt(share * (1 - share) / bands["matches"])
            axes.errorbar(
                bands["predicted"], share, yerr=error, fmt="o-", markersize=6, linewidth=1.5,
                color=color, label=OUTCOME_NAMES[outcome],
            )  # fmt: skip
        axes.set_aspect("equal")
        axes.xaxis.set_major_formatter("{x:.0%}")
        axes.yaxis.set_major_formatter("{x:.0%}")
        axes.label_outer()
    _legend_below(figure, panels[0])
    return figure


def places_chart(season: SimulatedSeason) -> Figure:
    """Draw how likely each team is to end in each place of the table.

    Args:
        season: The simulated season (:mod:`seriea.simulation.season`).

    Returns:
        A row per team, the best at the top, and a column per place. The
        darker the cell, the more simulated seasons ended that way; shares
        under 5% are coloured but not written.
    """
    count = len(season.teams)
    order = [season.teams.index(team) for team in season.summary().index]
    places = np.arange(1, count + 1)
    shares = (season.positions[:, order, None] == places).mean(axis=0)
    figure = Figure(figsize=(_WIDTH, 1.2 + 0.29 * count), layout="constrained", facecolor=SURFACE)
    axes = figure.subplots()
    _dress(axes, "The chances of each final place", "Final place")
    axes.imshow(shares, cmap=SHADES, vmin=0, aspect="auto")
    _separate_cells(axes, shares.shape)
    axes.set_xticks(places - 1, [str(place) for place in places])
    axes.set_yticks(range(count), [season.teams[team] for team in order])
    _write_shares(axes, shares, smallest=0.05)
    return figure


def points_chart(summary: pd.DataFrame) -> Figure:
    """Draw the points each team has now and those it may end with.

    Args:
        summary: The table of
            :meth:`seriea.simulation.season.SimulatedSeason.summary`.

    Returns:
        One row per team, the best at the top: a blue point for the average
        final points, a bar for the range that holds 80% of the simulated
        seasons, and an orange point for the points of today.
    """
    figure, axes = _rows_figure(list(summary.index), "Points today and at the end", "Points")
    rows = np.arange(len(summary))
    expected = summary["expected_points"]
    axes.errorbar(
        expected, rows, xerr=[expected - summary["low"], summary["high"] - expected], fmt="o",
        markersize=8, color=SERIES_COLORS[0], linewidth=2, label="at the end (80% range)",
    )  # fmt: skip
    axes.scatter(summary["points"], rows, s=55, color=SERIES_COLORS[1], label="today", zorder=3)
    _legend_below(figure, axes)
    return figure


def _rows_figure(names: Sequence[str], title: str, x_label: str) -> tuple[Figure, Axes]:
    """A figure with a named row for each team or model, the first at the top."""
    height = 1.3 + 0.3 * len(names)
    figure = Figure(figsize=(_WIDTH, height), layout="constrained", facecolor=SURFACE)
    axes = figure.subplots()
    _dress(axes, title, x_label)
    axes.set_yticks(range(len(names)), names)
    axes.set_ylim(len(names) - 0.4, -0.6)
    return figure, axes


def _legend_below(figure: Figure, axes: Axes) -> None:
    """Name the series of ``axes`` under the whole figure, where no line can be covered."""
    handles, labels = axes.get_legend_handles_labels()
    figure.legend(
        handles, labels, loc="outside lower center", ncols=len(labels), frameon=False,
        labelcolor=INK,
    )  # fmt: skip


def _write_shares(axes: Axes, shares: np.ndarray, smallest: float) -> None:
    """Write in each cell its share, from ``smallest`` up, in the ink that can be read on it."""
    dark = 0.45 * shares.max()  # beyond this the cell is dark enough for white
    for (row, column), share in np.ndenumerate(shares):
        if share >= smallest:
            ink = SURFACE if share > dark else INK
            axes.text(column, row, f"{share:.0%}", ha="center", va="center", color=ink, fontsize=8)


def _name_points(
    figure: Figure,
    axes: Axes,
    across: Sequence[float],
    up: Sequence[float],
    names: Sequence[str],
) -> None:
    """Write each name beside its point, where it covers nothing.

    Teams of similar strength have points close together. Each name tries the
    right of its point, then the left, above and below, and takes the first
    place free of the other points and of the names already written. If all
    are taken, it stays on the right.
    """
    # Everything in printer's points, the unit of the text. The axes take up
    # about 85% of the figure: a rough measure is enough to choose a side.
    size = 0.85 * 72 * np.asarray(figure.get_size_inches())
    points = np.column_stack(
        [
            np.asarray(across, dtype=float) / np.ptp(axes.get_xlim()) * size[0],
            np.asarray(up, dtype=float) / np.ptp(axes.get_ylim()) * size[1],
        ]
    )
    taken = [(x - 4, y - 4, x + 4, y + 4) for x, y in points]
    for number, name in enumerate(names):
        long, tall = 5.8 * len(name), 11.0
        x, y = points[number]
        places: list[tuple[tuple[float, float], Literal["left", "right", "center"]]] = [
            ((7, 0), "left"),
            ((-7, 0), "right"),
            ((0, 11), "center"),
            ((0, -11), "center"),
        ]
        start = {"left": 0.0, "right": -long, "center": -long / 2}
        boxes = []
        for (dx, dy), side in places:
            left, bottom = x + dx + start[side], y + dy - tall / 2
            boxes.append((left, bottom, left + long, bottom + tall))
        others = taken[:number] + taken[number + 1 :]
        free = (
            place
            for place, box in enumerate(boxes)
            if not any(_overlap(box, other) for other in others)
        )
        best = next(free, 0)
        taken.append(boxes[best])
        offset, side = places[best]
        axes.annotate(
            name, (across[number], up[number]), xytext=offset, textcoords="offset points",
            ha=side, va="center", color=INK, fontsize=9,
        )  # fmt: skip


def _overlap(one: Box, other: Box) -> bool:
    """Whether two rectangles, given as left, bottom, right and top, share any space."""
    return one[0] < other[2] and other[0] < one[2] and one[1] < other[3] and other[1] < one[3]


def _dress(axes: Axes, title: str, x_label: str = "", y_label: str = "") -> None:
    """Give a chart its title and labels, and keep everything that is not data quiet."""
    axes.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold")
    axes.set_xlabel(x_label, color=MUTED)
    axes.set_ylabel(y_label, color=MUTED)
    axes.set_axisbelow(True)
    axes.grid(color=GRID, linewidth=0.8)
    axes.tick_params(colors=MUTED, length=0, labelsize=9)
    for side in axes.spines.values():
        side.set_visible(False)


def _season_axis(axes: Axes, seasons: pd.Index, count: int) -> np.ndarray:
    """Put the seasons at 0, 1, 2... and write the name of about ``count`` of them."""
    places = np.arange(len(seasons))
    step = max(1, -(-len(seasons) // count))  # the division, rounded up
    # Counting back from the end, so that the latest season is always named.
    named = places[::-1][::step][::-1]
    axes.set_xticks(named, [str(seasons[place]) for place in named])
    return places


def _separate_cells(axes: Axes, shape: Sequence[int]) -> None:
    """Draw thin white lines between coloured cells, in place of the usual grid."""
    rows, columns = shape
    axes.grid(visible=False)
    axes.set_xticks(np.arange(columns + 1) - 0.5, minor=True)
    axes.set_yticks(np.arange(rows + 1) - 0.5, minor=True)
    axes.grid(which="minor", color=SURFACE, linewidth=1.5)
    axes.tick_params(which="minor", length=0)
