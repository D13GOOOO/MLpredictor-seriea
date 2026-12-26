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

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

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
    in a legend otherwise.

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
        axes.legend(frameon=False, labelcolor=INK, ncols=len(ends), loc="best")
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
