"""What each side did lately: form, chances, and results nobody expected.

Every function here adds pairs of columns to the match table, one for each
side (``home_<name>`` and ``away_<name>``), computed from the matches that
side played **on earlier days**:

``played``, ``points``, ``scored``, ``conceded`` (:func:`add_form`)
    How many matches the side has played this season, and its points and
    goals a match over the last five. The "form" of every newspaper. It
    takes no account of the opponents: three wins against the last three
    of the table look like three wins against the first three.
``shots_for``, ``shots_against``, ``xg_for``, ``xg_against`` (:func:`add_chances`)
    Shots on target and expected goals a match, over the last ten. Chances
    say more than goals about how a side plays (``docs/xg.md``).
``surprise``, ``surprise_last`` (:func:`add_surprise`)
    How much better than *expected* the side did: its goal difference minus
    the one the bookmakers' odds of that same match expected. Unlike form it
    knows the opponents, since the odds did. The last match has a column of
    its own because its result is the one no odds have taken in yet.
``venue`` (:func:`add_venue`)
    The same surprise, over two years, counting only matches at home for the
    home side and only matches away for the away side. Every model of the
    project gives all teams one home advantage; this column is where a side
    unusually strong on its own ground would show.

**The numbers of matches** (five, ten, two years) and the least that make an
average worth having are the usual ones, fixed before looking at any result,
not tuned.

**Unknown is left empty.** In the first matches of a season, or before a
statistic existed, there is nothing to average, and the value is missing. It
is not replaced with a guess here: what to do about it depends on the model
that will read the table.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from seriea.models.expected_goals import (
    FOOTBALL_DATA,
    SHOTS_ON_TARGET,
    UNDERSTAT,
    ChanceSource,
    best_source,
    numbers,
)

FORM_MATCHES = 5
"""How many matches the form and the average surprise look back."""

FORM_MINIMUM = 3
"""How many of them are needed."""

CHANCE_MATCHES = 10
"""How many matches the shots and the expected goals look back."""

CHANCE_MINIMUM = 4
"""How many of them must have the statistic."""

VENUE_DAYS = 730
"""How far back the surprises on one kind of ground are counted: two years."""

VENUE_MINIMUM = 10
"""How many of them are needed: about half a season's."""

Pair = tuple[np.ndarray, np.ndarray]
"""One value per match for the home side, and one for the away side."""


def add_form(matches: pd.DataFrame) -> pd.DataFrame:
    """Add matches played, points, goals scored and conceded, for both sides.

    Args:
        matches: The match table, sorted by date. Matches still to be played
            may stand at the end.
    """
    home, away = _goals(matches)
    # 3 for a win, 1 for a draw, 0 for a defeat; NaN if not played yet.
    points = [
        np.where(np.isnan(gap), np.nan, np.where(gap > 0, 3.0, np.where(gap == 0, 1.0, 0.0)))
        for gap in (home - away, away - home)
    ]
    table = matches.copy()
    for name, pair in {
        "points": (points[0], points[1]),
        "scored": (home, away),
        "conceded": (away, home),
    }.items():
        _add_recent_mean(table, name, pair, FORM_MATCHES, FORM_MINIMUM)

    sides = _sides(matches, (home, away))
    over = sides["value"].notna().astype(int)
    before = over.groupby([sides["season"], sides["team"]]).cumsum() - over
    _put(table, "played", sides, before)
    return table


def add_chances(matches: pd.DataFrame) -> pd.DataFrame:
    """Add the shots on target and the expected goals, for and against, of both sides.

    The expected goals come from the best source each match has (see
    :mod:`seriea.models.expected_goals`), as published: putting the sources
    on one scale needs the totals of the season, which are not known while
    it is being played.
    """
    table = matches.copy()
    for name, sources in {"shots": (SHOTS_ON_TARGET,), "xg": (UNDERSTAT, FOOTBALL_DATA)}.items():
        home, away = _best_chances(matches, sources)
        _add_recent_mean(table, f"{name}_for", (home, away), CHANCE_MATCHES, CHANCE_MINIMUM)
        _add_recent_mean(table, f"{name}_against", (away, home), CHANCE_MATCHES, CHANCE_MINIMUM)
    return table


def add_surprise(matches: pd.DataFrame, expected: Pair) -> pd.DataFrame:
    """Add the surprise of the last match, and the average of the last five, for both sides.

    Args:
        matches: The match table, sorted by date.
        expected: The goals the market expected from the two sides of each
            match (:func:`seriea.models.past_odds.priced_goals`). Those of a
            match are only used, with its score, for the matches after it.
    """
    table = matches.copy()
    surprise = _surprise(matches, expected)
    _add_recent_mean(table, "surprise", surprise, FORM_MATCHES, FORM_MINIMUM)
    _add_recent_mean(table, "surprise_last", surprise, 1, 1)
    return table


def add_venue(matches: pd.DataFrame, expected: Pair) -> pd.DataFrame:
    """Add the average surprise of each side on the kind of ground it now plays on.

    Args:
        matches: The match table, sorted by date.
        expected: As in :func:`add_surprise`.
    """
    table = matches.copy()
    for side, surprise in zip(("home", "away"), _surprise(matches, expected), strict=True):
        values = np.full(len(matches), np.nan)
        rows = pd.Series(np.arange(len(matches)))
        for _, own in rows.groupby(matches[f"{side}_team"].to_numpy()):
            place = own.to_numpy()
            dated = pd.Series(surprise[place], index=pd.DatetimeIndex(matches["date"].iloc[place]))
            # closed="left" leaves out the day of the match itself.
            window = dated.rolling(f"{VENUE_DAYS}D", closed="left", min_periods=VENUE_MINIMUM)
            values[place] = window.mean().to_numpy()
        table[f"{side}_venue"] = values
    return table


def _goals(matches: pd.DataFrame) -> Pair:
    """The goals of both sides, NaN where the match is still to be played."""
    return numbers(matches, "home_goals"), numbers(matches, "away_goals")


def _surprise(matches: pd.DataFrame, expected: Pair) -> Pair:
    """Each side's goal difference minus the expected one: opposite for the two sides."""
    home, away = _goals(matches)
    surprise = (home - away) - (expected[0] - expected[1])
    return surprise, -surprise


def _best_chances(matches: pd.DataFrame, sources: tuple[ChanceSource, ...]) -> Pair:
    """The chances of both sides from the first source that knows each match, or NaN."""
    best = best_source(matches, sources)
    home, away = np.full(len(matches), np.nan), np.full(len(matches), np.nan)
    for number, source in enumerate(sources):
        home = np.where(best == number, numbers(matches, source.home), home)
        away = np.where(best == number, numbers(matches, source.away), away)
    return home, away


def _sides(matches: pd.DataFrame, pair: Pair) -> pd.DataFrame:
    """Two rows per match, one for each side, in the order the matches were played.

    A team plays at most once a day, so within a team the row above is always
    the match before.
    """
    count = len(matches)
    return pd.DataFrame(
        {
            "row": np.tile(np.arange(count), 2),
            "at_home": np.repeat([True, False], count),
            "season": np.tile(matches["season"].to_numpy(), 2),
            "team": np.concatenate([matches["home_team"], matches["away_team"]]),
            "value": np.concatenate(pair),
        }
    ).sort_values("row", kind="stable", ignore_index=True)


def _add_recent_mean(
    table: pd.DataFrame, name: str, pair: Pair, matches_back: int, minimum: int
) -> None:
    """Add to ``table`` the average of ``pair`` over each side's last matches of the season.

    ``shift(1)`` moves every value one match later, so that the average
    written beside a match ends with the match before it.
    """
    sides = _sides(table, pair)
    by_team = sides.groupby(["season", "team"], sort=False)["value"]
    recent = by_team.transform(
        lambda values: values.shift(1).rolling(matches_back, min_periods=minimum).mean()
    )
    _put(table, name, sides, recent)


def _put(table: pd.DataFrame, name: str, sides: pd.DataFrame, values: pd.Series) -> None:
    """Write one value per side back beside its match, as ``home_<name>`` and ``away_<name>``."""
    at_home = sides["at_home"].to_numpy()
    table[f"home_{name}"] = values.to_numpy()[at_home]
    table[f"away_{name}"] = values.to_numpy()[~at_home]
