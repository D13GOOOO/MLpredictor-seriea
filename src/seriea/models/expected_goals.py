"""The expected goals model: Dixon-Coles strengths fitted on chances as well as goals.

**Why.** Goals are rare, and luck decides many of them: a side can create five
clear chances and lose 0-1. A model that learns from the goals alone takes
that match as evidence that the side attacks badly. *Expected goals* (xG)
add up, over every shot of a side, the probability that a shot like that
becomes a goal. They measure the chances a side created, which vary less from
match to match than the few that went in, so strengths fitted on them should
settle on the truth sooner.

**How.** The model is the Dixon-Coles model of
:mod:`seriea.models.dixon_coles`, with one change: the attack and defence
strengths are fitted not on the goals of each side but on a mix::

    (1 - share) * goals + share * chances

With a share of 0 it is exactly the Dixon-Coles model; with a share of 1 the
goals no longer matter for the strengths. The formula of the Poisson
likelihood works for a mix as it does for whole goals, although 1.37 goals
can never be scored: what matters is that the *average* is right (statisticians
call this a *quasi-likelihood*). ``rho``, which describes how often real
scores such as 0-0 happen, is still estimated on the real goals.

**Where the chances come from.** No source covers every season, so each match
uses the best one that has both of its sides (:data:`CHANCE_SOURCES`):
Understat's xG, then football-data.co.uk's, then the shots on target, a
cruder measure of the same thing available since 2005-06. A match with none
of them counts with its goals alone.

**One scale for all.** A shot on target is not a goal, the two xG providers
use different formulas, and even the count of shots on target has changed
over the years. :func:`chances_in_goals` therefore multiplies the chances of
each source and season by one number, so that on the whole they add up to the
goals of the matches they describe. Which side created more, and by how much,
is untouched.

The method was written down in ``docs/xg.md`` before it was tried on any
season, together with the rule for choosing the share.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from seriea.data.understat import XG_COLUMNS
from seriea.models.dixon_coles import DixonColesModel


@dataclass(frozen=True)
class ChanceSource:
    """One measure of the chances created in a match.

    Attributes:
        name: A short label for reports.
        home: The column with the home side's value.
        away: The column with the away side's value.
        usual_rate: How many goals one unit of the measure is usually worth:
            1 for expected goals, by definition, and less for a shot.
    """

    name: str
    home: str
    away: str
    usual_rate: float


UNDERSTAT = ChanceSource("Understat xG", XG_COLUMNS[0], XG_COLUMNS[1], 1.0)
"""Understat's xG: 2015-16 to 2024-25, and part of 2025-26."""

FOOTBALL_DATA = ChanceSource("football-data xG", "home_xg", "away_xg", 1.0)
"""The xG published by football-data.co.uk from 2026-27."""

SHOTS_ON_TARGET = ChanceSource(
    "shots on target", "home_shots_on_target", "away_shots_on_target", 0.29
)
"""Shots on target, from 2005-06. The usual rate is the goals scored per shot on
target in the tuning seasons, 2005-06 to 2014-15."""

CHANCE_SOURCES: tuple[ChanceSource, ...] = (UNDERSTAT, FOOTBALL_DATA, SHOTS_ON_TARGET)
"""Every source, best first."""

LEVEL_EVIDENCE = 100.0
"""How much evidence, in units of the measure, stands behind a source's usual rate.

It works like a prior: a season's own level counts little while its chances
add up to much less than this (the first matchdays of August), and decides
almost alone once they add up to much more (a full season has about a
thousand expected goals)."""


def chances_in_goals(
    matches: pd.DataFrame, sources: Sequence[ChanceSource] = CHANCE_SOURCES
) -> tuple[np.ndarray, np.ndarray]:
    """The chances each side created in each match, on the scale of goals.

    The scale is computed from the matches given, so to avoid any look-ahead
    they must all have been played before the forecast being made.

    Args:
        matches: Matches already played, with ``season``, the goals, and
            whichever of the sources' columns exist (a missing column is
            the same as a column of missing values).
        sources: The sources to use, best first.

    Returns:
        The chances of the home and of the away sides, one value per match;
        empty (NaN) where no source has both sides.
    """
    count = len(matches)
    home, away = np.full(count, np.nan), np.full(count, np.nan)
    best = best_source(matches, sources)
    goals = numbers(matches, "home_goals") + numbers(matches, "away_goals")
    season, labels = pd.factorize(matches["season"])

    for number, source in enumerate(sources):
        home_value, away_value = numbers(matches, source.home), numbers(matches, source.away)
        used = best == number
        if not used.any():
            continue
        # np.bincount adds up the goals and the chances of each season.
        scored = np.bincount(season[used], goals[used], len(labels))
        created = np.bincount(season[used], (home_value + away_value)[used], len(labels))
        level = (scored + LEVEL_EVIDENCE * source.usual_rate) / (created + LEVEL_EVIDENCE)
        home[used] = home_value[used] * level[season[used]]
        away[used] = away_value[used] * level[season[used]]
    return home, away


def best_source(
    matches: pd.DataFrame, sources: Sequence[ChanceSource] = CHANCE_SOURCES
) -> np.ndarray:
    """Which source each match uses: the first that knows both of its sides.

    Returns:
        For each match, the position of its source in ``sources``; -1 if it
        has none.
    """
    best = np.full(len(matches), -1)
    for number, source in enumerate(sources):
        known = np.isfinite(numbers(matches, source.home) + numbers(matches, source.away))
        best[(best < 0) & known] = number
    return best


def numbers(matches: pd.DataFrame, name: str) -> np.ndarray:
    """A column as plain numbers, with NaN for missing values or a missing column."""
    if name not in matches.columns:
        return np.full(len(matches), np.nan)
    values: np.ndarray = matches[name].to_numpy(dtype=float, na_value=np.nan)
    return values


class ExpectedGoalsModel(DixonColesModel):
    """The Dixon-Coles model, its strengths fitted on a mix of goals and chances.

    Args:
        share: The share of the chances in the mix, from 0 (goals only) to 1
            (chances only).
        window_days, ridge, half_life_days, covariates: As in
            :class:`~seriea.models.dixon_coles.DixonColesModel`.
        sources: Where the chances come from, best first; every source by
            default.
        shares: One share per source, in the order of ``sources``, instead of
            the single ``share``: a better measure may deserve more weight.

    The defaults, a share of 0.2, a half-life of 270 days and a ridge of 3,
    won the search of ``seriea tune-xg`` on the tuning seasons 2005-06 to
    2014-15, where the chances are shots on target (see ``docs/xg.md``). The
    search preferred a shorter memory than the Dixon-Coles model's year: a
    steadier signal needs fewer matches.

    Raises:
        ValueError: If a share is not between 0 and 1, or there is not one per
            source.
    """

    name = "expected-goals"

    def __init__(
        self,
        share: float = 0.2,
        window_days: int = 5840,
        ridge: float = 3.0,
        half_life_days: float | None = 270.0,
        covariates: Sequence[str] = (),
        sources: Sequence[ChanceSource] = CHANCE_SOURCES,
        shares: Sequence[float] | None = None,
    ) -> None:
        shares = [share] * len(sources) if shares is None else shares
        if len(shares) != len(sources):
            raise ValueError(f"Need one share per source: got {len(shares)} for {len(sources)}")
        for value in shares:
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"The share of the chances must be between 0 and 1, not {value}")
        super().__init__(
            window_days=window_days,
            ridge=ridge,
            half_life_days=half_life_days,
            covariates=covariates,
        )
        self.share = share
        self.shares = tuple(shares)
        self.sources = tuple(sources)
        if self.sources != CHANCE_SOURCES:
            self.name += f" ({', '.join(source.name for source in self.sources)})"

    def _strength_matches(self, window: pd.DataFrame) -> pd.DataFrame:
        """The window's matches, with the mix of goals and chances in the place of the goals."""
        if not any(self.shares):
            return window
        # The share of each match's source. Matches without one (-1) take the
        # last share here, which is harmless: they use their goals below.
        share = np.array(self.shares)[best_source(window, self.sources)]
        mixed = {}
        chances = chances_in_goals(window, self.sources)
        for column, created in zip(("home_goals", "away_goals"), chances, strict=True):
            goals = numbers(window, column)
            mix = (1.0 - share) * goals + share * created
            # Without chances the goals are all there is to learn from.
            mixed[column] = np.where(np.isnan(created), goals, mix)
        return window.assign(**mixed)
