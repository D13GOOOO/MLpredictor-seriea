"""Time-decay weights: making recent matches count more than old ones.

**The problem.** Football changes. The clearest example in our data is the
home advantage of Serie A: worth about 72 Elo points in 2005-15, it fell to
about 35 in 2015-26 (and almost vanished in 2020-21, when matches were played
without fans). A model fitted on the last ten seasons with every match
counting the same keeps expecting the home advantage of the old days, and
gives home sides a few points too much (see ``docs/evaluation.md``).

Cutting the training data to fewer seasons is a blunt fix: it throws away
information, and a match from three seasons ago is still either all in or
all out. A smoother way is to keep every match but let its influence fade
with age.

**The rule.** Each past match gets a *weight* between 0 and 1, which halves
every time a fixed span of time, the *half-life*, goes by::

    weight = 0.5 ** (age_in_days / half_life_days)

With a half-life of one year, a match played today counts 1, one played a
year ago counts 0.5, two years ago 0.25, three years ago 0.125, and so on: old
matches are never thrown away, they just count less and less. This is the
same exponential decay used by Dixon and Coles (1997) in their classic model
of football scores, which phase 6 of this project implements
(:mod:`seriea.models.dixon_coles`).

The age is measured from a *reference date*, normally the date of the most
recent training match. A match later than the reference date has no place in
the training data, so it is treated as a mistake (a look-ahead), not quietly
given a weight above 1.

Models that use these weights pass them to their fitting procedure (for the
Elo model, :func:`seriea.models.ordered_logit.fit_ordered_logit`). Which
half-life works best is an empirical question, answered on the tuning
seasons by :func:`seriea.evaluation.tuning.tune_elo`.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

_SECONDS_PER_DAY = 86_400.0


def check_half_life(half_life_days: float | None) -> None:
    """Refuse a half-life that has no meaning: zero, negative or not a number.

    ``None`` (no decay) and infinity (the same thing, written as a number) are
    accepted. Models call this when they are created, so that a wrong setting
    is caught at once rather than halfway through a long backtest.

    Raises:
        ValueError: If ``half_life_days`` is not a positive number.
    """
    # Written as "not > 0" so that NaN, which fails every comparison, is
    # refused too.
    if half_life_days is not None and not half_life_days > 0:
        raise ValueError(f"The half-life must be a positive number of days, not {half_life_days}")


def decay_weights(
    dates: pd.Series, reference: pd.Timestamp, half_life_days: float | None
) -> np.ndarray:
    """Weigh matches by their age: 1 on the reference date, halving every half-life.

    Args:
        dates: The date of each match.
        reference: The date from which ages are measured, usually that of the
            latest match the model is fitted on. No match may be later.
        half_life_days: After how many days a match counts half as much.
            ``None`` (or infinity) switches the decay off: every match gets a
            weight of 1, which is how models were fitted before this module.

    Returns:
        One weight per match, in the order of ``dates``, each greater than 0
        and at most 1.

    Raises:
        ValueError: If the half-life is not a positive number, if a date is
            missing, or if a match is later than ``reference``.
    """
    check_half_life(half_life_days)
    if dates.isna().any():
        raise ValueError("Every match needs a date to be given a weight")

    ages = (reference - dates).dt.total_seconds().to_numpy(dtype=float) / _SECONDS_PER_DAY
    if (ages < 0).any():
        latest = dates.max()
        raise ValueError(
            f"A match on {latest:%Y-%m-%d} is after the reference date {reference:%Y-%m-%d}"
        )

    if half_life_days is None or math.isinf(half_life_days):
        return np.ones(len(ages))
    weights: np.ndarray = 0.5 ** (ages / half_life_days)
    return weights


def check_weights(weights: np.ndarray | None, count: int) -> np.ndarray:
    """Return the weights as numbers, or equal weights if there are none; refuse unusable ones.

    Every fit that accepts weights (the ordered logit of the Elo model, the
    Poisson strengths) checks them here, so they all follow the same rules.

    Raises:
        ValueError: If there is not one weight per match, if a weight is
            negative or missing, or if they are all zero, which would leave
            nothing to learn from.
    """
    if weights is None:
        return np.ones(count)
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (count,):
        raise ValueError(f"Need one weight per match: got {weights.size} for {count} matches")
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Every weight must be a finite number, zero or more")
    if not weights.sum() > 0:
        raise ValueError("At least one match needs a weight above zero")
    return weights
