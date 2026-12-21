"""Squad changes: the goals each side lost and signed in the summer.

The table of :mod:`seriea.data.squads` gives, for every Serie A club and
season, the league goals of last season taken away by the players it let go
(``squad_lost``) and brought by the players it signed (``squad_new``), per
match. This module turns them into a pair of columns each for every match,
as the goals models take covariates (``docs/squads.md``):

* **centred on the season's median club**, so that 0 means a typical summer
  in every season, and a value that cannot be known (a promoted club's
  ``squad_lost``, a club without transfer tables, every season before the
  table's first) can be 0 too;
* **0 until the summer window closes**: before that day the moves were not
  all known yet, and a feature must use only what was known before kick-off.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SQUAD_COVARIATES = ("squad_lost", "squad_new")
"""The names of the two features (each with a ``home_`` and an ``away_`` column)."""


def add_squad(matches: pd.DataFrame, squads: pd.DataFrame) -> pd.DataFrame:
    """Add ``squad_lost`` and ``squad_new`` for both sides of every match.

    Args:
        matches: The match table, with ``season``, ``date``, ``home_team``
            and ``away_team``.
        squads: The squad changes (see :mod:`seriea.data.squads`).

    Returns:
        A copy of ``matches`` with ``home_squad_lost``, ``away_squad_lost``,
        ``home_squad_new`` and ``away_squad_new``, in goals per match.
    """
    centred = squads.copy()
    for name in SQUAD_COVARIATES:
        typical = squads.groupby("season")[name].transform("median")
        centred[name] = (squads[name] - typical).fillna(0.0)
    by_club = centred.set_index(["season", "team"])

    table = matches.copy()
    days = matches["date"].to_numpy()
    for side in ("home", "away"):
        keys = pd.MultiIndex.from_arrays([matches["season"], matches[f"{side}_team"]])
        found = by_club.reindex(keys)
        # Comparisons with a missing date (a club without a row) are false.
        known = days > found["window_closes"].to_numpy()
        for name in SQUAD_COVARIATES:
            table[f"{side}_{name}"] = np.where(known, found[name].to_numpy(dtype=float), 0.0)
    return table
