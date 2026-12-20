"""How rested each side is: the days since its previous match.

A team that played three days ago has had less time to recover than one that
played a week ago, and may also have rotated its players. The feature counts
the days since each side's previous Serie A match, in weeks, capped at two:
beyond a fortnight (after the summer, or a break for internationals) more
rest makes no further difference, and a team's very first match counts as
fully rested.

Only Serie A matches are counted here; European and cup matches come with
sub-phase 7.3. The date of a team's previous match is known before the next
one, so the feature uses no later information.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

REST_CAP_DAYS = 14
"""Rest beyond this many days counts the same as this many."""


def add_rest(matches: pd.DataFrame) -> pd.DataFrame:
    """Add ``home_rest`` and ``away_rest``: days since each side's previous match, in weeks.

    Args:
        matches: The match table, sorted by date, with ``date``,
            ``home_team`` and ``away_team``.

    Returns:
        A copy of ``matches`` with the two columns, between 1/7 (a match the
        day before) and 2 (two weeks or more, or no earlier match).
    """
    # One row per team per match, in date order, so that each team's previous
    # match is simply the row before it in its own group.
    sides = pd.concat(
        [
            pd.DataFrame(
                {
                    "row": matches.index,
                    "team": matches["home_team"],
                    "date": matches["date"],
                    "side": "home",
                }
            ),
            pd.DataFrame(
                {
                    "row": matches.index,
                    "team": matches["away_team"],
                    "date": matches["date"],
                    "side": "away",
                }
            ),
        ]
    ).sort_values("date", kind="stable")
    days = sides.groupby("team")["date"].diff().dt.days
    rest = np.minimum(days.fillna(REST_CAP_DAYS), REST_CAP_DAYS) / 7.0

    table = matches.copy()
    for side in ("home", "away"):
        chosen = (sides["side"] == side).to_numpy()
        table[f"{side}_rest"] = pd.Series(
            rest.to_numpy()[chosen], index=sides["row"].to_numpy()[chosen]
        )
    return table
