"""Quick overviews of the match table.

Before modelling anything it helps to know what the data contains: how many
matches each season has, how many goals are typically scored, and above all
which information is available when. Shots, for example, are only recorded
from 2005-06, and closing odds only from 2019-20. A model that relies on them
can only be trained on those seasons.

The function here produces that overview. ``seriea info`` prints it, and
notebooks can call it directly.
"""

from __future__ import annotations

import pandas as pd

COVERAGE_COLUMNS = {
    "shots": "home_shots",
    "xg_understat": "home_xg_understat",
    "xg_fd": "home_xg",  # xG published by football-data.co.uk
    "odds": "odds_avg_home",
    "closing_odds": "odds_avg_close_home",
    "pinnacle_close": "odds_pinnacle_close_home",
}
"""Groups of information whose availability we report.

Each group (left) is represented by one of its columns (right): the columns of
a group always appear together, so checking one tells us about all of them.
"""


def season_overview(matches: pd.DataFrame) -> pd.DataFrame:
    """Summarise the match table with one row per season.

    Columns of the result:

    * ``matches`` and ``teams``: how many of each the season has;
    * ``goals_per_game``: average total goals per match;
    * ``home_win_%``: share of matches won by the home team;
    * one ``<group>_%`` column per entry of :data:`COVERAGE_COLUMNS`: the share
      of the season's matches for which that information is available
      (100 = every match, 0 = none).

    Args:
        matches: The match table, as returned by ``load_matches()``.

    Returns:
        A table indexed by season label, oldest season first.
    """
    rows = []
    for season, games in matches.groupby("season", sort=True):
        teams = set(games["home_team"]) | set(games["away_team"])
        row: dict[str, object] = {
            "season": season,
            "matches": len(games),
            "teams": len(teams),
            "goals_per_game": round(float((games["home_goals"] + games["away_goals"]).mean()), 2),
            # The mean of a True/False column is the share of True values.
            "home_win_%": round(100 * float((games["result"] == "H").mean()), 1),
        }
        for label, column in COVERAGE_COLUMNS.items():
            row[f"{label}_%"] = round(100 * float(games[column].notna().mean()))
        rows.append(row)
    return pd.DataFrame(rows).set_index("season")
