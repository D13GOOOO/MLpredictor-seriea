"""The missing regulars: how much of each team was not there last time.

A regular who is injured, banned or out of favour rarely comes back the week
after, and everybody can see it days before the next match. The value of a
side is the **share of its recent minutes played by those who were not in the
squad, bench included, of its last league match**:

* "recent" means its last :data:`WINDOW` league matches of the season, the
  last one included;
* 0 means that everyone who has been playing was available; 0.2, that players
  with a fifth of the minutes were not.

It is unknown, and left empty, in the first rounds (fewer than
:data:`MIN_MATCHES` matches with a line-up) and when the last match has no
line-up. The definition was fixed before testing it (``docs/players.md``).
"""

from __future__ import annotations

import math
from collections import defaultdict

import pandas as pd

WINDOW = 10
"""How many league matches of the season, at most, the minutes are taken from."""

MIN_MATCHES = 4
"""How many of them must have a line-up."""

MIN_SQUAD = 14
"""A smaller squad for the last match means a line-up without its bench: not usable."""

MISSING_COLUMNS = ("home_missing", "away_missing")

Squad = dict[str, float]
"""The players of a squad and the minutes each played."""


def missing_share(squads: list[Squad | None]) -> float:
    """The value of a side whose last matches had these ``squads``, the latest at the end.

    ``None`` stands for a match without a line-up.
    """
    known = [squad for squad in squads if squad is not None]
    last = squads[-1] if squads else None
    if last is None or len(last) < MIN_SQUAD or len(known) < MIN_MATCHES:
        return math.nan
    minutes: defaultdict[str, float] = defaultdict(float)
    for squad in known:
        for player, played in squad.items():
            minutes[player] += min(played, 90.0)
    absent = sum(played for player, played in minutes.items() if player not in last)
    total = sum(minutes.values())
    return absent / total if total else math.nan


def add_absences(matches: pd.DataFrame, lineups: pd.DataFrame) -> pd.DataFrame:
    """Add ``home_missing`` and ``away_missing`` to every match.

    Args:
        matches: The match table, sorted by date.
        lineups: The table of :mod:`seriea.data.lineups`. Line-ups of matches
            that are not in ``matches`` are ignored.

    Returns:
        A copy of ``matches`` with the two columns, each computed only from
        the matches before.
    """
    squads: dict[tuple[str, ...], Squad] = {}
    names = ["season", "home_team", "away_team", "team", "player", "minutes"]
    for season, home, away, team, player, minutes in lineups[names].itertuples(index=False):
        squads.setdefault((season, home, away, team), {})[player] = minutes

    history: defaultdict[tuple[str, str], list[Squad | None]] = defaultdict(list)
    values = []
    teams = matches[["season", "home_team", "away_team"]]
    played = matches["home_goals"].notna()
    for (season, home, away), over in zip(teams.itertuples(index=False), played, strict=True):
        values.append([missing_share(history[season, team][-WINDOW:]) for team in (home, away)])
        # Only now does the match become part of what is known. One still to
        # be played says nothing about the next.
        if over:
            for team in (home, away):
                history[season, team].append(squads.get((season, home, away, team)))
    added = pd.DataFrame(values, columns=list(MISSING_COLUMNS), index=matches.index, dtype=float)
    return matches.assign(**{name: added[name] for name in MISSING_COLUMNS})
