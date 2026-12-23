"""The missing regulars: how much of each team is not there.

The value of a side is the **share of its recent minutes played by those who
are not in a squad, bench included**. Which squad depends on when the
forecast is made:

* ``"last"``, the squad of its last league match, known days before. A
  regular who is injured, banned or out of favour rarely comes back the week
  after, so those missing last time are a good guess of those missing now;
* ``"today"``, the squad of the match itself, published about an hour before
  kick-off. It is worth much more, but only a forecast made in the last hour
  may use it.

In both cases:

* "recent" means its last :data:`WINDOW` league matches of the season, the
  last one included;
* 0 means that everyone who has been playing was available; 0.2, that players
  with a fifth of the minutes were not.

It is unknown, and left empty, in the first rounds (fewer than
:data:`MIN_MATCHES` matches with a line-up) and when the squads needed are
not known. The definitions were fixed before testing them
(``docs/players.md``).
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Collection

import pandas as pd

WINDOW = 10
"""How many league matches of the season, at most, the minutes are taken from."""

MIN_MATCHES = 4
"""How many of them must have a line-up."""

MIN_SQUAD = 14
"""A smaller squad means a line-up without its bench: not usable."""

SQUAD_CHOICES = ("last", "today")
"""The squads the regulars can be looked for in (see the module's description)."""

MISSING_COLUMNS = ("home_missing", "away_missing")

Squad = dict[str, float]
"""The players of a squad and the minutes each played."""


def missing_share(squads: list[Squad | None], available: Collection[str] | None = None) -> float:
    """The share of recent minutes played by those who are not available.

    Args:
        squads: The squads of the side's last matches, the latest at the end;
            ``None`` stands for a match without a line-up.
        available: The players who are available: by default, the squad of the
            last match.
    """
    known = [squad for squad in squads if squad is not None]
    last = squads[-1] if squads else None
    if last is None or len(last) < MIN_SQUAD or len(known) < MIN_MATCHES:
        return math.nan
    if available is None:
        available = last
    elif len(available) < MIN_SQUAD:
        return math.nan
    minutes: defaultdict[str, float] = defaultdict(float)
    for squad in known:
        for player, played in squad.items():
            minutes[player] += min(played, 90.0)
    absent = sum(played for player, played in minutes.items() if player not in available)
    total = sum(minutes.values())
    return absent / total if total else math.nan


def add_absences(matches: pd.DataFrame, lineups: pd.DataFrame, squad: str = "last") -> pd.DataFrame:
    """Add ``home_missing`` and ``away_missing`` to every match.

    Args:
        matches: The match table, sorted by date.
        lineups: The table of :mod:`seriea.data.lineups`. Line-ups of matches
            that are not in ``matches`` are ignored.
        squad: Which squad to look for the regulars in, one of
            :data:`SQUAD_CHOICES`.

    Returns:
        A copy of ``matches`` with the two columns, each computed only from
        the matches before; with ``"today"``, also from the names (never the
        minutes) in the squads of the match itself.

    Raises:
        ValueError: If there is no such choice of squad.
    """
    if squad not in SQUAD_CHOICES:
        raise ValueError(f"Unknown squad {squad!r}; available: {', '.join(SQUAD_CHOICES)}")
    squads: dict[tuple[str, ...], Squad] = {}
    names = ["season", "home_team", "away_team", "team", "player", "minutes"]
    for season, home, away, team, player, minutes in lineups[names].itertuples(index=False):
        squads.setdefault((season, home, away, team), {})[player] = minutes

    history: defaultdict[tuple[str, str], list[Squad | None]] = defaultdict(list)
    values = []
    teams = matches[["season", "home_team", "away_team"]]
    played = matches["home_goals"].notna()
    for (season, home, away), over in zip(teams.itertuples(index=False), played, strict=True):
        row = []
        for team in (home, away):
            # Only the names: the minutes tell what happened in the match.
            today = set(squads.get((season, home, away, team), {})) if squad == "today" else None
            row.append(missing_share(history[season, team][-WINDOW:], today))
        values.append(row)
        # Only now does the match become part of what is known. One still to
        # be played says nothing about the next.
        if over:
            for team in (home, away):
                history[season, team].append(squads.get((season, home, away, team)))
    added = pd.DataFrame(values, columns=list(MISSING_COLUMNS), index=matches.index, dtype=float)
    return matches.assign(**{name: added[name] for name in MISSING_COLUMNS})
