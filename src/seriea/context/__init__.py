"""Context features: the circumstances of a match, beside the strength of the teams.

The models so far know how strong each team is. Context features add what
else might change a match: how rested each side is, what it still has to play
for, how far it travelled, what else it plays besides Serie A, whom it lost
and signed in the summer. Each module adds pairs of columns to the match
table, one for each side (``home_<name>`` and ``away_<name>``), on a scale of
a few units, so that the goals models can use them as covariates (see
:class:`seriea.models.poisson.PoissonModel`).

Every feature follows the project's first rule: the value attached to a
match depends only on what was known before kick-off. The tests check it for
each feature by cutting the history short and verifying that nothing already
computed changes.

Whether a feature actually helps is decided on the tuning seasons, by the
rule recorded in ``docs/context.md``: only features that clearly improve the
forecasts are used.
"""

from __future__ import annotations

import pandas as pd

from seriea.context.fixtures import add_fixtures
from seriea.context.schedule import add_rest
from seriea.context.squad import SQUAD_COVARIATES, add_squad
from seriea.context.standings import add_standings
from seriea.context.travel import add_travel
from seriea.context.weather import WEATHER_COVARIATES, add_weather

CONTEXT_GROUPS: dict[str, tuple[str, ...]] = {
    "rest": ("rest",),
    "standings": ("europe_gap", "relegation_margin"),
    "travel": ("travel",),
    "weather": WEATHER_COVARIATES,
    "rest_all": ("rest_all",),
    "next_cup": ("next_cup",),
    "squad": SQUAD_COVARIATES,
}
"""The groups of context covariates, each judged as a whole by the selection rule.

The names are those the goals models take (each with a ``home_`` and an
``away_`` column in the table)."""


def add_context(
    matches: pd.DataFrame,
    weather: pd.DataFrame | None = None,
    cups: pd.DataFrame | None = None,
    squads: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return ``matches`` with the columns of the context features in :data:`CONTEXT_GROUPS`.

    Args:
        matches: The match table, sorted by date.
        weather: The weather of each match (see :mod:`seriea.data.weather`);
            without it, the weather columns are left out.
        cups: The matches of Serie A clubs in other competitions (see
            :mod:`seriea.data.cups`); without them, the columns of
            :mod:`seriea.context.fixtures` are left out.
        squads: The summer squad changes (see :mod:`seriea.data.squads`);
            without them, the columns of :mod:`seriea.context.squad` are left
            out.
    """
    table = add_travel(add_standings(add_rest(matches)))
    if weather is not None:
        table = add_weather(table, weather)
    if cups is not None:
        table = add_fixtures(table, cups)
    return table if squads is None else add_squad(table, squads)
