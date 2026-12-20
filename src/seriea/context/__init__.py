"""Context features: the circumstances of a match, beside the strength of the teams.

The models so far know how strong each team is. Context features add what
else might change a match: how rested each side is, what it still has to play
for, who its coach is, how far it travelled. Each module adds pairs of
columns to the match table, one for each side (``home_<name>`` and
``away_<name>``), on a scale of a few units, so that the goals models can use
them as covariates (see :class:`seriea.models.poisson.PoissonModel`).

Every feature follows the project's first rule: the value attached to a
match depends only on what was known before kick-off. The tests check it for
each feature by cutting the history short and verifying that nothing already
computed changes.

Whether a feature actually helps is decided on the tuning seasons, by the
rule recorded in ``docs/context.md``: only features that clearly improve the
forecasts are used.
"""
