"""Deciding which context features the model keeps.

**The problem.** Every new feature is a temptation: on any set of matches,
adding it will change the forecasts a little, and about half of the time
for the better, by pure chance. A model that keeps every feature that
happened to help ends up learning noise, and forecasts new matches worse.

**The rule**, fixed before any feature was tried (see ``docs/context.md``):
a group of features is kept only if, on the tuning seasons, adding it to the
Dixon-Coles model lowers the ranked probability score by **at least one
standard error** of the match-by-match difference. One standard error is a
deliberately permissive bar (the usual one in science is about two),
because the owner of the project wants every piece of information that
helps; but it still keeps out gains that are plainly noise. The test seasons
play no part in the choice.

Features are compared in *groups*: the features that describe the same
thing (the two standings numbers, say) enter or leave together.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

from seriea.evaluation.backtest import walk_forward
from seriea.evaluation.metrics import paired_difference, score_forecast
from seriea.evaluation.report import common_matches
from seriea.models.dixon_coles import DixonColesModel
from seriea.models.poisson import PoissonModel
from seriea.seasons import Season

SELECTION_THRESHOLD = 1.0
"""How many standard errors a group's gain must reach to be kept."""


def is_selected(gain: float, standard_error: float) -> bool:
    """The selection rule: a positive RPS gain of at least one standard error."""
    return gain > 0 and gain >= SELECTION_THRESHOLD * standard_error


def compare_feature_groups(
    matches: pd.DataFrame,
    seasons: Sequence[Season],
    groups: Mapping[str, Sequence[str]],
    model: type[PoissonModel] = DixonColesModel,
) -> pd.DataFrame:
    """Backtest the model without, then with each group of features, and apply the rule.

    Args:
        matches: The match table, sorted by date, with the features' columns.
        seasons: The seasons to forecast; the tuning seasons, when choosing.
        groups: For each group, the names of its covariates (see
            :class:`~seriea.models.poisson.PoissonModel`).
        model: The goals model to add the features to.

    Returns:
        One row per group, in the order given, with its covariates, the RPS
        of the model with them, the gain over the model without them
        (positive is better), the standard error of that gain and whether the
        rule keeps the group. All on the matches every version forecast.
    """
    forecasts = {"": walk_forward(matches, model(), seasons)}
    for name, covariates in groups.items():
        forecasts[name] = walk_forward(matches, model(covariates=covariates), seasons)
    common = common_matches(forecasts)
    rps = {
        name: score_forecast(forecast.loc[common], matches["result"])["rps"]
        for name, forecast in forecasts.items()
    }

    rows = []
    for name, covariates in groups.items():
        difference, error = paired_difference(rps[name], rps[""])
        gain = -difference  # a lower score is better, so a gain is a negative difference
        rows.append(
            {
                "group": name,
                "covariates": ", ".join(covariates),
                "rps": float(rps[name].mean()),
                "rps_gain": gain,
                "standard_error": error,
                "selected": is_selected(gain, error),
            }
        )
    return pd.DataFrame(rows).set_index("group")
