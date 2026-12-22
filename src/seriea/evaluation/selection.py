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

The same rule decides the *model + market* track (see
:mod:`seriea.models.market`): the model's share in the combination with the
market is kept only if it beats the market alone by one standard error. And
so does the expected goals model (:mod:`seriea.models.expected_goals`): it is
kept only if it beats the Dixon-Coles model it is built on (:func:`gain_over`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import pandas as pd

from seriea.evaluation.backtest import Model, walk_forward
from seriea.evaluation.metrics import paired_difference, score_forecast
from seriea.evaluation.report import common_matches
from seriea.models.dixon_coles import DixonColesModel
from seriea.models.market import MarketModel
from seriea.models.poisson import PoissonModel
from seriea.seasons import Season

SELECTION_THRESHOLD = 1.0
"""How many standard errors a group's gain must reach to be kept."""

MARKET_WEIGHTS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0)
"""The model's shares tried in the model + market combination, fixed in advance:
finer near zero, where a model that adds a little to the market would land."""


def is_selected(gain: float, standard_error: float) -> bool:
    """The selection rule: a positive RPS gain of at least one standard error."""
    return gain > 0 and gain >= SELECTION_THRESHOLD * standard_error


@dataclass(frozen=True)
class Gain:
    """How much one model improves on another, and what the rule says of it.

    Attributes:
        rps: The model's average RPS.
        reference_rps: The average RPS of the model it is compared with.
        gain: The second minus the first: positive when the model is better.
        standard_error: The standard error of the gain, match by match.
        selected: Whether the gain passes the selection rule.
    """

    rps: float
    reference_rps: float
    gain: float
    standard_error: float
    selected: bool


def gain_over(
    matches: pd.DataFrame, seasons: Sequence[Season], model: Model, reference: Model
) -> Gain:
    """Backtest ``model`` and ``reference`` on ``seasons`` and apply the rule to the difference.

    Only the matches both models forecast are compared.
    """
    forecasts = {
        "model": walk_forward(matches, model, seasons),
        "reference": walk_forward(matches, reference, seasons),
    }
    common = common_matches(forecasts)
    rps = {
        name: score_forecast(forecast.loc[common], matches["result"])["rps"]
        for name, forecast in forecasts.items()
    }
    difference, error = paired_difference(rps["model"], rps["reference"])
    return Gain(
        rps=float(rps["model"].mean()),
        reference_rps=float(rps["reference"].mean()),
        gain=-difference,  # a lower score is better, so a gain is a negative difference
        standard_error=error,
        selected=is_selected(-difference, error),
    )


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


def compare_market_weights(
    matches: pd.DataFrame,
    seasons: Sequence[Season],
    weights: Sequence[float] = MARKET_WEIGHTS,
    source: str = "avg",
) -> pd.DataFrame:
    """Backtest the model + market combination with each share of the model, and apply the rule.

    The expected goals of the model and of the market are computed once
    (the model's weekly fits are the slow part) and combined with each share.

    Args:
        matches: The match table, sorted by date.
        seasons: The seasons to forecast; the tuning seasons, when choosing.
        weights: The model's shares to try; 0, the market alone, is the
            reference, and is added if missing.
        source: Which odds (see :class:`~seriea.models.market.MarketModel`).

    Returns:
        One row per share, indexed by it: the RPS, the gain over the market
        alone (positive is better), the standard error of that gain and
        whether the rule keeps that share. The share to use is the one with
        the lowest RPS, if the rule keeps it; otherwise the market alone.
    """
    shares = sorted({0.0, *weights})
    table = MarketModel(source=source).add_features(matches)
    forecasts = {
        share: walk_forward(table, _Prepared(MarketModel(weight=share, source=source)), seasons)
        for share in shares
    }
    common = common_matches({str(share): forecast for share, forecast in forecasts.items()})
    rps = {
        share: score_forecast(forecast.loc[common], matches["result"])["rps"]
        for share, forecast in forecasts.items()
    }

    rows = []
    for share in shares:
        difference, error = paired_difference(rps[share], rps[0.0])
        gain = -difference if share else 0.0
        rows.append(
            {
                "weight": share,
                "rps": float(rps[share].mean()),
                "rps_gain": gain,
                "standard_error": error if share else 0.0,
                "selected": bool(share) and is_selected(gain, error),
            }
        )
    return pd.DataFrame(rows).set_index("weight")


class _Prepared(Model):
    """A model run on a table that already holds its features: it does not add them again."""

    def __init__(self, model: Model) -> None:
        self.model = model
        self.name = model.name

    def fit(self, train: pd.DataFrame) -> None:
        self.model.fit(train)

    def predict(self, test: pd.DataFrame) -> pd.DataFrame:
        return self.model.predict(test)
