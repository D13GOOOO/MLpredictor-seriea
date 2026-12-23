"""Were past simulations right?

A simulation says *"Napoli 35%"* and Napoli wins the title, or does not:
from one season nobody can tell whether 35% was right. Over many seasons,
teams and moments, one can. Here the simulation is run at several points of
seasons that are over, knowing only the matches played before, and judged in
three ways:

* **CRPS** (*continuous ranked probability score*) of each team's final points:
  the average distance between forecast and truth, in points, which also
  rewards an honest width. Lower is better;
* **inside_80**: how often the final points fall in the range that should
  hold them 80% of the times. Less than 80% means too sure of itself;
* the **log loss** of the title, the top four and relegation, and the
  frequency with which events given a certain probability happened.

The reference, *points only*, plays the matches left with teams all equally
strong: it knows the table and nothing else. What the model adds to it is the
value of knowing the teams.

**What counts as the truth** is the table as decided on the pitch. Points
taken away by the sports judges (Juventus's 10 in 2022-23, for example) cannot
be foreseen from football data, and are ignored on both sides.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import pairwise

import numpy as np
import pandas as pd

from seriea.models.past_odds import PastOddsModel
from seriea.models.poisson import TeamStrengths
from seriea.simulation.rules import RELEGATED, Scores, final_table
from seriea.simulation.season import FIRST_PLAY_OFF_SEASON, WEEKLY_DRIFT, simulate

CHECKPOINTS: tuple[float, ...] = (0.0, 0.13, 0.26, 0.5, 0.74, 0.87)
"""How much of the season has been played when the simulation is run: about
after 0, 5, 10, 19, 28 and 33 rounds."""

BACKTEST_SIMULATIONS = 2000
"""How many seasons per moment: fewer than in a real forecast, as there are many moments."""

PLAY_OFF_WINNERS: Mapping[str, tuple[str, str]] = {"2022-23": ("Verona", "Spezia")}
"""The play-offs really played (winner, loser), which are not in the match table."""

EVENTS = ("title", "top_4", "relegation")
"""The events whose probabilities are judged."""

MODEL, REFERENCE = "past-odds", "points only"

DRIFT_GRID: tuple[float, ...] = (0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08)
"""The values ``seriea tune-drift`` tries."""

WeeklyStrengths = Mapping[pd.Timestamp, tuple[TeamStrengths, tuple[float, ...]]]


def crps(points: np.ndarray, final: np.ndarray) -> np.ndarray:
    """The CRPS of each team's simulated points against the points it really had.

    Args:
        points: A row per simulated season, a column per team.
        final: The real points of each team.

    Returns:
        One value per team: the average distance of the simulated points from
        the real ones, minus half the average distance between two of them.
    """
    count = len(points)
    ordered = np.sort(points, axis=0)
    rank = np.arange(1, count + 1)[:, None]
    distance: np.ndarray = np.abs(points - final).mean(axis=0)
    spread: np.ndarray = ((2 * rank - count - 1) * ordered).sum(axis=0) / count**2
    score: np.ndarray = distance - spread
    return score


def backtest_simulation(
    matches: pd.DataFrame,
    seasons: Sequence[str],
    checkpoints: Sequence[float] = CHECKPOINTS,
    simulations: int = BACKTEST_SIMULATIONS,
    *,
    drift: float = WEEKLY_DRIFT,
    strengths: WeeklyStrengths | None = None,
    reference: bool = True,
) -> pd.DataFrame:
    """Simulate past seasons from several moments, and set the outcome beside.

    Args:
        matches: The match table.
        seasons: The seasons to simulate, all of them over.
        checkpoints: The moments, as shares of the season already played.
        simulations: How many seasons to simulate at each.
        drift: The size of the weekly step.
        strengths: The strengths of every week, if already computed with
            :func:`strengths_by_week`: the slow part of the work.
        reference: Whether to simulate the reference too.

    Returns:
        One row per model, season, moment and team, with the forecasts, the
        ``final_points``, the CRPS, and for each event whether it happened
        (``title_happened`` and so on).
    """
    strengths = strengths or strengths_by_week(matches)
    rows = []
    for season in seasons:
        games = matches[matches["season"] == season]
        days = games["date"]
        week = (days - pd.to_timedelta(days.dt.day_of_week, unit="D")).dt.normalize()
        truth = _truth(games, season)
        for share in checkpoints:
            before = week.map(lambda monday, w=week: int((w < monday).sum()))
            start = week[before >= share * len(games)]
            if start.empty:
                continue  # everything left is in the week already begun
            monday = start.iloc[0]
            known, rho = strengths[monday]
            rivals = {MODEL: known} | ({REFERENCE: _level(known)} if reference else {})
            for name, used in rivals.items():
                odds = simulate(
                    games[week < monday],
                    games[week >= monday],
                    used,
                    rho[0],
                    monday,
                    simulations,
                    drift=drift if name == MODEL else 0.0,
                    play_offs=season >= FIRST_PLAY_OFF_SEASON,
                )
                table = odds.summary().join(truth)
                final = truth["final_points"].reindex(list(odds.teams)).to_numpy(dtype=float)
                score = pd.Series(crps(odds.points, final), index=list(odds.teams))
                rows.append(
                    table.assign(crps=score, model=name, season=season, share=share).reset_index()
                )
    return pd.concat(rows, ignore_index=True)


def strengths_by_week(matches: pd.DataFrame) -> WeeklyStrengths:
    """The past-odds strengths of every week, each from the matches before it."""
    model = PastOddsModel()
    model.add_features(matches)
    return model.weekly_strengths


def _level(strengths: TeamStrengths) -> TeamStrengths:
    """The same league, with every team average."""
    return TeamStrengths(
        attack=dict.fromkeys(strengths.attack, 0.0),
        defence=dict.fromkeys(strengths.defence, 0.0),
        home_advantage=strengths.home_advantage,
        intercept=strengths.intercept,
    )


def _truth(games: pd.DataFrame, season: str) -> pd.DataFrame:
    """The final points of each team, and which events happened."""
    teams = sorted(set(games["home_team"]))
    number = {team: index for index, team in enumerate(teams)}
    play_off = None
    if season >= FIRST_PLAY_OFF_SEASON:
        play_off = np.zeros((len(teams), len(teams)))
        if season in PLAY_OFF_WINNERS and set(PLAY_OFF_WINNERS[season]) <= set(teams):
            winner, loser = PLAY_OFF_WINNERS[season]
            play_off[number[winner], number[loser]] = 1.0
    scores = Scores(
        games["home_team"].map(number).to_numpy(dtype=int),
        games["away_team"].map(number).to_numpy(dtype=int),
        games["home_goals"].to_numpy(dtype=int)[None, :],
        games["away_goals"].to_numpy(dtype=int)[None, :],
    )
    final = final_table(scores, len(teams), np.random.default_rng(0), play_off=play_off)
    place = final.positions[0]
    return pd.DataFrame(
        {
            "final_points": final.points[0],
            "final_position": place,
            "title_happened": place == 1,
            "top_4_happened": place <= 4,
            "relegation_happened": place > len(teams) - RELEGATED,
        },
        index=pd.Index(teams, name="team"),
    )


def event_log_loss(found: pd.DataFrame, event: str) -> pd.Series:
    """The log loss of one event for each row of :func:`backtest_simulation`.

    A thousand simulated seasons without a title do not prove it impossible:
    probabilities are kept half a season away from 0 and 1.
    """
    edge = 0.5 / BACKTEST_SIMULATIONS
    probability = found[event].clip(edge, 1 - edge)
    happened = found[f"{event}_happened"]
    given = probability.where(happened, 1 - probability)
    return pd.Series(-np.log(given.to_numpy(dtype=float)), index=found.index)


def simulation_report(found: pd.DataFrame) -> pd.DataFrame:
    """The scores of each model of :func:`backtest_simulation`, averaged over every row."""
    inside = found["final_points"].between(found["low"], found["high"])
    scores = found[["model", "crps"]].assign(
        inside_80=inside.astype(float), **{name: event_log_loss(found, name) for name in EVENTS}
    )
    means = scores.groupby("model").mean()
    return means.loc[[name for name in (MODEL, REFERENCE) if name in means.index]]


def event_calibration(found: pd.DataFrame, bins: int = 5) -> pd.DataFrame:
    """How often events happened, by the probability the model gave them.

    Title, top four and relegation together, in bins of equal width.
    """
    ours = found[found["model"] == MODEL]
    events = pd.concat(
        [
            pd.DataFrame({"p": ours[name], "happened": ours[f"{name}_happened"].astype(float)})
            for name in EVENTS
        ]
    )
    edges = [number / bins for number in range(bins + 1)]
    names = [f"{low:.0%} to {high:.0%}" for low, high in pairwise(edges)]
    groups = events.groupby(
        pd.cut(events["p"], edges, labels=names, include_lowest=True), observed=True
    )
    table = groups.agg(count=("p", "size"), predicted=("p", "mean"), observed=("happened", "mean"))
    return table.rename_axis("probability")


def tune_drift(
    matches: pd.DataFrame,
    seasons: Sequence[str],
    grid: Sequence[float] = DRIFT_GRID,
    simulations: int = BACKTEST_SIMULATIONS,
) -> pd.DataFrame:
    """Try several sizes of the weekly step, best CRPS first."""
    strengths = strengths_by_week(matches)
    rows = {}
    for drift in grid:
        found = backtest_simulation(
            matches,
            seasons,
            simulations=simulations,
            drift=drift,
            strengths=strengths,
            reference=False,
        )
        rows[drift] = simulation_report(found).loc[MODEL]
    return pd.DataFrame(rows).T.rename_axis("drift").sort_values("crps")
