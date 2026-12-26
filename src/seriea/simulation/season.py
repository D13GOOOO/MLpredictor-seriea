"""Simulating the rest of the season, thousands of times.

*"How likely is Napoli to win the title?"* has no formula: it depends on every
match left, of Napoli and of everybody else. So we play them all, on paper,
drawing each score from the model's probabilities; then we play them all
again, thousands of times, and count in how many of these seasons Napoli
comes first. This is the *Monte Carlo* method.

**Strengths that change.** The model knows how strong the teams are *today*.
If a simulation kept them fixed until May it would be too sure of itself: in
real seasons teams improve and decline, players get injured, coaches are
replaced. So in each simulated season every attack and every defence takes a
small random step each week, a *random walk*. The size of the step,
:data:`WEEKLY_DRIFT`, was chosen on past seasons (``docs/simulation.md``).

**What is not simulated:** points taken away by the sports judges, and the
Coppa Italia and European results that change who goes to which cup. So the
probabilities are about places in the table, not about cups.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from seriea.models.past_odds import PastOddsModel
from seriea.models.poisson import TeamStrengths
from seriea.models.scores import result_probabilities, score_probabilities
from seriea.simulation.rules import RELEGATED, FinalTable, Scores, final_table
from seriea.upcoming import SeasonOverError, with_fixtures

SIMULATIONS = 10_000
"""How many seasons to simulate: the probabilities are then right to about half a point."""

WEEKLY_DRIFT = 0.04
"""How much each attack and defence may change in a week: the standard
deviation of the step, on the log scale (0.04 is about 4% of the goals)."""

FIRST_PLAY_OFF_SEASON = "2022-23"
"""From this season on, a tie for the title or for safety is settled by a match."""

SEED = 20270101
"""The starting point of the random numbers: two runs on the same data agree."""

_TINY = 1e-12


@dataclass(frozen=True)
class SimulatedSeason:
    """Many possible endings of a season.

    Attributes:
        teams: The names of the teams, in the order of the columns below.
        played: How many matches each has played.
        current: The points each has now.
        points: The final points: a row per simulated season, a column per team.
        positions: The final places, in the same shape.
    """

    teams: tuple[str, ...]
    played: np.ndarray
    current: np.ndarray
    points: np.ndarray
    positions: np.ndarray

    def summary(self) -> pd.DataFrame:
        """What the simulated seasons say of each team, best first.

        The columns: matches ``played`` and ``points`` so far; the
        ``expected_points`` at the end, with the range that holds 80% of the
        simulated seasons (``low`` and ``high``); the probability of the
        ``title``, of the ``top_4``, of the ``top_6`` and of ``relegation``.
        """
        count = len(self.teams)
        low, high = np.quantile(self.points, [0.1, 0.9], axis=0, method="nearest")
        table = pd.DataFrame(
            {
                "played": self.played,
                "points": self.current,
                "expected_points": self.points.mean(axis=0),
                "low": low,
                "high": high,
                "title": (self.positions == 1).mean(axis=0),
                "top_4": (self.positions <= 4).mean(axis=0),
                "top_6": (self.positions <= 6).mean(axis=0),
                "relegation": (self.positions > count - RELEGATED).mean(axis=0),
            },
            index=pd.Index(self.teams, name="team"),
        )
        best = self.positions.mean(axis=0)
        return table.iloc[np.argsort(best, kind="stable")]


def draw_scores(
    home_mean: np.ndarray, away_mean: np.ndarray, rho: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Draw a score for each match from the Dixon-Coles model.

    The goals of the two sides are drawn as independent Poisson counts, and
    then each score is accepted with a probability proportional to its
    Dixon-Coles factor, or drawn again (*rejection sampling*). The scores
    accepted follow exactly the corrected probabilities.

    Args:
        home_mean: The expected goals of the home sides, in any shape.
        away_mean: The same for the away sides.
        rho: The dependence between low scores; it is brought back into
            range where it would make a probability negative.
        rng: The source of chance.
    """
    shape = home_mean.shape
    home, away = home_mean.ravel() + _TINY, away_mean.ravel() + _TINY
    low = np.maximum(-1.0 / home, -1.0 / away)
    dependence = np.clip(rho, low, np.minimum(1.0 / (home * away), 1.0))
    # A column for each of the scores the correction changes, in the order
    # 0-0, 0-1, 1-0, 1-1, and a last one for all the others.
    factors = np.column_stack(
        [
            1.0 - home * away * dependence,
            1.0 + home * dependence,
            1.0 + away * dependence,
            1.0 - dependence,
            np.ones(len(home)),
        ]
    )
    accepted = factors / factors.max(axis=1, keepdims=True)
    home_goals, away_goals = rng.poisson(home), rng.poisson(away)
    left = np.arange(len(home))
    while len(left):
        h, a = home_goals[left], away_goals[left]
        which = np.where((h <= 1) & (a <= 1), 2 * h + a, 4)
        left = left[rng.random(len(left)) >= accepted[left, which]]
        home_goals[left] = rng.poisson(home[left])
        away_goals[left] = rng.poisson(away[left])
    return home_goals.reshape(shape), away_goals.reshape(shape)


def simulate(
    played: pd.DataFrame,
    remaining: pd.DataFrame,
    strengths: TeamStrengths,
    rho: float,
    start: pd.Timestamp,
    simulations: int = SIMULATIONS,
    *,
    drift: float = WEEKLY_DRIFT,
    play_offs: bool = True,
    seed: int = SEED,
) -> SimulatedSeason:
    """Simulate the matches left of a season.

    Args:
        played: The matches already played, with their goals.
        remaining: The matches left: ``home_team``, ``away_team``, ``date``.
        strengths: The strengths of the teams today.
        rho: The model's dependence between low scores today.
        start: The first day of the week ``strengths`` belong to. A match a
            number of weeks later is played by teams that have taken as many
            random steps.
        simulations: How many seasons to simulate.
        drift: The size of the weekly step (see the module's description).
        play_offs: Whether a tie for the title or for safety means a match.
        seed: The starting point of the random numbers.
    """
    everyone = pd.concat(
        [played[["home_team", "away_team"]], remaining[["home_team", "away_team"]]]
    )
    teams = tuple(sorted(set(everyone["home_team"]) | set(everyone["away_team"])))
    number = {team: index for index, team in enumerate(teams)}
    home, away = (everyone[side].map(number).to_numpy(dtype=int) for side in everyone.columns)
    rng = np.random.default_rng(seed)

    known = [
        np.tile(played[column].to_numpy(dtype=int), (simulations, 1))
        for column in ("home_goals", "away_goals")
    ]
    left = slice(len(played), None)
    drawn = _draw_remaining(
        home[left], away[left], remaining["date"], teams, strengths, rho, start, simulations,
        drift, rng,
    )  # fmt: skip
    scores = Scores(home, away, np.hstack([known[0], drawn[0]]), np.hstack([known[1], drawn[1]]))
    play_off = _neutral_wins(teams, strengths) if play_offs else None
    final = final_table(scores, len(teams), rng, play_off=play_off)

    so_far = Scores(home[: len(played)], away[: len(played)], known[0][:1], known[1][:1])
    current: FinalTable = final_table(so_far, len(teams), rng)
    counts = np.bincount(np.concatenate([so_far.home, so_far.away]), minlength=len(teams))
    return SimulatedSeason(teams, counts, current.points[0], final.points, final.positions)


def _draw_remaining(
    home: np.ndarray,
    away: np.ndarray,
    dates: pd.Series,
    teams: tuple[str, ...],
    strengths: TeamStrengths,
    rho: float,
    start: pd.Timestamp,
    simulations: int,
    drift: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw the scores of the matches left, a row per simulated season."""
    if not len(home):
        nothing = np.zeros((simulations, 0), dtype=int)
        return nothing, nothing
    home_mean, away_mean = strengths.expected_goals(
        [teams[index] for index in home], [teams[index] for index in away]
    )
    weeks = np.maximum((pd.to_datetime(dates) - start).dt.days.to_numpy() // 7, 0)
    # Each team's distance from today's strength, week by week: 0 this week,
    # then the sum of the steps taken.
    steps = rng.normal(0.0, 1.0, (2, simulations, int(weeks.max()) + 1, len(teams))) * drift
    steps[:, :, 0] = 0.0
    attack, defence = np.cumsum(steps, axis=2)
    home_now = home_mean * np.exp(attack[:, weeks, home] - defence[:, weeks, away])
    away_now = away_mean * np.exp(attack[:, weeks, away] - defence[:, weeks, home])
    return draw_scores(home_now, away_now, rho, rng)


def _neutral_wins(teams: tuple[str, ...], strengths: TeamStrengths) -> np.ndarray:
    """The probability that each team beats each other in a play-off.

    On a neutral ground half of the home advantage goes to each side, and a
    draw goes to penalties, which are taken as even.
    """
    count = len(teams)
    first, second = np.repeat(np.arange(count), count), np.tile(np.arange(count), count)
    at_home, away = strengths.expected_goals(
        [teams[index] for index in first], [teams[index] for index in second]
    )
    half = np.exp(strengths.home_advantage / 2)
    results = result_probabilities(score_probabilities(at_home / half, away * half))
    wins: np.ndarray = results[:, 0] + results[:, 1] / 2
    return wins.reshape(count, count)


@dataclass(frozen=True)
class TodayStrengths:
    """What the past-odds model thinks of the teams now.

    Attributes:
        strengths: The attack and the defence of each team.
        rho: The model's dependence between low scores.
        week: The Monday of the week they belong to: they know every match
            played before it.
    """

    strengths: TeamStrengths
    rho: float
    week: pd.Timestamp


def _matches_left(matches: pd.DataFrame, fixtures: pd.DataFrame) -> pd.DataFrame:
    """The fixtures not yet in the match table.

    Raises:
        SeasonOverError: If every match has been played.
    """
    season = str(fixtures["season"].iloc[0])
    names = ["home_team", "away_team"]
    done = pd.MultiIndex.from_frame(matches.loc[matches["season"] == season, names].astype(str))
    left = fixtures[~pd.MultiIndex.from_frame(fixtures[names].astype(str)).isin(done)]
    if left.empty:
        raise SeasonOverError(f"Every match of {season} has been played")
    return left


def strengths_today(
    matches: pd.DataFrame, fixtures: pd.DataFrame, now: pd.Timestamp
) -> TodayStrengths:
    """The strengths the model would use for a match played now.

    It takes most of the time of a simulation, since the model walks through
    the whole history. Same arguments and errors as :func:`simulate_rest`.
    """
    left = _matches_left(matches, fixtures)
    model = PastOddsModel()
    model.add_features(with_fixtures(matches, left.assign(kickoff=max(now, left["kickoff"].min()))))
    week = max(model.weekly_strengths)
    strengths, extras = model.weekly_strengths[week]
    return TodayStrengths(strengths, extras[0], week)


def simulate_rest(
    matches: pd.DataFrame,
    fixtures: pd.DataFrame,
    now: pd.Timestamp,
    simulations: int = SIMULATIONS,
    *,
    today: TodayStrengths | None = None,
) -> SimulatedSeason:
    """Simulate the rest of the season in progress, from the past-odds model.

    Args:
        matches: The match table, with every match played so far.
        fixtures: The whole fixture list (:mod:`seriea.data.fixtures`).
        now: The current moment, with its time zone.
        simulations: How many seasons to simulate.
        today: The result of :func:`strengths_today`, if already computed.

    Raises:
        SeasonOverError: If every match has been played.
    """
    season = str(fixtures["season"].iloc[0])
    left = _matches_left(matches, fixtures)
    today = today or strengths_today(matches, fixtures, now)
    return simulate(
        matches[matches["season"] == season],
        left.assign(date=left["kickoff"].dt.tz_localize(None)),
        today.strengths,
        today.rho,
        today.week,
        simulations,
        play_offs=season >= FIRST_PLAY_OFF_SEASON,
    )
