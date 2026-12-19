"""The Poisson goals model: an attack and a defence strength for every team.

**The idea.** Elo summarises a team in one number. This model uses two: how
good the team is at scoring (*attack*) and at not conceding (*defence*). The
number of goals each side scores follows a Poisson distribution (see
:mod:`seriea.models.scores`) whose average depends on the attack of the side
and the defence of its opponent::

    log(home goals expected) = intercept + home_advantage + attack[home] - defence[away]
    log(away goals expected) = intercept                  + attack[away] - defence[home]

The *intercept* sets the general level of scoring in the league, the *home
advantage* how much more the home side scores. A team with attack 0 and
defence 0 is exactly average; an attack of +0.2 means about 22% more goals
than average (``exp(0.2) = 1.22``), a defence of +0.2 about 18% fewer conceded
(``exp(-0.2) = 0.82``). Working on the logarithm keeps every average positive
and turns the strengths into simple additions. This is the model of Maher
(1982), a *Poisson generalised linear model* in statistical terms, and the
starting point of most football models since.

Because it predicts goals, the model forecasts *scores*, not only results:
the chance of a 2-1, of a clean sheet, of more than 2.5 goals.

**Fitting.** The strengths are chosen to make the goals actually scored in
past matches as likely as possible (*maximum likelihood*), with one addition:
a *ridge penalty* that pulls each strength towards a starting guess, its
*prior* (0, an average team, unless said otherwise). In Bayesian terms it is a
normal prior on every strength, and it does three jobs:

* it makes the strengths well defined (without it, adding the same number to
  every attack and to the intercept would change nothing);
* it keeps a team with few matches from getting extreme strengths from a few
  lucky or unlucky results;
* it gives promoted teams a sensible start: their prior is the strength of
  the teams they replace, and their own matches take over as they are played.

The pull is fixed in size, so it matters a lot for a team with three matches
and hardly at all for one with seventy: exactly how a prior should behave.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize


@dataclass(frozen=True)
class TeamStrengths:
    """A fitted Poisson model: the strengths of every team, and the league's constants.

    Attributes:
        attack: Each team's attack strength (higher scores more).
        defence: Each team's defence strength (higher concedes less).
        home_advantage: How much more the home side scores, on the log scale.
        intercept: The log of the goals an average team scores away from home
            against an average team.
    """

    attack: Mapping[str, float]
    defence: Mapping[str, float]
    home_advantage: float
    intercept: float

    def expected_goals(
        self, home_teams: Sequence[str], away_teams: Sequence[str]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the goals each side is expected to score, one value per match.

        Raises:
            KeyError: If a team has no strength in this model.
        """
        home_attack = np.array([self.attack[team] for team in home_teams], dtype=float)
        home_defence = np.array([self.defence[team] for team in home_teams], dtype=float)
        away_attack = np.array([self.attack[team] for team in away_teams], dtype=float)
        away_defence = np.array([self.defence[team] for team in away_teams], dtype=float)
        home = np.exp(self.intercept + self.home_advantage + home_attack - away_defence)
        away = np.exp(self.intercept + away_attack - home_defence)
        return home, away


def _check_matches(matches: pd.DataFrame) -> None:
    """Refuse matches that cannot be fitted: missing team names, impossible goal counts.

    Raises:
        ValueError: Describing the problem.
    """
    if matches[["home_team", "away_team"]].isna().any().any():
        raise ValueError("Every match needs a home and an away team")
    goals = matches[["home_goals", "away_goals"]].to_numpy(dtype=float)
    if not np.isfinite(goals).all() or (goals < 0).any():
        raise ValueError("The goals of every match must be known and zero or more")


def fit_poisson(
    matches: pd.DataFrame,
    teams: Iterable[str] | None = None,
    ridge: float = 1.0,
    prior: Mapping[str, tuple[float, float]] | None = None,
) -> TeamStrengths:
    """Fit attack and defence strengths on past matches.

    Args:
        matches: The matches to learn from, with the columns ``home_team``,
            ``away_team``, ``home_goals`` and ``away_goals``.
        teams: Extra teams to rate besides those in ``matches``, such as
            promoted teams that have not played yet. A team without matches
            gets exactly its prior.
        ridge: How hard strengths are pulled towards their prior. It is the
            precision of the normal prior: a ridge of 10 counts about as much
            as the evidence of ten goals' worth of matches.
        prior: For some teams, the (attack, defence) to pull towards instead
            of 0 (an average team). Used for promoted teams.

    Returns:
        The fitted strengths.

    Raises:
        ValueError: If ``ridge`` is not positive or the matches are unusable.
        RuntimeError: If the optimiser fails, which on valid data would point
            to a bug.
    """
    if not ridge > 0:
        raise ValueError(f"The ridge must be a positive number, not {ridge}")
    _check_matches(matches)
    prior = prior or {}

    # Number the teams 0, 1, 2... so that their strengths can live in arrays.
    names = sorted(
        set(matches["home_team"]) | set(matches["away_team"]) | set(teams or ()) | set(prior)
    )
    number = {name: position for position, name in enumerate(names)}
    home_index = matches["home_team"].map(number).to_numpy(dtype=int)
    away_index = matches["away_team"].map(number).to_numpy(dtype=int)
    home_goals = matches["home_goals"].to_numpy(dtype=float)
    away_goals = matches["away_goals"].to_numpy(dtype=float)
    prior_attack = np.array([prior.get(name, (0.0, 0.0))[0] for name in names])
    prior_defence = np.array([prior.get(name, (0.0, 0.0))[1] for name in names])
    count = len(names)

    def objective(parameters: np.ndarray) -> tuple[float, np.ndarray]:
        """Minus the log-likelihood plus the ridge penalty, and its gradient.

        The parameters are, in order: the intercept, the home advantage, the
        attack of every team, the defence of every team. Terms of the
        log-likelihood that do not depend on them (the log k! of the Poisson
        formula) are left out, since they do not move the optimum.
        """
        intercept, home_advantage = parameters[0], parameters[1]
        attack, defence = parameters[2 : 2 + count], parameters[2 + count :]
        home_log_mean = intercept + home_advantage + attack[home_index] - defence[away_index]
        away_log_mean = intercept + attack[away_index] - defence[home_index]
        home_mean, away_mean = np.exp(home_log_mean), np.exp(away_log_mean)

        attack_gap, defence_gap = attack - prior_attack, defence - prior_defence
        value = (
            np.sum(home_mean - home_goals * home_log_mean)
            + np.sum(away_mean - away_goals * away_log_mean)
            + 0.5 * ridge * (np.sum(attack_gap**2) + np.sum(defence_gap**2))
        )

        # Derivative of each match's term with respect to its log-mean: the
        # expected minus the actual goals. np.bincount adds these up team by team.
        home_residual, away_residual = home_mean - home_goals, away_mean - away_goals
        gradient = np.concatenate(
            [
                [home_residual.sum() + away_residual.sum(), home_residual.sum()],
                np.bincount(home_index, home_residual, count)
                + np.bincount(away_index, away_residual, count)
                + ridge * attack_gap,
                -np.bincount(away_index, home_residual, count)
                - np.bincount(home_index, away_residual, count)
                + ridge * defence_gap,
            ]
        )
        return float(value), gradient

    # Start from an average league: the observed scoring level, no home
    # advantage, every team at its prior.
    average_goals = max(float(np.mean(np.concatenate([home_goals, away_goals]))), 0.1)
    start = np.concatenate([[np.log(average_goals), 0.0], prior_attack, prior_defence])
    result = minimize(objective, start, jac=True, method="L-BFGS-B")
    if not np.isfinite(result.x).all():
        raise RuntimeError(f"Poisson fit failed: {result.message}")

    fitted = result.x
    return TeamStrengths(
        attack=dict(zip(names, fitted[2 : 2 + count].tolist(), strict=True)),
        defence=dict(zip(names, fitted[2 + count :].tolist(), strict=True)),
        home_advantage=float(fitted[1]),
        intercept=float(fitted[0]),
    )
