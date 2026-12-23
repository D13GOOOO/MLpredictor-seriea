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

**Keeping up with the season.** Strengths change during a season (injuries,
new coaches, form), and a model fitted once in August would miss all of it.
So :class:`PoissonModel` refits the strengths **every week**, on the matches
of the previous ``window_days`` days played before that week began, and
uses them to forecast the matches of the week. In the backtest this happens in
:meth:`PoissonModel.add_features`, under the usual rule: what is attached to
a match depends only on matches played before it. (Results from earlier in the
same week, say a Wednesday match before a Sunday one, wait for the next
week's refit. A daily refit would catch them, at several times the cost.)

**Promoted teams.** A team that was not in the league last season starts with
the average strength of the teams that went down, the same rule the Elo
ratings use (:mod:`seriea.ratings.elo`): the clubs moving between Serie A and
Serie B tend to be of similar strength. That average comes from the last fit
of the previous season, so it uses no match of the new one.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from seriea.evaluation.backtest import Model
from seriea.forecasts import make_forecast
from seriea.models.scores import over_probability, result_probabilities, score_probabilities
from seriea.recency import check_half_life, check_weights, decay_weights

GOAL_COLUMNS: list[str] = ["home_goals_expected", "away_goals_expected"]
"""The columns that :meth:`PoissonModel.add_features` adds to the match table:
the goals each side was expected to score, as known before kick-off."""

_SETTLED = 1e-12
"""The search for the strengths stops when the log-likelihood has no more than this to gain."""

_MAX_STEPS = 100
"""Far more steps than the search ever needs (three to ten)."""


@dataclass(frozen=True)
class TeamStrengths:
    """A fitted Poisson model: the strengths of every team, and the league's constants.

    Attributes:
        attack: Each team's attack strength (higher scores more).
        defence: Each team's defence strength (higher concedes less).
        home_advantage: How much more the home side scores, on the log scale.
        intercept: The log of the goals an average team scores away from home
            against an average team.
        own_effects: For each covariate (see :func:`fit_poisson`), how much
            a side's own value changes the goals it scores, on the log scale.
        opponent_effects: For each covariate, how much the opponent's value
            changes them.
    """

    attack: Mapping[str, float]
    defence: Mapping[str, float]
    home_advantage: float
    intercept: float
    own_effects: tuple[float, ...] = ()
    opponent_effects: tuple[float, ...] = ()

    def expected_goals(
        self,
        home_teams: Sequence[str],
        away_teams: Sequence[str],
        home_covariates: np.ndarray | None = None,
        away_covariates: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the goals each side is expected to score, one value per match.

        Args:
            home_teams: The home side of each match.
            away_teams: The away side of each match.
            home_covariates: The covariates of the home sides, one row per
                match; needed if the model was fitted with covariates.
            away_covariates: The same for the away sides.

        Raises:
            KeyError: If a team has no strength in this model.
            ValueError: If the model has covariates and they are not given.
        """
        home_attack = np.array([self.attack[team] for team in home_teams], dtype=float)
        home_defence = np.array([self.defence[team] for team in home_teams], dtype=float)
        away_attack = np.array([self.attack[team] for team in away_teams], dtype=float)
        away_defence = np.array([self.defence[team] for team in away_teams], dtype=float)
        home_log = self.intercept + self.home_advantage + home_attack - away_defence
        away_log = self.intercept + away_attack - home_defence
        if self.own_effects:
            if home_covariates is None or away_covariates is None:
                raise ValueError("This model was fitted with covariates: pass them too")
            own = np.asarray(self.own_effects)
            opponent = np.asarray(self.opponent_effects)
            home_log = home_log + home_covariates @ own + away_covariates @ opponent
            away_log = away_log + away_covariates @ own + home_covariates @ opponent
        return np.exp(home_log), np.exp(away_log)


def _match_arrays(matches: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Take the teams and goals out of the table as plain arrays, refusing unusable values.

    The model is refitted about 1,700 times in a backtest, so the fit works
    on numpy arrays, which are much faster to handle than table columns.

    Returns:
        The home teams, the away teams (as arrays of names), the home goals
        and the away goals (as arrays of numbers).

    Raises:
        ValueError: If a team name is missing or a goal count is impossible.
    """
    home_teams = matches["home_team"].to_numpy(dtype=object)
    away_teams = matches["away_team"].to_numpy(dtype=object)
    if pd.isna(home_teams).any() or pd.isna(away_teams).any():
        raise ValueError("Every match needs a home and an away team")
    home_goals = matches["home_goals"].to_numpy(dtype=float)
    away_goals = matches["away_goals"].to_numpy(dtype=float)
    goals = np.concatenate([home_goals, away_goals])
    if not np.isfinite(goals).all() or (goals < 0).any():
        raise ValueError("The goals of every match must be known and zero or more")
    return home_teams, away_teams, home_goals, away_goals


def _check_covariates(
    covariates: tuple[np.ndarray, np.ndarray] | None, count: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the home and away covariates as arrays (with no columns if there are none).

    Raises:
        ValueError: If the two do not have one row per match and the same
            columns, or a value is missing or infinite.
    """
    if covariates is None:
        return np.zeros((count, 0)), np.zeros((count, 0))
    home_x, away_x = (np.asarray(values, dtype=float) for values in covariates)
    if home_x.ndim != 2 or home_x.shape != away_x.shape or home_x.shape[0] != count:
        raise ValueError(
            "Need one row of covariates per match, with the same covariates for both sides"
        )
    if not (np.isfinite(home_x).all() and np.isfinite(away_x).all()):
        raise ValueError("Every covariate must be a finite number")
    return home_x, away_x


def fit_poisson(
    matches: pd.DataFrame,
    teams: Iterable[str] | None = None,
    ridge: float = 1.0,
    prior: Mapping[str, tuple[float, float]] | None = None,
    start: TeamStrengths | None = None,
    weights: np.ndarray | None = None,
    covariates: tuple[np.ndarray, np.ndarray] | None = None,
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
        start: An earlier fit to start the search from, such as last week's.
            It only makes the search faster: the answer is the same. Teams
            it does not know start from their prior.
        weights: How much each match counts, such as the time-decay weights
            of :func:`seriea.recency.decay_weights`; every match counts 1 if
            omitted. Unlike in a fit without a prior, their size matters, not
            only their proportions: a match with weight 0.5 is half the
            evidence of a full match, so the prior weighs relatively more
            when old matches fade.
        covariates: Extra information about each side of each match, such
            as how many days it has rested: an array for the home sides and
            one for the away sides, one row per match and one column per
            covariate. Each covariate gets two effects, learned with the
            strengths: on the goals the side scores (its *own* effect) and on
            the goals its opponent scores (the *opponent* effect). Covariates
            are best given on a scale of a few units, and the ridge pulls
            their effects towards zero like the strengths.

    Returns:
        The fitted strengths.

    Raises:
        ValueError: If ``ridge`` is not positive or the matches are unusable.
        RuntimeError: If the optimiser fails, which on valid data would point
            to a bug.
    """
    if not ridge > 0:
        raise ValueError(f"The ridge must be a positive number, not {ridge}")
    home_teams, away_teams, home_goals, away_goals = _match_arrays(matches)
    weights = check_weights(weights, len(matches))
    home_x, away_x = _check_covariates(covariates, len(matches))
    width = home_x.shape[1]  # the number of covariates
    prior = prior or {}

    # Number the teams 0, 1, 2... in alphabetical order, so that their
    # strengths can live in arrays; a binary search in the sorted names then
    # turns every team of every match into its number.
    names = sorted(
        set(np.unique(home_teams)) | set(np.unique(away_teams)) | set(teams or ()) | set(prior)
    )
    sorted_names = np.array(names, dtype=object)
    home_index = np.searchsorted(sorted_names, home_teams)
    away_index = np.searchsorted(sorted_names, away_teams)
    prior_attack = np.array([prior.get(name, (0.0, 0.0))[0] for name in names])
    prior_defence = np.array([prior.get(name, (0.0, 0.0))[1] for name in names])
    count = len(names)

    def evaluate(
        parameters: np.ndarray,
    ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        """Minus the log-likelihood plus the ridge penalty, and its gradient.

        The parameters are, in order: the intercept, the home advantage, the
        attack of every team, the defence of every team, then the own and
        the opponent effect of every covariate. Terms of the log-likelihood
        that do not depend on them (the log k! of the Poisson formula) are
        left out, since they do not move the optimum. The last two values
        returned are the weighted expected goals of each match, home and
        away, which the curvature is made of.
        """
        intercept, home_advantage = parameters[0], parameters[1]
        attack = parameters[2 : 2 + count]
        defence = parameters[2 + count : 2 + 2 * count]
        own = parameters[2 + 2 * count : 2 + 2 * count + width]
        opponent = parameters[2 + 2 * count + width :]
        home_log_mean = (
            intercept
            + home_advantage
            + attack[home_index]
            - defence[away_index]
            + home_x @ own
            + away_x @ opponent
        )
        away_log_mean = (
            intercept + attack[away_index] - defence[home_index] + away_x @ own + home_x @ opponent
        )
        home_mean, away_mean = np.exp(home_log_mean), np.exp(away_log_mean)

        attack_gap, defence_gap = attack - prior_attack, defence - prior_defence
        value = (
            np.sum(weights * (home_mean - home_goals * home_log_mean))
            + np.sum(weights * (away_mean - away_goals * away_log_mean))
            + 0.5 * ridge * (np.sum(attack_gap**2) + np.sum(defence_gap**2))
            + 0.5 * ridge * (np.sum(own**2) + np.sum(opponent**2))
        )

        # Derivative of each match's term with respect to its log-mean: the
        # expected minus the actual goals, times the match's weight.
        # np.bincount adds these up team by team.
        home_residual = weights * (home_mean - home_goals)
        away_residual = weights * (away_mean - away_goals)
        gradient = np.concatenate(
            [
                [home_residual.sum() + away_residual.sum(), home_residual.sum()],
                np.bincount(home_index, home_residual, count)
                + np.bincount(away_index, away_residual, count)
                + ridge * attack_gap,
                -np.bincount(away_index, home_residual, count)
                - np.bincount(home_index, away_residual, count)
                + ridge * defence_gap,
                home_x.T @ home_residual + away_x.T @ away_residual + ridge * own,
                away_x.T @ home_residual + home_x.T @ away_residual + ridge * opponent,
            ]
        )
        return float(value), gradient, weights * home_mean, weights * away_mean

    # The two covariate effects as columns: what multiplies each of them in a
    # home side's expected goals, and in an away side's.
    home_extra, away_extra = np.hstack([home_x, away_x]), np.hstack([away_x, home_x])

    def curvature(home_mean: np.ndarray, away_mean: np.ndarray) -> np.ndarray:
        """The second derivatives of :func:`evaluate`, from its weighted expected goals.

        Each match adds its expected goals to the cells of the parameters it
        involves. np.bincount adds them up without a loop: for the pairs of
        an attack and a defence it numbers the cells of the table one by one.
        """
        size = 2 + 2 * count + 2 * width
        matrix = np.zeros((size, size))
        attacks, defences = slice(2, 2 + count), slice(2 + count, 2 + 2 * count)
        extras = slice(2 + 2 * count, None)
        scored = np.bincount(home_index, home_mean, count)
        conceded = np.bincount(away_index, home_mean, count)
        attack_total = scored + np.bincount(away_index, away_mean, count)
        defence_total = conceded + np.bincount(home_index, away_mean, count)

        matrix[0, 0] = home_mean.sum() + away_mean.sum()
        matrix[0, 1] = matrix[1, 1] = home_mean.sum()
        matrix[0, attacks], matrix[1, attacks] = attack_total, scored
        matrix[0, defences], matrix[1, defences] = -defence_total, -conceded
        matrix[attacks, attacks] = np.diag(attack_total + ridge)
        matrix[defences, defences] = np.diag(defence_total + ridge)
        matrix[attacks, defences] = -(
            np.bincount(home_index * count + away_index, home_mean, count**2)
            + np.bincount(away_index * count + home_index, away_mean, count**2)
        ).reshape(count, count)
        if width:
            home_part, away_part = home_mean[:, None] * home_extra, away_mean[:, None] * away_extra
            matrix[0, extras] = home_part.sum(axis=0) + away_part.sum(axis=0)
            matrix[1, extras] = home_part.sum(axis=0)
            for column in range(2 * width):
                at = 2 + 2 * count + column
                home_values, away_values = home_part[:, column], away_part[:, column]
                matrix[attacks, at] = np.bincount(home_index, home_values, count) + np.bincount(
                    away_index, away_values, count
                )
                matrix[defences, at] = -np.bincount(away_index, home_values, count) - np.bincount(
                    home_index, away_values, count
                )
            matrix[extras, extras] = (
                home_extra.T @ home_part + away_extra.T @ away_part + ridge * np.eye(2 * width)
            )
        # Only the upper triangle was filled in: the matrix is symmetric.
        whole: np.ndarray = np.triu(matrix) + np.triu(matrix, 1).T
        return whole

    fitted = _newton(
        evaluate,
        curvature,
        _starting_point(start, names, home_goals, away_goals, prior_attack, prior_defence, width),
    )
    effects = fitted[2 + 2 * count :]
    return TeamStrengths(
        attack=dict(zip(names, fitted[2 : 2 + count].tolist(), strict=True)),
        defence=dict(zip(names, fitted[2 + count : 2 + 2 * count].tolist(), strict=True)),
        home_advantage=float(fitted[1]),
        intercept=float(fitted[0]),
        own_effects=tuple(effects[:width].tolist()),
        opponent_effects=tuple(effects[width:].tolist()),
    )


def _newton(
    evaluate: Callable[[np.ndarray], tuple[float, np.ndarray, np.ndarray, np.ndarray]],
    curvature: Callable[[np.ndarray, np.ndarray], np.ndarray],
    parameters: np.ndarray,
) -> np.ndarray:
    """Find the lowest point of a convex function with Newton's method.

    Each step jumps to the bottom of the parabola that has the function's
    slope and curvature at the current point. Near the solution every step
    doubles the number of correct digits, so a few are enough and the answer
    is exact, wherever the search begins. Far from it a jump can overshoot:
    it is then halved until the function goes down.

    Raises:
        RuntimeError: If the search does not settle.
    """
    value, gradient, home_mean, away_mean = evaluate(parameters)
    for _ in range(_MAX_STEPS):
        step: np.ndarray = np.linalg.solve(curvature(home_mean, away_mean), gradient)
        # Half of slope times step is how much lower the parabola's bottom is:
        # when that is nothing, this last step lands on the solution. (Looking
        # at the size of the step instead would never end when no home side
        # has scored yet: the best home advantage is then minus infinity, and
        # every step towards it gains less.)
        if float(gradient @ step) < _SETTLED:
            solution: np.ndarray = parameters - step
            return solution
        # An expected number of goals never needs to change by more than a
        # factor of e at once; a longer jump could overflow the exponential.
        step = step / max(1.0, float(np.abs(step).max()))
        candidate = evaluate(parameters - step)
        while candidate[0] > value + 1e-12 * abs(value):  # beyond rounding
            step = step / 2.0
            candidate = evaluate(parameters - step)
        parameters = parameters - step
        value, gradient, home_mean, away_mean = candidate
    raise RuntimeError("Poisson fit failed: the search for the strengths did not settle")


def _starting_point(
    start: TeamStrengths | None,
    names: list[str],
    home_goals: np.ndarray,
    away_goals: np.ndarray,
    prior_attack: np.ndarray,
    prior_defence: np.ndarray,
    width: int = 0,
) -> np.ndarray:
    """Where the search for the strengths begins, in the optimiser's order of parameters.

    From an earlier fit if there is one (teams it does not know start at
    their prior, effects it does not have at zero); otherwise from an average
    league: the observed scoring level, no home advantage, every team at its
    prior, no effect of any covariate.
    """
    no_effects = np.zeros(2 * width)
    if start is not None:
        attack = [
            start.attack.get(name, prior) for name, prior in zip(names, prior_attack, strict=True)
        ]
        defence = [
            start.defence.get(name, prior) for name, prior in zip(names, prior_defence, strict=True)
        ]
        effects = (
            np.concatenate([start.own_effects, start.opponent_effects])
            if len(start.own_effects) == width
            else no_effects
        )
        return np.concatenate([[start.intercept, start.home_advantage], attack, defence, effects])
    average_goals = max(float(np.mean(np.concatenate([home_goals, away_goals]))), 0.1)
    return np.concatenate([[np.log(average_goals), 0.0], prior_attack, prior_defence, no_effects])


class PoissonModel(Model):
    """Forecasts matches from attack and defence strengths refitted every week.

    Args:
        window_days: How far back, in days, the matches used for each weekly
            fit go. A longer window gives steadier strengths, a shorter one
            follows changes faster.
        ridge: How hard strengths are pulled towards their prior (see
            :func:`fit_poisson`).
        half_life_days: After how many days a match counts half as much in
            the weekly fits (see :mod:`seriea.recency`); ``None``, the
            default, gives every match of the window the same weight.
        covariates: Names of extra pre-match information to use, such as
            ``"rest"``. Each name needs two columns in the match table, one
            per side: ``home_<name>`` and ``away_<name>`` (the context
            features of :mod:`seriea.context` add them). Their effects are
            learned every week with the strengths (see :func:`fit_poisson`),
            and the model's name lists them.

    Attributes:
        weekly_strengths: After :meth:`add_features`, the strengths fitted for
            each week, by its Monday, with the values of
            :attr:`extra_columns`. The season simulation starts from the
            latest.

    The defaults, a two-year window and a ridge of 10, won the search of
    ``seriea tune-poisson`` on the tuning seasons 2005-06 to 2014-15 (see
    ``docs/goals.md``).

    Raises:
        ValueError: If a setting is not a positive number.
    """

    name = "poisson"

    extra_columns: tuple[str, ...] = ()
    """Columns besides the expected goals that a variant of the model computes
    every week (see :meth:`_week_extras`); none for the plain Poisson model."""

    def __init__(
        self,
        window_days: int = 730,
        ridge: float = 10.0,
        half_life_days: float | None = None,
        covariates: Sequence[str] = (),
    ) -> None:
        if not window_days > 0:
            raise ValueError(f"The window must be a positive number of days, not {window_days}")
        if not ridge > 0:
            raise ValueError(f"The ridge must be a positive number, not {ridge}")
        check_half_life(half_life_days)
        self.window_days = window_days
        self.ridge = ridge
        self.half_life_days = half_life_days
        self.covariates = tuple(covariates)
        self.weekly_strengths: dict[pd.Timestamp, tuple[TeamStrengths, tuple[float, ...]]] = {}
        if self.covariates:
            self.name = " + ".join([type(self).name, *self.covariates])

    def add_features(self, matches: pd.DataFrame) -> pd.DataFrame:
        """Add the pre-match expected goals of both sides (replacing them if already there).

        Raises:
            ValueError: If the columns of a covariate are missing.
        """
        missing = [
            column
            for name in self.covariates
            for column in (f"home_{name}", f"away_{name}")
            if column not in matches.columns
        ]
        if missing:
            raise ValueError(f"{self.name} needs the columns {missing} in the match table")
        table = matches.drop(columns=[*GOAL_COLUMNS, *self.extra_columns], errors="ignore")
        return table.join(self._weekly_features(table))

    def _covariate_values(self, matches: pd.DataFrame) -> tuple[np.ndarray, np.ndarray] | None:
        """The covariates of each side of ``matches`` as two arrays, or ``None`` without any."""
        if not self.covariates:
            return None
        home = matches[[f"home_{name}" for name in self.covariates]].to_numpy(dtype=float)
        away = matches[[f"away_{name}" for name in self.covariates]].to_numpy(dtype=float)
        return home, away

    def fit(self, train: pd.DataFrame) -> None:
        """Nothing to learn here: the strengths are refitted every week in :meth:`add_features`.

        The settings (window and ridge) are chosen once, on the tuning
        seasons, by :func:`seriea.evaluation.tuning.tune_poisson`.
        """

    def predict(self, test: pd.DataFrame) -> pd.DataFrame:
        """Turn each match's expected goals into home/draw/away probabilities.

        Matches with no expected goals (those of the very first week of the
        table, which has no history to learn from) get an empty forecast row.
        """
        known = test[[*GOAL_COLUMNS, *self.extra_columns]].notna().all(axis=1).to_numpy()
        probabilities = np.full((len(test), 3), np.nan)
        if known.any():
            probabilities[known] = result_probabilities(self._score_tables(test[known]))
        return make_forecast(test.index, probabilities)

    def _score_tables(self, test: pd.DataFrame) -> np.ndarray:
        """The probability of every score of each match, from its pre-match features.

        This, :meth:`_week_extras`, :meth:`_strength_matches` and
        :meth:`_fit_strengths` are the places where a variant of the model (such as
        :class:`~seriea.models.dixon_coles.DixonColesModel`) differs; the
        weekly walk through the table is shared. In design pattern terms,
        this class is a *template method*.
        """
        means = test[GOAL_COLUMNS].to_numpy(dtype=float)
        return score_probabilities(means[:, 0], means[:, 1])

    def _strength_matches(self, window: pd.DataFrame) -> pd.DataFrame:
        """The window's matches as the strengths should see them: here, just as they are.

        A variant can learn the strengths from something other than the goals
        scored by returning a copy with other values in the goal columns
        (:class:`~seriea.models.expected_goals.ExpectedGoalsModel` mixes in
        the chances created). Everything else, such as ``rho``, still sees
        the real goals.
        """
        return window

    def _fit_strengths(
        self,
        window: pd.DataFrame,
        weights: np.ndarray | None,
        week: pd.Timestamp,
        teams: set[str],
        prior: Mapping[str, tuple[float, float]],
        latest: TeamStrengths | None,
    ) -> TeamStrengths:
        """Fit the strengths used for one week.

        A variant can fit them in more than one step
        (:class:`~seriea.models.two_speed.TwoSpeedModel`) or weigh the matches
        differently (:class:`~seriea.models.past_odds.PastOddsModel`).

        Args:
            window: The matches to learn from, all before ``week``.
            weights: How much each counts (``None``: all the same).
            week: The first day of the week being forecast.
            teams: The teams of the season.
            prior: The prior strengths of the promoted teams.
            latest: The strengths of the week before. Last week's are nearly
                right: starting the search from them makes each weekly fit
                several times faster.
        """
        return fit_poisson(
            self._strength_matches(window),
            teams=teams,
            ridge=self.ridge,
            prior=prior,
            start=latest,
            weights=weights,
            covariates=self._covariate_values(window),
        )

    def _week_extras(
        self,
        strengths: TeamStrengths,
        window: pd.DataFrame,
        weights: np.ndarray | None,
    ) -> tuple[float, ...]:
        """Values of the :attr:`extra_columns` for one week, from that week's fit.

        Args:
            strengths: The strengths just fitted.
            window: The matches they were fitted on.
            weights: The weights of those matches (``None``: all equal).
        """
        return ()

    def _weekly_features(self, table: pd.DataFrame) -> pd.DataFrame:
        """Walk through the table week by week, refitting the strengths before each week.

        Returns a table with the :data:`GOAL_COLUMNS` and the
        :attr:`extra_columns`, one row per match.

        Raises:
            ValueError: If the matches are not sorted by date.
        """
        if not table["date"].is_monotonic_increasing:
            raise ValueError("Matches must be sorted by date to fit strengths without look-ahead")

        dates = table["date"]
        # The Monday that starts each match's week: the refit point of the match.
        week_start = (dates - pd.to_timedelta(dates.dt.day_of_week, unit="D")).dt.normalize()
        date_values = dates.to_numpy()
        week_values = week_start.to_numpy()
        season_values = table["season"].astype(str).to_numpy()
        # Which teams take part in each season is public before it starts (the
        # fixture list), so using it is not a look-ahead.
        teams_by_season = {
            season: set(group["home_team"]) | set(group["away_team"])
            for season, group in table.groupby("season", sort=False)
        }
        seasons = list(teams_by_season)
        previous_season = dict(zip(seasons[1:], seasons[:-1], strict=True))

        window = np.timedelta64(self.window_days, "D")
        expected = np.full((len(table), 2 + len(self.extra_columns)), np.nan)
        self.weekly_strengths = {}
        latest: TeamStrengths | None = None
        prior: dict[str, tuple[float, float]] = {}
        current_season = None
        # The table is sorted by date, so each week is a block of consecutive
        # rows: a new block begins wherever the season or the week changes.
        new_block = np.concatenate(
            [
                [True],
                (season_values[1:] != season_values[:-1]) | (week_values[1:] != week_values[:-1]),
            ]
        )
        block_starts = np.flatnonzero(new_block)
        block_ends = np.append(block_starts[1:], len(table))
        for begin, end in zip(block_starts, block_ends, strict=True):
            season, start = str(season_values[begin]), week_values[begin]
            if season != current_season:
                current_season = season
                before = previous_season.get(season)
                previous_teams = teams_by_season[before] if before else set()
                prior = _promoted_prior(latest, teams_by_season[season], previous_teams)

            # The matches of the window, all before the week begins. The dates
            # are sorted, so a binary search finds where they are.
            first = int(np.searchsorted(date_values, start - window, side="left"))
            last = int(np.searchsorted(date_values, start, side="left"))
            if last == first:
                continue  # nothing to learn from yet
            window_matches = table.iloc[first:last]
            # Ages are counted from the start of the week being forecast.
            weights = (
                None
                if self.half_life_days is None
                else decay_weights(window_matches["date"], pd.Timestamp(start), self.half_life_days)
            )
            latest = self._fit_strengths(
                window_matches, weights, pd.Timestamp(start), teams_by_season[season], prior, latest
            )
            week = table.iloc[begin:end]
            home, away = latest.expected_goals(
                week["home_team"].tolist(),
                week["away_team"].tolist(),
                *(self._covariate_values(week) or (None, None)),
            )
            expected[begin:end, :2] = np.column_stack([home, away])
            extras = self._week_extras(latest, window_matches, weights)
            expected[begin:end, 2:] = extras
            self.weekly_strengths[pd.Timestamp(start)] = (latest, extras)

        columns = [*GOAL_COLUMNS, *self.extra_columns]
        return pd.DataFrame(expected, index=table.index, columns=columns)


def over_forecast(table: pd.DataFrame, line: float = 2.5) -> pd.Series:
    """The probability of more than ``line`` goals in each match, from its expected goals.

    Args:
        table: Matches with the :data:`GOAL_COLUMNS`, as added by
            :meth:`PoissonModel.add_features`.
        line: The number of goals to beat; 2.5 by default, the usual betting line.

    Returns:
        One probability per match; empty where the expected goals are missing.
    """
    means = table[GOAL_COLUMNS].to_numpy(dtype=float)
    known = ~np.isnan(means).any(axis=1)
    over = np.full(len(table), np.nan)
    if known.any():
        scores = score_probabilities(means[known, 0], means[known, 1])
        over[known] = over_probability(scores, line)
    return pd.Series(over, index=table.index)


def _promoted_prior(
    latest: TeamStrengths | None, teams: set[str], previous_teams: set[str]
) -> dict[str, tuple[float, float]]:
    """The prior strengths of the teams promoted into a new season.

    Args:
        latest: The last fit before the season starts, or ``None`` if there
            was none.
        teams: The teams of the new season.
        previous_teams: The teams of the season before (empty for the first).

    Returns:
        For every promoted team, the average (attack, defence) of the
        relegated teams in ``latest``; empty if that cannot be computed.
    """
    if latest is None:
        return {}
    promoted = teams - previous_teams
    relegated = [team for team in previous_teams - teams if team in latest.attack]
    if not promoted or not relegated:
        return {}
    attack = float(np.mean([latest.attack[team] for team in relegated]))
    defence = float(np.mean([latest.defence[team] for team in relegated]))
    return dict.fromkeys(promoted, (attack, defence))
