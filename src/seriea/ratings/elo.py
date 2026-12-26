"""Elo ratings for Serie A teams.

**The idea.** The Elo system, invented for chess by Arpad Elo, gives each
team a number: the higher, the stronger. Before a match, the difference
between the two numbers turns into an *expected score* for each side (1 for
a win, 0.5 for a draw, 0 for a loss, so the expected score is like an average
outcome). After the match, each team gains or loses points in proportion to
how much the real result beat or missed that expectation. Beating a much
stronger team earns many points; beating a much weaker one earns few. Points
won by one side are lost by the other, so the total is preserved.

**The formula.** With ratings ``R_home`` and ``R_away``, the home team's
expected score is::

    E = 1 / (1 + 10 ** (-(R_home + H - R_away) / 400))

where ``H`` is the home advantage in rating points (playing at home is worth
as much as being ``H`` points stronger). A 400-point gap means the stronger
side is expected to score about 0.91. After the match::

    change = K * G * (S - E)      R_home += change      R_away -= change

``S`` is the actual result for the home team, ``K`` sets how fast ratings
react, and ``G`` makes wider wins count more (see
:func:`goal_difference_multiplier`).

**Football-specific choices**, all explained where they happen:

* a share of each rating is pulled back towards the league average between
  seasons, because squads change over the summer;
* promoted teams start from the average rating of the teams they replace;
* the settings in :class:`EloSettings` were chosen by testing many
  combinations on the seasons 2005-06 to 2014-15 (``seriea tune-elo``, see
  :mod:`seriea.evaluation.tuning` and ``docs/ratings.md``).

**No look-ahead.** :func:`compute_elo` walks through the matches in date
order and records each team's rating *before* the match is played, so the
rating attached to a match only depends on earlier results. That is what
makes it a fair input for predicting that match.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class EloSettings:
    """The knobs of the Elo system.

    The defaults come from a search over 180 combinations, each scored by
    backtesting the Elo model on the seasons 2005-06 to 2014-15 (the search
    is described in ``docs/ratings.md`` and can be repeated with
    ``seriea tune-elo``). The search showed that the results are not very
    sensitive to the exact values: what matters is to avoid the extremes.

    Attributes:
        k_factor: How many points a single match can move a rating (before the
            goal-difference multiplier). Higher values react faster to form
            but are noisier. 15 scored best; the 20 often used for club
            football was a close second, 40 clearly worse.
        home_advantage: The value of playing at home, in rating points, used
            when updating ratings. Forecasts barely depend on it (every team
            plays as many home matches as away ones, so the effect evens out,
            and the Elo model learns the home advantage on its own anyway):
            values from 20 to 100 scored the same to the fourth decimal. We
            keep 60, close to the true home advantage of Serie A in the
            tuning seasons (about 70 points; it has since fallen to about 35).
        initial_rating: The rating every team gets in the very first season of
            the data. Only differences between ratings matter, so the value
            itself is arbitrary; 1500 is the traditional choice.
        carry_over: The share of a team's distance from the league average
            that survives the summer break. 0.8 means that a team 100 points
            above average starts the next season 80 points above it. It
            scored best together with K = 15.
    """

    k_factor: float = 15.0
    home_advantage: float = 60.0
    initial_rating: float = 1500.0
    carry_over: float = 0.8


def expected_home_score(home_rating: float, away_rating: float, home_advantage: float) -> float:
    """Return the home team's expected score, between 0 and 1.

    For instance, two equal teams with a 60-point home advantage give about
    0.59: the home side is the favourite.
    """
    return 1.0 / (1.0 + math.pow(10.0, -(home_rating + home_advantage - away_rating) / 400.0))


def goal_difference_multiplier(goal_difference: int) -> float:
    """Return how much more a win counts when it is wider (the ``G`` of the formula).

    A 1-0 and a 4-0 are both wins, but the second says more about the gap
    between the teams. We use the scale of the World Football Elo Ratings:
    1 for a draw or a one-goal margin, 1.5 for two goals, then
    ``(11 + N) / 8`` for a margin of ``N`` goals (1.75 for three, 1.875 for
    four...), which keeps growing but ever more slowly, so a thrashing does not
    dominate a rating.
    """
    margin = abs(goal_difference)
    if margin <= 1:
        return 1.0
    if margin == 2:
        return 1.5
    return (11.0 + margin) / 8.0


def _start_season(
    ratings: dict[str, float],
    teams: set[str],
    settings: EloSettings,
) -> dict[str, float]:
    """Return the ratings that ``teams`` start a new season with.

    ``ratings`` holds the ratings at the end of the previous season (empty for
    the very first one). Three things happen:

    1. **Newcomers.** Teams not in last season's league (promoted from
       Serie B) get the average end-of-season rating of the teams that went
       down. The idea is that the clubs moving between the two divisions are
       of similar strength; it also keeps the league's total rating unchanged
       when as many teams come up as go down. Teams that played Serie A long
       ago are treated as newcomers too, since a rating from years before says
       little about today's squad.
    2. **Regression to the mean.** Every rating is pulled towards the
       average of last season's league, keeping only ``carry_over`` of its
       distance from it, because transfers and changes over the summer make
       last season's strength only a partial guide to the next.
    3. Teams that left the league are dropped.
    """
    if not ratings:
        return dict.fromkeys(teams, settings.initial_rating)

    previous_teams = set(ratings)
    average = sum(ratings.values()) / len(ratings)
    relegated = previous_teams - teams
    newcomer_rating = (
        sum(ratings[team] for team in relegated) / len(relegated) if relegated else average
    )

    starting = {}
    for team in teams:
        base = ratings.get(team, newcomer_rating)
        starting[team] = average + settings.carry_over * (base - average)
    return starting


def _run(
    matches: pd.DataFrame, settings: EloSettings
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Walk through every match in date order, updating ratings as we go.

    Returns the ratings before every match, those of the two sides after it,
    and the ratings after the last match. :func:`compute_elo`,
    :func:`rating_history` and :func:`final_ratings` are thin wrappers around
    this function, so they can never disagree.
    """
    if not matches["date"].is_monotonic_increasing:
        raise ValueError("Matches must be sorted by date to compute ratings without look-ahead")

    # Plain Python lists, one per column: simple and fast to walk through in order.
    seasons = matches["season"].astype(str).tolist()
    home_teams = matches["home_team"].astype(str).tolist()
    away_teams = matches["away_team"].astype(str).tolist()
    # A match still to be played has no goals: its difference is NaN.
    goal_differences = [
        home - away
        for home, away in zip(
            matches["home_goals"].astype(float), matches["away_goals"].astype(float), strict=True
        )
    ]

    teams_by_season: dict[str, set[str]] = {}
    for season, home, away in zip(seasons, home_teams, away_teams, strict=True):
        teams_by_season.setdefault(season, set()).update((home, away))

    ratings: dict[str, float] = {}
    current_season = None
    home_before, away_before, expected = [], [], []
    home_after, away_after = [], []
    for season, home, away, goal_difference in zip(
        seasons, home_teams, away_teams, goal_differences, strict=True
    ):
        if season != current_season:
            current_season = season
            ratings = _start_season(ratings, teams_by_season[season], settings)

        # Record the situation before kick-off: this is what a prediction may use.
        home_rating, away_rating = ratings[home], ratings[away]
        home_expected = expected_home_score(home_rating, away_rating, settings.home_advantage)
        home_before.append(home_rating)
        away_before.append(away_rating)
        expected.append(home_expected)

        if math.isnan(goal_difference):
            home_after.append(home_rating)
            away_after.append(away_rating)
            continue  # not played yet: there is nothing to learn from
        # Then learn from the result. The actual score for the home side is
        # 1 for a win, 0.5 for a draw and 0 for a loss.
        actual = 1.0 if goal_difference > 0 else 0.0 if goal_difference < 0 else 0.5
        change = (
            settings.k_factor
            * goal_difference_multiplier(int(goal_difference))
            * (actual - home_expected)
        )
        ratings[home] = home_rating + change
        ratings[away] = away_rating - change
        home_after.append(ratings[home])
        away_after.append(ratings[away])

    pre_match = pd.DataFrame(
        {"home_elo": home_before, "away_elo": away_before, "home_elo_expected": expected},
        index=matches.index,
    )
    after = pd.DataFrame({"home": home_after, "away": away_after}, index=matches.index)
    return pre_match, after, ratings


def compute_elo(matches: pd.DataFrame, settings: EloSettings | None = None) -> pd.DataFrame:
    """Compute every team's Elo rating before each match.

    Args:
        matches: The match table, sorted by date (as ``load_matches()`` returns
            it). Needs the columns ``season``, ``date``, ``home_team``,
            ``away_team``, ``home_goals`` and ``away_goals``. A match without
            goals, still to be played, gets its ratings and changes none.
        settings: The Elo settings; the defaults of :class:`EloSettings` if
            omitted.

    Returns:
        A table with the same rows (and index) as ``matches`` and three columns:
        ``home_elo`` and ``away_elo``, the two ratings before kick-off, and
        ``home_elo_expected``, the home team's expected score. It can be joined
        to the match table with ``matches.join(compute_elo(matches))``.

    Raises:
        ValueError: If the matches are not sorted by date.
    """
    pre_match, _, _ = _run(matches, settings or EloSettings())
    return pre_match


def rating_history(matches: pd.DataFrame, settings: EloSettings | None = None) -> pd.DataFrame:
    """Every team's rating day by day, to draw its story.

    Same arguments as :func:`compute_elo`.

    Returns:
        One row per day with a match and one column per team, in alphabetical
        order: the rating at the end of that day. A team that was not in the
        league that season has no value there, so a line drawn from the table
        stops instead of pretending to know how it was doing in Serie B.
    """
    before, after, _ = _run(matches, settings or EloSettings())
    sides = [
        pd.DataFrame(
            {
                "season": matches["season"],
                "date": matches["date"],
                "team": matches[f"{side}_team"],
                "before": before[f"{side}_elo"],
                "after": after[side],
            }
        )
        for side in ("home", "away")
    ]
    table = pd.concat(sides).pivot(index=["season", "date"], columns="team")
    # Between two matches a rating stands still; before the first match of the
    # season it is the one the team started with.
    ends = table["after"].groupby(level="season").ffill()
    starts = table["before"].groupby(level="season").bfill()
    history = ends.fillna(starts)
    return pd.DataFrame(
        history.to_numpy(dtype=float),
        index=history.index.get_level_values("date"),
        columns=pd.Index([str(team) for team in history.columns], name="team"),
    )


def final_ratings(matches: pd.DataFrame, settings: EloSettings | None = None) -> pd.DataFrame:
    """Return the ratings after the last match, for the teams of the latest season.

    Same arguments as :func:`compute_elo`.

    Returns:
        A table with one row per team (``team``, ``elo``), strongest first,
        numbered from 1.
    """
    _, _, ratings = _run(matches, settings or EloSettings())
    table = pd.DataFrame(
        sorted(ratings.items(), key=lambda item: -item[1]), columns=["team", "elo"]
    )
    table.index = pd.RangeIndex(1, len(table) + 1, name="rank")
    return table
