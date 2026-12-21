"""Sanity checks on the match table.

Data downloaded from the internet can contain mistakes: a typo in a score, a
match listed twice, a result letter that contradicts the goals. If such errors
reached a model they would quietly distort its predictions, and nobody would
notice. So, before the match table is saved, this module checks it.

How it is organised:

* Each check is a small, independent function that receives the whole table
  and returns a list of problems it found, written as readable sentences (an
  empty list means "all good"). Adding a new check means writing one more
  such function and adding it to :data:`ROW_CHECKS`.
* :func:`find_problems` runs every check and collects the results.
* :func:`validate_matches` does the same but raises an error if anything was
  found. This is what the pipeline calls.

Every problem message says how many rows are affected and shows a few match
ids as examples, so the offending rows are easy to find.
"""

from __future__ import annotations

from collections.abc import Callable, Collection

import pandas as pd

from seriea.seasons import Season

REQUIRED = [
    "match_id",
    "season",
    "date",
    "home_team",
    "away_team",
    "home_goals",
    "away_goals",
    "result",
]
"""Columns that must have a value in every row: without them a match is useless."""

_MAX_EXAMPLES = 5
"""How many example match ids a problem message shows at most."""


class DataValidationError(ValueError):
    """Raised when the match table fails one or more checks.

    The message lists every problem found, one per line, and the list itself is
    available as the ``problems`` attribute for code that wants to inspect it.
    """

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("Match data failed validation:\n  - " + "\n  - ".join(problems))


def _examples(matches: pd.DataFrame, mask: pd.Series) -> str:
    """Describe the rows selected by ``mask``: how many, plus a few of their match ids.

    ``mask`` is a column of True/False values, one per row, where True marks a
    row with the problem being reported. Example output:
    ``"2 rows, e.g. ['2526-inter-milan', '2526-roma-lazio']"``.
    """
    ids = matches.loc[mask, "match_id"].head(_MAX_EXAMPLES).tolist()
    more = " ..." if mask.sum() > _MAX_EXAMPLES else ""
    return f"{int(mask.sum())} rows, e.g. {ids}{more}"


# --- Checks on single rows -------------------------------------------------------
#
# These checks look at each match on its own (or, for duplicates, compare
# matches with each other). They apply to every season, finished or not.


def check_required_values(matches: pd.DataFrame) -> list[str]:
    """Every row must have a value in each of the :data:`REQUIRED` columns."""
    return [
        f"missing {column}: {_examples(matches, matches[column].isna())}"
        for column in REQUIRED
        if matches[column].isna().any()
    ]


def check_unique_ids(matches: pd.DataFrame) -> list[str]:
    """No match may appear twice.

    The id combines season, home team and away team, and in a league every club
    hosts every other club exactly once per season, so a repeated id means a
    duplicated row. ``keep=False`` marks *all* copies, not only the second one,
    so the message shows every row involved.
    """
    duplicated = matches["match_id"].duplicated(keep=False)
    if duplicated.any():
        return [f"the same fixture appears twice: {_examples(matches, duplicated)}"]
    return []


def check_teams_differ(matches: pd.DataFrame) -> list[str]:
    """A team cannot play against itself."""
    same = matches["home_team"] == matches["away_team"]
    return [f"a team plays itself: {_examples(matches, same)}"] if same.any() else []


def check_goals(matches: pd.DataFrame) -> list[str]:
    """Goals cannot be negative, and the half-time score cannot exceed the final one.

    Half-time goals are missing in the oldest seasons. Comparing a missing value
    gives "unknown" rather than True or False; ``fillna(False)`` treats
    "unknown" as "no problem", since there is nothing to check.
    """
    problems = []
    negative = (matches["home_goals"] < 0) | (matches["away_goals"] < 0)
    if negative.any():
        problems.append(f"negative goals: {_examples(matches, negative)}")
    half_time_too_high = (matches["home_goals_half_time"] > matches["home_goals"]) | (
        matches["away_goals_half_time"] > matches["away_goals"]
    )
    half_time_too_high = half_time_too_high.fillna(False).astype(bool)
    if half_time_too_high.any():
        problems.append(
            f"more goals at half time than at full time: {_examples(matches, half_time_too_high)}"
        )
    return problems


def check_result_matches_score(matches: pd.DataFrame) -> list[str]:
    """The result letter (H, D, A) must agree with the score.

    We work out what the letter should be from the goals (``D`` by default,
    replaced by ``H`` where the home side scored more and by ``A`` where the
    away side did) and compare it with the letter in the data.
    """
    home, away = matches["home_goals"], matches["away_goals"]
    expected = pd.Series("D", index=matches.index).mask(home > away, "H").mask(home < away, "A")
    wrong = matches["result"] != expected
    return [f"result does not match the score: {_examples(matches, wrong)}"] if wrong.any() else []


def check_dates_in_season(matches: pd.DataFrame) -> list[str]:
    """Every match must be dated within the period its season can span.

    The period goes from 1 July to 31 August of the following year (see
    :class:`seriea.seasons.Season` for why it extends into August). A date
    outside it usually reveals a typo in the year.
    """
    seasons = matches["season"].map(Season.parse)
    first = pd.to_datetime(seasons.map(lambda s: s.first_possible_date))
    last = pd.to_datetime(seasons.map(lambda s: s.last_possible_date))
    outside = (matches["date"] < first) | (matches["date"] > last)
    return [f"date outside its season: {_examples(matches, outside)}"] if outside.any() else []


def check_odds(matches: pd.DataFrame) -> list[str]:
    """Every bookmaker price must be greater than 1.

    Decimal odds state how much a winning bet pays back for each unit staked,
    stake included. A price of 1 or less would mean losing money even when the
    bet wins, which no bookmaker offers: such a value can only be an error.
    Missing prices are fine (a comparison with a missing value is not True).
    """
    problems = []
    for column in [c for c in matches.columns if c.startswith("odds_")]:
        invalid = matches[column] <= 1.0
        if invalid.any():
            problems.append(f"{column} not above 1: {_examples(matches, invalid)}")
    return problems


def check_xg(matches: pd.DataFrame) -> list[str]:
    """Expected goals are a sum of probabilities, so they can never be negative.

    The check covers every xG column, whichever source it comes from
    (``home_xg``, ``home_xg_understat``...).
    """
    problems = []
    for column in [c for c in matches.columns if "_xg" in c]:
        negative = matches[column] < 0
        if negative.any():
            problems.append(f"negative {column}: {_examples(matches, negative)}")
    return problems


ROW_CHECKS: list[Callable[[pd.DataFrame], list[str]]] = [
    check_required_values,
    check_unique_ids,
    check_teams_differ,
    check_goals,
    check_result_matches_score,
    check_dates_in_season,
    check_odds,
    check_xg,
]
"""The checks run on every table, in this order."""


# --- Checks on whole seasons ----------------------------------------------------------


def check_complete_season(matches: pd.DataFrame, season: str) -> list[str]:
    """A finished season must contain every one of its matches.

    In a league of *n* teams each team hosts each of the other *n - 1* teams
    once, so a complete season has *n * (n - 1)* matches: 380 for 20 teams, 306
    for the 18-team seasons up to 2003-04. A smaller number means matches are
    missing from the file. This check only makes sense for seasons that are
    over, which is why the caller chooses which seasons to apply it to.

    Args:
        matches: The match table.
        season: The season label to check, e.g. ``"2024-25"``.
    """
    games = matches[matches["season"] == season]
    teams = set(games["home_team"]) | set(games["away_team"])
    expected = len(teams) * (len(teams) - 1)
    if len(games) != expected:
        return [f"{season}: {len(games)} matches, but {len(teams)} teams should play {expected}"]
    return []


# --- Entry points -------------------------------------------------------------------


def find_problems(matches: pd.DataFrame, complete_seasons: Collection[str] = ()) -> list[str]:
    """Run every check and return all the problems found.

    Args:
        matches: The match table.
        complete_seasons: Labels of the seasons that are over (e.g.
            ``"2024-25"``), on which :func:`check_complete_season` is run too.

    Returns:
        A list of problem descriptions; empty if the table passed every check.
    """
    problems = [problem for check in ROW_CHECKS for problem in check(matches)]
    for season in complete_seasons:
        problems.extend(check_complete_season(matches, season))
    return problems


def validate_matches(matches: pd.DataFrame, complete_seasons: Collection[str] = ()) -> None:
    """Check the match table and raise an error if anything is wrong.

    Same arguments as :func:`find_problems`. It returns nothing when the data
    is valid: reaching the next line of the caller means the data passed.

    Raises:
        DataValidationError: Listing every problem found.
    """
    problems = find_problems(matches, complete_seasons)
    if problems:
        raise DataValidationError(problems)
