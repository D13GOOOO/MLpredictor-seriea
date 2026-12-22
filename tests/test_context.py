"""Tests for the context features (``seriea.context``).

Context features describe the circumstances of a match rather than the
strength of the teams: how rested each side is, what it still has to play
for. Like every feature, each one may only use what was known before
kick-off, and the tests check that by cutting the history short.
"""

import pandas as pd
import pytest

from seriea.context import CONTEXT_GROUPS, add_context, travel
from seriea.context.schedule import add_rest
from seriea.context.standings import (
    STANDINGS_COLUMNS,
    LeagueFormat,
    add_standings,
    serie_a_format,
)
from seriea.context.travel import STADIUMS, add_travel, distance_km
from seriea.teams import CANONICAL_TEAMS
from tests.helpers import synthetic_league, synthetic_stadiums


def _tiny_league() -> pd.DataFrame:
    """Five matches between three teams, with known dates."""
    rows = [
        ("2020-09-20", "A", "B", 1, 0),
        ("2020-09-23", "C", "A", 2, 2),  # A played 3 days before
        ("2020-09-27", "B", "C", 0, 1),  # B played 7 days before, C 4 days before
        ("2020-10-18", "A", "C", 3, 1),  # A 25 days, C 21 days: both capped at 14
        ("2020-10-19", "B", "A", 1, 1),  # B played 22 days before, A 1 day before
    ]
    frame = pd.DataFrame(
        rows, columns=["date", "home_team", "away_team", "home_goals", "away_goals"]
    )
    frame["date"] = pd.to_datetime(frame["date"])
    frame["season"] = "2020-21"
    return frame


def test_rest_counts_the_days_since_each_sides_previous_match() -> None:
    """In weeks, capped at two: a first match counts as fully rested."""
    table = add_rest(_tiny_league())

    assert table["home_rest"].tolist() == pytest.approx([2.0, 2.0, 1.0, 2.0, 2.0])
    assert table["away_rest"].tolist() == pytest.approx([2.0, 3 / 7, 4 / 7, 2.0, 1 / 7])


def test_rest_does_not_look_ahead() -> None:
    """The rest of a match must not change when later matches are removed."""
    matches = synthetic_league(seasons=2)
    full = add_rest(matches)
    for cut in (1, 7, 30, 31, 45):
        pd.testing.assert_frame_equal(add_rest(matches.iloc[:cut]), full.iloc[:cut])


# --- Standings ---------------------------------------------------------------------------


def _small_format(season: str) -> LeagueFormat:
    """A four-team league where only the leader qualifies and the last one goes down."""
    return LeagueFormat(teams=4, european_places=1, relegated=1)


def test_standings_measure_the_gaps_in_points_still_available() -> None:
    """Gaps to the European places and above the relegation zone, over the points left.

    After the first day A has 3 points, C and D 1, B 0, and every team has
    five of its six matches left: 3 x 5 + 3 = 18 points of scale. In A-C on
    the second day, A leads (gap 0) and is 3 points above the last place
    (3/18); C is 2 behind the leader (2/18) and 1 above the last (1/18). On
    the first day every gap is 0.
    """
    rows = [
        ("2020-09-20", "A", "B", 1, 0),
        ("2020-09-20", "C", "D", 0, 0),
        ("2020-09-27", "A", "C", 0, 0),
    ]
    matches = pd.DataFrame(
        rows, columns=["date", "home_team", "away_team", "home_goals", "away_goals"]
    )
    matches["date"] = pd.to_datetime(matches["date"])
    matches["season"] = "2020-21"

    table = add_standings(matches, _small_format)

    first_day = table.iloc[:2]
    assert (first_day[STANDINGS_COLUMNS] == 0).all().all()
    second = table.iloc[2]
    assert second["home_europe_gap"] == pytest.approx(0.0)
    assert second["home_relegation_margin"] == pytest.approx(3 / 18)
    assert second["away_europe_gap"] == pytest.approx(2 / 18)
    assert second["away_relegation_margin"] == pytest.approx(1 / 18)


def test_standings_do_not_look_ahead() -> None:
    """Matches of the same day do not see each other, and later matches change nothing."""
    matches = synthetic_league(seasons=2)
    league = lambda season: LeagueFormat(teams=6, european_places=2, relegated=1)  # noqa: E731
    full = add_standings(matches, league)
    for cut in (1, 7, 30, 31, 45):
        pd.testing.assert_frame_equal(add_standings(matches.iloc[:cut], league), full.iloc[:cut])


@pytest.mark.parametrize(
    ("season", "expected"),
    [("1995-96", LeagueFormat(18, 4, 4)), ("2004-05", LeagueFormat(20, 4, 3))],
)
def test_serie_a_format(season: str, expected: LeagueFormat) -> None:
    """18 teams and 4 relegated until 2003-04, 20 teams and 3 relegated since."""
    assert serie_a_format(season) == expected


def test_add_context_adds_every_group_s_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every covariate named in CONTEXT_GROUPS gets its two columns, for every match."""
    monkeypatch.setattr(travel, "STADIUMS", synthetic_stadiums())
    matches = synthetic_league(seasons=2)
    weather = pd.DataFrame(
        {
            "match_id": matches["match_id"],
            "temperature_max": 25.0,
            "precipitation": 2.0,
            "wind_max": 12.0,
        }
    )
    cups = pd.DataFrame(
        {
            "date": pd.to_datetime(["2013-09-18"]),
            "competition": ["Champions League"],
            "home_team": [matches["home_team"].iloc[0]],
            "away_team": ["Foreign club"],
        }
    )
    squads = pd.DataFrame(
        {
            "season": [matches["season"].iloc[-1]],
            "team": [matches["home_team"].iloc[-1]],
            "squad_lost": [0.1],
            "squad_new": [0.05],
            "window_closes": pd.to_datetime(["2013-08-31"]),
        }
    )
    table = add_context(matches, weather, cups, squads)

    for covariates in CONTEXT_GROUPS.values():
        for name in covariates:
            assert table[[f"home_{name}", f"away_{name}"]].notna().all().all()


# --- Travel ------------------------------------------------------------------------------


def test_every_team_has_a_stadium() -> None:
    """Each team of the table needs coordinates, or the travel feature cannot be computed."""
    assert set(STADIUMS) == set(CANONICAL_TEAMS)


def test_distance_between_stadiums() -> None:
    """San Siro to the Stadio Olimpico is about 477 km as the crow flies; a derby is 0."""
    assert distance_km("Milan", "Roma") == pytest.approx(477, abs=10)
    assert distance_km("Inter", "Milan") == pytest.approx(0.0)


def test_travel_is_the_away_side_s_distance() -> None:
    """The away side travels the distance between the stadiums, in units of 500 km."""
    matches = pd.DataFrame({"home_team": ["Roma", "Inter"], "away_team": ["Milan", "Milan"]})

    table = add_travel(matches)

    assert table["home_travel"].tolist() == [0.0, 0.0]
    assert table["away_travel"].tolist() == pytest.approx([distance_km("Milan", "Roma") / 500, 0.0])
