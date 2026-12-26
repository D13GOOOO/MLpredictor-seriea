"""Tests for the forecasts of the next round (``seriea.upcoming``).

The made-up league of ``tests/helpers.py`` is cut before its last matches,
which become the fixtures to forecast. The most important test: a match still
to be played gets exactly the forecast the backtest gives it, so the scores
of ``seriea evaluate`` describe these forecasts too.
"""

import numpy as np
import pandas as pd
import pytest

from seriea.evaluation.backtest import walk_forward
from seriea.forecasts import PROBABILITY_COLUMNS
from seriea.models.absences import ABSENCE_WEIGHTS, SQUAD_WEIGHTS, AbsencesModel
from seriea.models.bookmakers import BookmakerModel
from seriea.models.calibration import calibrated_past_odds
from seriea.models.dixon_coles import RHO_COLUMN
from seriea.models.past_odds import PastOddsModel
from seriea.models.poisson import GOAL_COLUMNS
from seriea.seasons import Season
from seriea.upcoming import SeasonOverError, forecast_round, next_round, unknown_results
from tests.helpers import synthetic_league

ODDS = [f"odds_avg_{name}" for name in ("home", "draw", "away", "over_2_5", "under_2_5")]
NOW = pd.Timestamp("2027-01-01 12:00", tz="UTC")


def _fixtures(rows: list[tuple[int, str, str, str, bool]]) -> pd.DataFrame:
    """Fixtures from (round, kick-off, home, away, finished)."""
    table = pd.DataFrame(rows, columns=["round", "kickoff", "home_team", "away_team", "finished"])
    table["kickoff"] = pd.to_datetime(table["kickoff"], utc=True)
    return table.assign(season="2026-27", confirmed=True)


def _league() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The league up to its last week, the fixtures of that week, and the whole league."""
    league = synthetic_league(seasons=3)
    week = league["date"].dt.to_period("W")
    last = week == week.iloc[-1]
    coming = league[last]
    fixtures = coming[["season", "home_team", "away_team", *ODDS]].assign(
        round=10, kickoff=coming["date"].dt.tz_localize("UTC"), finished=False, confirmed=True
    )
    return league[~last], fixtures.reset_index(drop=True), league


def _lineups(league: pd.DataFrame, out: str) -> pd.DataFrame:
    """Sixteen players a side, always the same, but two of ``out``'s miss its last match."""
    rows = []
    last = league[(league["home_team"] == out) | (league["away_team"] == out)].index[-1]
    for index, match in league.iterrows():
        for team in (match["home_team"], match["away_team"]):
            gone = 2 if team == out and index == last else 0
            for number in range(gone, 16 + gone):
                minutes = 90.0 if number < 11 + gone else 0.0
                key = (match["season"], match["home_team"], match["away_team"], team)
                rows.append((*key, str(number), minutes))
    columns = ["season", "home_team", "away_team", "team", "player", "minutes"]
    return pd.DataFrame(rows, columns=columns)


def test_the_next_round_is_the_one_of_the_next_match() -> None:
    """Matches already over, started or of later rounds are left out."""
    fixtures = _fixtures(
        [
            (16, "2026-12-20 17:00", "A", "B", True),
            (17, "2027-01-01 11:30", "C", "D", False),  # being played right now
            (17, "2027-01-02 14:00", "E", "F", False),
            (17, "2027-01-04 19:45", "G", "H", False),
            (18, "2027-01-06 17:00", "B", "A", False),
        ]
    )
    assert next_round(fixtures, NOW)["home_team"].tolist() == ["E", "G"]


def test_postponed_and_recovered_matches_go_by_their_date() -> None:
    """One moved to March waits until March; one recovered among these days is included."""
    fixtures = _fixtures(
        [
            (17, "2027-01-02 14:00", "A", "B", False),
            (12, "2027-01-02 17:00", "C", "D", False),  # a match of November, played now
            (17, "2027-01-03 19:45", "E", "F", False),
            (17, "2027-03-10 19:45", "G", "H", False),  # postponed
        ]
    )
    assert next_round(fixtures, NOW)["home_team"].tolist() == ["A", "C", "E"]


def test_a_finished_season_has_no_next_round() -> None:
    """In summer the command must say so, not fail in an obscure way."""
    fixtures = _fixtures([(38, "2026-05-30 17:00", "A", "B", True)])
    with pytest.raises(SeasonOverError):
        next_round(fixtures, NOW)


def test_results_missing_from_our_table_are_found() -> None:
    """A match that is over but not in the table makes the forecast older than it looks."""
    fixtures = _fixtures(
        [
            (16, "2026-12-19 17:00", "A", "B", True),
            (16, "2026-12-20 17:00", "C", "D", True),
            (17, "2027-01-02 14:00", "B", "C", False),
        ]
    )
    matches = pd.DataFrame({"season": ["2026-27"], "home_team": ["A"], "away_team": ["B"]})
    assert unknown_results(matches, fixtures)["home_team"].tolist() == ["C"]


def test_the_forecast_is_the_one_of_the_backtest() -> None:
    """Same model, same information: the same probabilities, to the last digit."""
    played, fixtures, league = _league()
    expected = walk_forward(league, calibrated_past_odds(), [Season(2012)]).loc[len(played) :]

    forecast = forecast_round(played, fixtures)

    np.testing.assert_allclose(forecast[PROBABILITY_COLUMNS], expected, atol=1e-9)
    assert (forecast["squads"] == "unknown").all()
    bookmakers = walk_forward(league, BookmakerModel("avg"), [Season(2012)]).loc[len(played) :]
    np.testing.assert_allclose(
        forecast[["bookmakers_home", "bookmakers_draw", "bookmakers_away"]], bookmakers
    )


def test_the_forecast_carries_what_the_scores_are_made_of() -> None:
    """The expected goals and the dependence between low scores give back the model's results.

    They are those of the goals model, before any correction of the three
    probabilities: the plain past-odds model, without its calibration.
    """
    played, fixtures, league = _league()
    model = PastOddsModel()
    table = model.add_features(league).loc[len(played) :]

    forecast = forecast_round(played, fixtures)

    columns = [*GOAL_COLUMNS, RHO_COLUMN]
    np.testing.assert_allclose(forecast[columns], table[columns], atol=1e-9)


def test_a_round_across_two_weeks_is_forecast_in_one_go() -> None:
    """The Monday match must not wait for Sunday's results, nor stumble on their absence."""
    played, fixtures, _ = _league()
    later = fixtures.copy()
    later.loc[later.index[-1], "kickoff"] += pd.Timedelta(days=7)

    pd.testing.assert_frame_equal(
        forecast_round(played, later)[PROBABILITY_COLUMNS],
        forecast_round(played, fixtures)[PROBABILITY_COLUMNS],
    )


def test_without_odds_there_is_a_forecast_all_the_same() -> None:
    """The model learns from the odds of past matches, never from the match's own."""
    played, fixtures, _ = _league()
    without = forecast_round(played, fixtures.drop(columns=ODDS))
    pd.testing.assert_frame_equal(
        without[PROBABILITY_COLUMNS], forecast_round(played, fixtures)[PROBABILITY_COLUMNS]
    )
    assert without["bookmakers_home"].isna().all()


def test_the_absences_correct_the_forecast() -> None:
    """With the line-ups the forecast is that of the model "+ absences" in the backtest."""
    played, fixtures, league = _league()
    lineups = _lineups(played, out=str(fixtures["home_team"].iloc[0]))
    base = calibrated_past_odds()
    model = AbsencesModel(base, ABSENCE_WEIGHTS[base.name], lineups)
    expected = walk_forward(league, model, [Season(2012)]).loc[len(played) :]

    forecast = forecast_round(played, fixtures, lineups=lineups)

    # Only the first match of the week: after it, the backtest has moved on.
    np.testing.assert_allclose(forecast[PROBABILITY_COLUMNS].iloc[0], expected.iloc[0], atol=1e-9)
    assert forecast["home_missing"].iloc[0] > 0
    assert forecast.loc[0, "squads"] == "last match"


def test_announced_squads_take_the_place_of_the_last_ones() -> None:
    """Only for the matches whose squads are out: the others keep the earlier correction."""
    played, fixtures, _ = _league()
    home, away = (str(fixtures[name].iloc[0]) for name in ("home_team", "away_team"))
    lineups = _lineups(played, out=home)
    announced = pd.DataFrame(
        [
            (fixtures["season"].iloc[0], home, away, team, str(number), 0.0)
            for team, first in ((home, 0), (away, 3))  # everybody is back; three are out
            for number in range(first, first + 16)
        ],
        columns=lineups.columns,
    )
    before = forecast_round(played, fixtures, lineups=lineups)

    after = forecast_round(played, fixtures, lineups=lineups, announced=announced)

    assert after["squads"].tolist() == ["announced", *before["squads"].iloc[1:]]
    names = ["home_missing", "away_missing", "p_home", "bookmakers_home", "bookmakers_away"]
    now = dict(zip(names, after[names].to_numpy(dtype=float)[0], strict=True))
    then = dict(zip(names, before[names].to_numpy(dtype=float)[0], strict=True))
    assert now["home_missing"] < then["home_missing"]
    assert now["away_missing"] > 0
    assert now["p_home"] > then["p_home"]
    # The bookmakers' odds, set days before, get their own correction.
    gap = now["home_missing"] - now["away_missing"]
    moved = np.log(now["bookmakers_home"] / now["bookmakers_away"])
    early = np.log(then["bookmakers_home"] / then["bookmakers_away"])
    assert moved - early == pytest.approx(SQUAD_WEIGHTS["bookmakers (avg)"] * gap)
    pd.testing.assert_frame_equal(after.iloc[1:], before.iloc[1:])
