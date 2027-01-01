"""Tests for the sealed final check (``seriea.evaluation.final_check``).

The check runs once, in May 2027, so nobody will have a second chance to
notice a mistake in it. These tests try it now, on a made-up league: that it
refuses to open early, that it judges only the sealed matches, that its
questions can be answered both ways. The last ones guard the *frozen* models:
if a change to the code moves their forecasts, it has to be found out here and
not in May.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd
import pytest

from seriea import cli
from seriea.evaluation import final_check, holdout
from seriea.evaluation.backtest import BacktestError, walk_forward
from seriea.evaluation.final_check import (
    FINAL_SEASON,
    PROMISED_GAPS,
    final_forecasts,
    latest_recorded,
    open_seal,
    overconfidence,
    verdicts,
)
from seriea.forecasts import PROBABILITY_COLUMNS, make_forecast
from seriea.models.absences import ABSENCE_WEIGHTS, SQUAD_WEIGHTS
from seriea.models.calibration import (
    PAST_ODDS_CALIBRATION,
    TWO_SPEED_WITH_ELO,
    Calibration,
    calibrated_past_odds,
    two_speed_with_elo,
)
from seriea.models.past_odds import PastOddsModel
from seriea.models.two_speed import TwoSpeedModel
from seriea.seasons import Season
from tests.helpers import synthetic_league

SEASON = "2012-13"
START = pd.Timestamp("2012-10-01")
NO_LINEUPS = pd.DataFrame(columns=["season", "home_team", "away_team", "team", "player", "minutes"])


def _forecast(index: Sequence[int], row: tuple[float, float, float]) -> pd.DataFrame:
    """The same probabilities for every match."""
    return make_forecast(pd.Index(index), np.tile(row, (len(index), 1)))


def test_the_seal_opens_only_when_the_season_is_over() -> None:
    """One match still to be played is enough to keep it closed."""
    league = synthetic_league(seasons=3)
    with pytest.raises(BacktestError, match="29 of the 30 matches"):
        open_seal(league.iloc[:-1], SEASON, START)
    with pytest.raises(BacktestError, match="0 of the"):
        open_seal(league, "2013-14", START)


def test_only_the_sealed_matches_are_judged() -> None:
    """Those of the season before the seal were already used to choose the models."""
    league = synthetic_league(seasons=3)
    opened = open_seal(league, SEASON, START)
    chosen = league.loc[opened]
    assert 0 < len(chosen) < 30
    assert (chosen["date"] >= START).all()
    assert set(chosen["season"]) == {SEASON}
    assert len(chosen) == ((league["season"] == SEASON) & (league["date"] >= START)).sum()


def test_the_forecasts_are_those_of_the_backtest() -> None:
    """The frozen models, each corrected for both squads, and their three yardsticks."""
    league = synthetic_league(seasons=3)
    opened = open_seal(league, SEASON, START)
    found = final_forecasts(league, NO_LINEUPS, opened, SEASON)

    assert set(found) == {
        "past-odds + calibration + absences",
        "past-odds + calibration + squads",
        "two-speed + elo + absences",
        "two-speed + elo + squads",
        "frequencies",
        "bookmakers (avg)",
    }
    assert all(forecast.index.equals(opened) for forecast in found.values())
    # Without line-ups nothing is corrected: what is left is the model itself.
    plain = walk_forward(league, calibrated_past_odds(), [Season.parse(SEASON)]).loc[opened]
    pd.testing.assert_frame_equal(found["past-odds + calibration + absences"], plain)


def test_the_closing_odds_are_there_when_the_table_has_them() -> None:
    """They are the yardstick of the forecasts of the last hour."""
    league = synthetic_league(seasons=3)
    for outcome in ("home", "draw", "away"):
        league[f"odds_avg_close_{outcome}"] = league[f"odds_avg_{outcome}"]
    opened = open_seal(league, SEASON, START)
    assert "bookmakers (avg_close)" in final_forecasts(league, NO_LINEUPS, opened, SEASON)


def test_overconfidence_tells_honest_probabilities_from_bold_ones() -> None:
    """About zero if what was called 50% happens half the time; large if it does not."""
    results = pd.Series(["H"] * 50 + ["D"] * 30 + ["A"] * 20)
    index = list(results.index)
    assert overconfidence(_forecast(index, (0.5, 0.3, 0.2)), results) == pytest.approx(0, abs=1e-9)
    assert overconfidence(_forecast(index, (0.8, 0.15, 0.05)), results) > 2
    assert overconfidence(_forecast(index, (0.35, 0.33, 0.32)), results) < 0


def _check(ours: tuple[float, float, float]) -> pd.DataFrame:
    """The verdicts on 200 matches where the truth is 60/25/15 for one side or the other."""
    results = pd.Series(["H"] * 60 + ["D"] * 25 + ["A"] * 15 + ["A"] * 60 + ["D"] * 25 + ["H"] * 15)
    home, away = list(range(100)), list(range(100, 200))

    def both(row: tuple[float, float, float]) -> pd.DataFrame:
        mirrored = (row[2], row[1], row[0])
        return pd.concat([_forecast(home, row), _forecast(away, mirrored)])

    forecasts = {name: both(ours) for name in PROMISED_GAPS}
    forecasts["frequencies"] = both((0.375, 0.25, 0.375))
    forecasts["bookmakers (avg)"] = both((0.6, 0.25, 0.15))
    return verdicts(forecasts, pd.DataFrame({"result": results}))


def test_a_good_model_passes_every_question() -> None:
    """Three questions for each of the two models judged."""
    found = _check((0.6, 0.25, 0.15))
    assert len(found) == 3 * len(PROMISED_GAPS)
    assert found["passed"].all()


def test_a_bad_model_fails_them() -> None:
    """A check nobody can fail would prove nothing."""
    assert not _check((0.02, 0.03, 0.95))["passed"].any()


def test_the_record_counts_with_the_last_forecast_of_each_match() -> None:
    """Recorded twice, a match is judged once; those of other seasons are ignored."""
    league = synthetic_league(seasons=3)
    opened = open_seal(league, SEASON, START)
    match = league.loc[opened[0]]
    line = {"season": SEASON, "home_team": match["home_team"], "away_team": match["away_team"]}
    record = pd.DataFrame(
        [
            {**line, "made_at": "2013-01-02", "p_home": 0.2, "p_draw": 0.3, "p_away": 0.5},
            {**line, "made_at": "2013-01-01", "p_home": 0.1, "p_draw": 0.3, "p_away": 0.6},
            {**line, "season": "2011-12", "made_at": "2013-01-03"}
            | {"p_home": 0.9, "p_draw": 0.05, "p_away": 0.05},
        ]
    )
    found = latest_recorded(record, league.loc[opened])
    assert list(found.index) == [opened[0]]
    assert found[PROBABILITY_COLUMNS].iloc[0].tolist() == [0.2, 0.3, 0.5]


# --- The command -------------------------------------------------------------


def _install(monkeypatch: pytest.MonkeyPatch, league: pd.DataFrame, record: pd.DataFrame) -> None:
    monkeypatch.setattr(cli, "load_matches", lambda: league)
    monkeypatch.setattr(cli, "load_lineups", lambda: NO_LINEUPS)
    monkeypatch.setattr(cli, "load_record", lambda: record)
    monkeypatch.setattr(final_check, "FINAL_SEASON", SEASON)
    monkeypatch.setattr(holdout, "HOLDOUT_START", START)


def test_the_command_stays_closed_until_the_end_of_the_season(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Asked too early, it says so and shows no score at all."""
    _install(monkeypatch, synthetic_league(seasons=3).iloc[:-1], pd.DataFrame())
    assert cli.main(["final-check"]) == 1
    assert "sealed" in caplog.text
    assert capsys.readouterr().out == ""


def test_the_command_prints_the_whole_check(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The verdicts first, then what is only described: last hour, record, simulation."""
    league = synthetic_league(seasons=3)
    opened = open_seal(league, SEASON, START)
    record = league.loc[opened[:3], ["season", "home_team", "away_team"]].assign(
        made_at="2013-01-01", p_home=0.4, p_draw=0.3, p_away=0.3
    )
    _install(monkeypatch, league, record)

    assert cli.main(["final-check", "--simulations", "50"]) == 0

    output = capsys.readouterr().out
    assert f"{len(opened)} matches" in output
    for expected in ("passed", "An hour before kick-off", "written down", "points only"):
        assert expected in output


# --- The frozen models -------------------------------------------------------


def test_the_check_is_about_the_matches_sealed_in_december_2026() -> None:
    """The season in progress when the seal was decided, and the promises of its plan."""
    assert FINAL_SEASON == "2026-27"
    assert PROMISED_GAPS == {
        "past-odds + calibration + absences": 0.0018,
        "two-speed + elo + absences": 0.0043,
    }


def test_the_settings_are_frozen() -> None:
    """Written in docs/final-check.md on 1 January 2027: until the check they stay these."""
    assert (
        Calibration(home=0.0191, tilt=0.0308, draw=0.0082, distance=-0.0854, own_draw=-0.3757)
        == PAST_ODDS_CALIBRATION
    )
    assert (
        Calibration(
            home=-0.0009,
            tilt=0.0833,
            draw=-0.0185,
            distance=-0.0637,
            own_draw=-0.3083,
            partner_tilt=0.2508,
            partner_draw=0.3345,
        )
        == TWO_SPEED_WITH_ELO
    )
    for name, last, today in (
        ("past-odds + calibration", -0.80, -1.42),
        ("two-speed + elo", -1.04, -1.45),
    ):
        assert (ABSENCE_WEIGHTS[name], SQUAD_WEIGHTS[name]) == (last, today)
    past_odds, two_speed = vars(PastOddsModel()), vars(TwoSpeedModel())
    for found, expected in (
        (past_odds, {"odds_weight": 300.0, "odds_half_life_days": 12.0, "share": 0.2}),
        (past_odds, {"window_days": 5840, "ridge": 1.0, "half_life_days": 270.0}),
        (two_speed, {"shares": (0.7, 0.7, 0.3), "slow_half_life_days": 1095.0}),
        (two_speed, {"slow_ridge": 20.0, "window_days": 5840}),
        (two_speed, {"ridge": 10.0, "half_life_days": 180.0}),
    ):
        assert {name: found[name] for name in expected} == expected


FROZEN = {
    "past-odds + calibration": [
        [0.6935495, 0.1791702, 0.1272803],
        [0.2611088, 0.2871410, 0.4517502],
        [0.6398319, 0.2239832, 0.1361849],
    ],
    "two-speed + elo": [
        [0.6669347, 0.1921839, 0.1408814],
        [0.2794194, 0.2841895, 0.4363911],
        [0.6560037, 0.2106723, 0.1333240],
    ],
}
"""Three forecasts of each model on the made-up league, as they were on 1 January 2027."""


@pytest.mark.parametrize("name", list(FROZEN))
def test_the_forecasts_are_frozen(name: str) -> None:
    """On the made-up league the models give today's probabilities, to the fifth decimal.

    The settings could stay the same and the forecasts change, because of a
    "harmless" rewrite or of a new version of a library. If this test fails,
    undo what caused it; or wait for the final check.
    """
    model = {m.name: m for m in (calibrated_past_odds(), two_speed_with_elo())}[name]
    league = synthetic_league(seasons=3, teams=8, seed=7)
    found = walk_forward(league, model, [Season.parse(SEASON)])
    assert found.iloc[[0, 27, 55]].to_numpy() == pytest.approx(np.array(FROZEN[name]), abs=1e-5)
