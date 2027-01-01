"""Tests for the ``seriea`` command (``seriea.cli``).

The commands read the saved match table with ``load_matches``; here that
function is replaced by one returning the made-up league of
``tests/helpers.py``, so the tests need neither downloads nor saved files.
"""

from pathlib import Path

import pandas as pd
import pytest

from seriea import cli
from seriea.context import travel
from seriea.data.http import DownloadError
from seriea.evaluation.tuning import RECENCY_GRID
from seriea.features.table import Sources
from seriea.models.dixon_coles import DixonColesModel
from seriea.models.expected_goals import ExpectedGoalsModel
from seriea.models.poisson import PoissonModel
from seriea.seasons import Season
from tests.helpers import synthetic_league, synthetic_stadiums


@pytest.fixture(autouse=True)
def no_saved_lineups(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tests must not depend on the line-ups saved on this computer."""

    def missing() -> pd.DataFrame:
        raise FileNotFoundError("no line-ups")

    monkeypatch.setattr(cli, "load_lineups", missing)


@pytest.fixture(autouse=True)
def recorded(monkeypatch: pytest.MonkeyPatch) -> list[pd.DataFrame]:
    """The forecasts the commands record, kept here: the real record must not see made-up ones."""
    kept: list[pd.DataFrame] = []

    def keep(forecast: pd.DataFrame, made_at: pd.Timestamp) -> int:
        kept.append(forecast)
        return len(forecast)

    monkeypatch.setattr(cli, "record_forecasts", keep)
    return kept


def test_evaluate_prints_the_comparison(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``seriea evaluate`` backtests every model and prints its tables, goals included."""
    monkeypatch.setattr(cli, "load_matches", lambda: synthetic_league(seasons=3))

    assert cli.main(["evaluate", "--from", "2011-12"]) == 0

    output = capsys.readouterr().out
    assert "2011-12 to 2012-13: 60 matches forecast by every model" in output
    for expected in ("bookmakers (avg)", "elo", "poisson", "frequencies", "uniform", "Calibration"):
        assert expected in output
    assert "Calibration of the dixon-coles model" in output
    assert "Calibration of the expected-goals model" in output
    assert "Calibration of the two-speed model" in output
    assert "Calibration of the past-odds model" in output
    assert "Calibration of the past-odds + calibration model" in output
    assert "Calibration of the two-speed + elo model" in output
    assert "More than 2.5 goals" in output
    # The goals models are compared with the bookmakers on over/under too.
    over_under = output.split("More than 2.5 goals")[1]
    assert "dixon-coles" in over_under
    assert "expected-goals" in over_under
    # The calibration says nothing of the goals, so it has no line there.
    assert "calibration" not in over_under.split("Model + market track")[0]
    # The model + market track comes last, in a section of its own.
    market = output.split("Model + market track")[1]
    assert "market goals (avg)" in market


def test_evaluate_adds_the_missing_regulars_when_there_are_line_ups(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """With a table of line-ups the two best models appear corrected for the absences too."""
    monkeypatch.setattr(cli, "load_matches", lambda: synthetic_league(seasons=3))
    empty = pd.DataFrame(columns=["season", "home_team", "away_team", "team", "player", "minutes"])
    monkeypatch.setattr(cli, "load_lineups", lambda: empty)

    assert cli.main(["evaluate", "--from", "2012-13"]) == 0

    output = capsys.readouterr().out
    assert "past-odds + absences" in output
    assert "two-speed + absences" in output
    assert "past-odds + calibration + absences" in output
    assert "two-speed + elo + absences" in output
    # The forecasts of the last hour are a table apart, bookmakers included.
    last_hour = output.split("An hour before kick-off")[1]
    for expected in ("past-odds + squads", "two-speed + squads", "bookmakers (avg) + squads"):
        assert expected in last_hour
    assert "+ squads" not in output.split("An hour before kick-off")[0]


def _coming_matches(monkeypatch: pytest.MonkeyPatch, odds: bool = True) -> None:
    """Three seasons of the made-up league, whose last two matches are still to be played."""
    league = synthetic_league(seasons=3)
    coming = league.iloc[-2:]
    soon = pd.Timestamp.now(tz="UTC").floor("min") + pd.Timedelta(hours=1)
    fixtures = coming[["season", "home_team", "away_team", *coming.filter(like="odds_")]].assign(
        round=10, kickoff=soon, finished=False, confirmed=True
    )
    if not odds:
        fixtures = fixtures.drop(columns=fixtures.filter(like="odds_").columns)
    monkeypatch.setattr(cli, "load_matches", lambda: league.iloc[:-2])
    monkeypatch.setattr(cli, "load_fixtures", lambda: fixtures.reset_index(drop=True))


def test_predict_prints_and_records_the_next_round(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    recorded: list[pd.DataFrame],
) -> None:
    """``seriea predict`` shows every match, our forecast, the bookmakers' and the credit."""
    _coming_matches(monkeypatch)

    assert cli.main(["predict"]) == 0

    output = capsys.readouterr().out
    assert "Round 10" in output
    assert "bookmakers" in output
    assert output.count("%") >= 12
    assert "Football-Data.org" in output  # its terms ask for the credit
    assert [len(forecast) for forecast in recorded] == [2]
    assert "2 forecasts recorded" in output


def test_predict_says_what_is_not_known_yet(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without odds and line-ups their columns would be empty: two sentences replace them."""
    _coming_matches(monkeypatch, odds=False)

    assert cli.main(["predict"]) == 0

    output = capsys.readouterr().out
    assert "odds are not out yet" in output
    assert "missing regulars are not known" in output
    assert " - \n" not in output and "bookmakers 1" not in output


def test_predict_asks_for_the_squads_only_when_told(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """``--squads`` spends requests of the daily quota, and needs a key."""
    _coming_matches(monkeypatch)
    monkeypatch.delenv("HIGHLIGHTLY_KEY", raising=False)
    assert cli.main(["predict", "--squads"]) == 1
    assert "HIGHLIGHTLY_KEY" in caplog.text


def test_predict_without_fixtures_says_what_to_do(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The fixture list needs a free key: the message names it."""

    def missing() -> pd.DataFrame:
        raise FileNotFoundError("set FOOTBALL_DATA_ORG_KEY")

    monkeypatch.setattr(cli, "load_matches", lambda: synthetic_league(seasons=2))
    monkeypatch.setattr(cli, "load_fixtures", missing)
    assert cli.main(["predict"]) == 1
    assert "FOOTBALL_DATA_ORG_KEY" in caplog.text


def test_simulate_prints_the_season(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``seriea simulate`` shows every team's chances, and the credit for the fixtures."""
    league = synthetic_league(seasons=3)
    season = league[league["season"] == "2012-13"]
    fixtures = season[["season", "home_team", "away_team"]].assign(
        round=1, kickoff=season["date"].dt.tz_localize("UTC"), finished=False, confirmed=True
    )
    monkeypatch.setattr(cli, "load_matches", lambda: league.iloc[:-10])
    monkeypatch.setattr(cli, "load_fixtures", lambda: fixtures)

    assert cli.main(["simulate", "--simulations", "200"]) == 0

    output = capsys.readouterr().out
    assert "10 matches still to be played, 200 simulated seasons" in output
    for expected in ("title", "top 4", "relegation", "Team F", "Football-Data.org"):
        assert expected in output


def test_evaluate_simulation_prints_scores_and_calibration(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``seriea evaluate-simulation`` says how past simulations would have done."""
    monkeypatch.setattr(cli, "load_matches", lambda: synthetic_league(seasons=3))
    arguments = ["evaluate-simulation", "--from", "2012-13", "--simulations", "100"]
    assert cli.main(arguments) == 0
    output = capsys.readouterr().out
    for expected in ("past-odds", "points only", "crps", "inside_80", "observed"):
        assert expected in output


def test_tune_drift_ranks_the_values(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``seriea tune-drift`` tries every value on the seasons asked for."""
    monkeypatch.setattr(cli, "load_matches", lambda: synthetic_league(seasons=3))
    arguments = ["tune-drift", "--from", "2012-13", "--to", "2012-13", "--simulations", "50"]
    assert cli.main(arguments) == 0
    output = capsys.readouterr().out
    assert "drift" in output and "inside_80" in output


def test_import_lineups_reports_what_it_read(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """``seriea import-lineups`` hands the folder over and says how many matches it found."""
    table = pd.DataFrame(
        {"season": ["2015-16"] * 2, "home_team": ["Roma"] * 2, "away_team": "Pisa"}
    )
    folders = []

    def fake_import(folder: Path) -> pd.DataFrame:
        folders.append(folder)
        return table

    monkeypatch.setattr(cli, "import_research_lineups", fake_import)

    assert cli.main(["import-lineups", str(tmp_path)]) == 0

    assert folders == [tmp_path]
    assert "1 match" in capsys.readouterr().out


def test_evaluate_reports_impossible_seasons_cleanly(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A season with nothing to train on is a clear error message and exit code 1, not a crash."""
    monkeypatch.setattr(cli, "load_matches", lambda: synthetic_league(seasons=2))

    assert cli.main(["evaluate", "--from", "2010-11"]) == 1
    assert "No seasons before 2010-11" in caplog.text


def test_seasons_in_the_wrong_order_are_refused() -> None:
    """``--from`` after ``--to`` is a usage error (exit code 2), for every command that has them."""
    with pytest.raises(SystemExit) as stopped:
        cli.main(["tune-elo", "--from", "2014-15", "--to", "2010-11"])
    assert stopped.value.code == 2


def test_tune_recency_ranks_half_lives(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``seriea tune-recency`` ranks windows and half-lives and says where the defaults stand."""
    monkeypatch.setattr(cli, "load_matches", lambda: synthetic_league(seasons=3))

    assert cli.main(["tune-recency", "--from", "2012-13", "--to", "2012-13", "--top", "3"]) == 0

    output = capsys.readouterr().out
    assert "half_life_days" in output
    assert "The current defaults rank" in output
    combinations = len(RECENCY_GRID["seasons"]) * len(RECENCY_GRID["half_life_days"])
    assert f"of {combinations}." in output


def test_tune_elo_says_where_the_defaults_stand(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``seriea tune-elo`` still reports the rank of the current settings."""
    monkeypatch.setattr(cli, "load_matches", lambda: synthetic_league(seasons=3))
    monkeypatch.setattr(cli, "DEFAULT_GRID", {"k_factor": (15.0, 30.0)})

    assert cli.main(["tune-elo", "--from", "2012-13", "--to", "2012-13"]) == 0

    assert "The current defaults rank" in capsys.readouterr().out


def test_tune_poisson_ranks_windows_and_ridges(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``seriea tune-poisson`` ranks the Poisson settings and says where the defaults stand."""
    monkeypatch.setattr(cli, "load_matches", lambda: synthetic_league(seasons=3))
    # A tiny grid that contains the current defaults, whatever they are.
    defaults = PoissonModel()
    grid = {"window_days": (defaults.window_days,), "ridge": (1.0, defaults.ridge)}
    monkeypatch.setattr(cli, "POISSON_GRID", grid)

    assert cli.main(["tune-poisson", "--from", "2012-13", "--to", "2012-13"]) == 0

    output = capsys.readouterr().out
    assert "window_days" in output
    assert "The current defaults rank" in output


def test_tune_dixon_coles_ranks_its_settings(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``seriea tune-dixon-coles`` searches the Dixon-Coles settings, half-life included."""
    monkeypatch.setattr(cli, "load_matches", lambda: synthetic_league(seasons=3))
    defaults = DixonColesModel()
    grid = {
        "window_days": (defaults.window_days,),
        "ridge": (defaults.ridge,),
        "half_life_days": (180.0, defaults.half_life_days or float("inf")),
    }
    monkeypatch.setattr(cli, "DIXON_COLES_GRID", grid)

    assert cli.main(["tune-dixon-coles", "--from", "2012-13", "--to", "2012-13"]) == 0

    output = capsys.readouterr().out
    assert "Dixon-Coles" in output
    assert "half_life_days" in output
    assert "The current defaults rank" in output


def test_tune_xg_ranks_the_shares_and_gives_a_verdict(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``seriea tune-xg`` ranks the mixes, then judges the best against Dixon-Coles."""
    monkeypatch.setattr(cli, "load_matches", lambda: synthetic_league(seasons=3))
    defaults = ExpectedGoalsModel()
    grid = {
        "share": (0.0, defaults.share),
        "half_life_days": (defaults.half_life_days or float("inf"),),
        "ridge": (defaults.ridge,),
    }
    monkeypatch.setattr(cli, "EXPECTED_GOALS_GRID", grid)

    assert cli.main(["tune-xg", "--from", "2012-13", "--to", "2012-13"]) == 0

    output = capsys.readouterr().out
    assert "share" in output
    assert "The current defaults rank" in output
    # Without chances in the league the mix is the goals themselves: no gain to keep.
    assert "Verdict: " in output


def test_tune_xg_forward_shows_the_choices_and_a_verdict(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``seriea tune-xg-forward`` chooses the settings before each season and judges the result."""
    monkeypatch.setattr(cli, "load_matches", lambda: synthetic_league(seasons=5))
    defaults = ExpectedGoalsModel()
    grid = {
        "share": (defaults.share,),
        "half_life_days": (defaults.half_life_days,),
        "ridge": (1.0, defaults.ridge),
    }
    monkeypatch.setattr(cli, "XG_FORWARD_GRID", grid)

    assert cli.main(["tune-xg-forward", "--from", "2011-12"]) == 0

    output = capsys.readouterr().out
    assert "2014-15" in output  # the only season with three before it to choose on
    assert "Verdict: " in output


def test_select_context_reports_every_group(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``seriea select-context`` adds the context to the table and judges each group."""
    monkeypatch.setattr(cli, "load_matches", lambda: synthetic_league(seasons=3))
    monkeypatch.setattr(cli, "CONTEXT_GROUPS", {"rest": ("rest",)})
    monkeypatch.setattr(travel, "STADIUMS", synthetic_stadiums())
    no_weather = pd.DataFrame(columns=["match_id", "temperature_max", "precipitation", "wind_max"])
    monkeypatch.setattr(cli, "load_weather", lambda: no_weather)
    no_cups = pd.DataFrame(columns=["date", "competition", "home_team", "away_team"])
    monkeypatch.setattr(cli, "load_cup_matches", lambda: no_cups.astype({"date": "datetime64[ns]"}))
    no_squads = pd.DataFrame(columns=["season", "team", "squad_lost", "squad_new", "window_closes"])
    monkeypatch.setattr(
        cli, "load_squads", lambda: no_squads.astype({"window_closes": "datetime64[ns]"})
    )

    assert cli.main(["select-context", "--from", "2012-13", "--to", "2012-13"]) == 0

    output = capsys.readouterr().out
    assert "rest" in output
    assert "selected" in output


def test_tune_market_reports_every_share_and_the_verdict(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``seriea tune-market`` scores each share of the model against the market alone."""
    monkeypatch.setattr(cli, "load_matches", lambda: synthetic_league(seasons=3))
    monkeypatch.setattr(cli, "MARKET_WEIGHTS", (0.0, 1.0))

    assert cli.main(["tune-market", "--from", "2012-13", "--to", "2012-13"]) == 0

    output = capsys.readouterr().out
    assert "weight" in output
    assert "selected" in output
    assert "Verdict:" in output


# --- The feature table -------------------------------------------------------------------


@pytest.fixture
def saved_features(monkeypatch: pytest.MonkeyPatch) -> list[pd.DataFrame]:
    """The made-up league without other tables, and the features the command would save."""
    kept: list[pd.DataFrame] = []
    monkeypatch.setattr(travel, "STADIUMS", synthetic_stadiums())
    monkeypatch.setattr(cli, "load_matches", lambda: synthetic_league(seasons=2))
    monkeypatch.setattr(cli, "load_sources", Sources)
    monkeypatch.setattr(cli, "save_features", lambda matches, features: kept.append(features))
    return kept


def test_features_builds_saves_and_describes_the_table(
    saved_features: list[pd.DataFrame], capsys: pytest.CaptureFixture[str]
) -> None:
    """``seriea features`` says what each group is, how much of it is known, and what is missing."""
    assert cli.main(["features"]) == 0

    output = capsys.readouterr().out
    assert len(saved_features) == 1
    assert len(saved_features[0]) == 60
    assert f"60 matches, {saved_features[0].shape[1]} features" in output
    assert "Elo ratings" in output
    assert "days before" in output
    assert "Left out" in output
    assert "lineups" in output


def test_features_check_looks_for_features_that_look_ahead(
    saved_features: list[pd.DataFrame],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``--check`` repeats the test against look-ahead on the real table, and fails if it must."""
    assert cli.main(["features", "--check"]) == 0
    assert "no feature looks ahead" in capsys.readouterr().out

    monkeypatch.setattr(cli, "columns_looking_ahead", lambda *args: ["home_elo"])
    assert cli.main(["features", "--check"]) == 1
    assert "home_elo" in capsys.readouterr().out


def test_update_goes_on_when_a_side_source_is_down(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Weather, cups and transfers are not in the forecasts: without them the fixtures still come.

    The night before the first sealed match the weather archive refused to
    answer, and the whole update stopped before the fixtures and the line-ups.
    """

    def down(*_args: object, **_kwargs: object) -> pd.DataFrame:
        raise DownloadError("Too many requests")

    league = synthetic_league(seasons=2)
    fixtures = pd.DataFrame({"finished": [False, True]})
    lineups = league[["season", "home_team", "away_team"]].assign(season=str(Season.current()))
    monkeypatch.setattr(cli, "update_matches", lambda *_args, **_kwargs: league)
    for name in ("update_weather", "update_cup_matches", "update_squads"):
        monkeypatch.setattr(cli, name, down)
    monkeypatch.setattr(cli, "update_fixtures", lambda *_args: fixtures)
    monkeypatch.setattr(cli, "update_lineups", lambda *_args: lineups)
    monkeypatch.setenv("FOOTBALL_DATA_ORG_KEY", "made-up")
    monkeypatch.setenv("HIGHLIGHTLY_KEY", "made-up")

    assert cli.main(["update"]) == 0

    output = capsys.readouterr().out
    assert output.count("NOT UPDATED") == 3
    assert "1 matches still to be played" in output
    assert "OK: line-ups" in output
