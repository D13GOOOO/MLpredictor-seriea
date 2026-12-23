"""Tests for the record of the forecasts made (``seriea.record``)."""

from pathlib import Path

import pandas as pd
import pytest

from seriea.record import RECORD_COLUMNS, RecordError, load_record, record_forecasts, record_path

MORNING = pd.Timestamp("2027-01-02 09:00", tz="UTC")


def _forecast(kickoffs: list[str], p_home: float = 0.5) -> pd.DataFrame:
    """A round with one match per kick-off, as ``forecast_round`` returns it."""
    count = len(kickoffs)
    return pd.DataFrame(
        {
            "season": "2026-27",
            "round": 17,
            "kickoff": pd.to_datetime(kickoffs, utc=True),
            "confirmed": True,
            "finished": False,
            "home_team": [f"Home {number}" for number in range(count)],
            "away_team": [f"Away {number}" for number in range(count)],
            "p_home": p_home,
            "p_draw": 0.25,
            "p_away": 0.75 - p_home,
            "bookmakers_home": float("nan"),
            "bookmakers_draw": float("nan"),
            "bookmakers_away": float("nan"),
            "home_missing": 0.1,
            "away_missing": float("nan"),
            "squads": "last match",
        }
    )


def test_what_is_recorded_reads_back_the_same(tmp_path: Path) -> None:
    """Numbers to the last digit, moments with their time zone, empty values still empty."""
    forecast = _forecast(["2027-01-02 11:30", "2027-01-02 14:00"], p_home=1 / 3)

    assert record_forecasts(forecast, MORNING, data_dir=tmp_path) == 2

    record = load_record(tmp_path)
    assert list(record.columns) == list(RECORD_COLUMNS)
    assert (record["made_at"] == MORNING).all()
    assert record["p_home"].tolist() == [1 / 3, 1 / 3]
    assert (record["kickoff"] == forecast["kickoff"]).all()
    assert record["bookmakers_home"].isna().all()


def test_a_forecast_made_after_kick_off_is_not_recorded(tmp_path: Path) -> None:
    """The record is worth something only if every line was written before the match."""
    forecast = _forecast(["2027-01-02 09:00", "2027-01-02 09:01"])
    assert record_forecasts(forecast, MORNING, data_dir=tmp_path) == 1
    assert load_record(tmp_path)["home_team"].tolist() == ["Home 1"]


def test_older_forecasts_are_never_changed(tmp_path: Path) -> None:
    """A new forecast of the same match is one more line: both stay, each with its time."""
    kickoffs = ["2027-01-02 14:00"]
    record_forecasts(_forecast(kickoffs, 0.5), MORNING, data_dir=tmp_path)
    before = record_path(tmp_path).read_bytes()

    later = MORNING + pd.Timedelta(hours=4)
    record_forecasts(_forecast(kickoffs, 0.6), later, data_dir=tmp_path)

    assert record_path(tmp_path).read_bytes().startswith(before)
    assert load_record(tmp_path)["p_home"].tolist() == [0.5, 0.6]


def test_a_moment_without_a_time_zone_is_refused(tmp_path: Path) -> None:
    """It could be an hour off, enough to turn an "after" into a "before"."""
    with pytest.raises(ValueError, match="time zone"):
        record_forecasts(
            _forecast(["2027-01-02 14:00"]), pd.Timestamp("2027-01-02 09:00"), data_dir=tmp_path
        )


def test_an_unreadable_record_is_not_overwritten(tmp_path: Path) -> None:
    """If somebody edited the file and broke it, better stop than lose what it holds."""
    path = record_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("something,else\n1,2\n", encoding="utf-8")
    with pytest.raises(RecordError, match="columns"):
        record_forecasts(_forecast(["2027-01-02 14:00"]), MORNING, data_dir=tmp_path)
    assert path.read_text(encoding="utf-8") == "something,else\n1,2\n"


def test_a_record_open_in_another_program_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On Windows a file open in Excel cannot be replaced: say so, and lose nothing."""

    def locked(path: Path, content: bytes) -> None:
        raise PermissionError("in use")

    monkeypatch.setattr("seriea.record.write_bytes_atomic", locked)
    with pytest.raises(RecordError, match="NOT recorded"):
        record_forecasts(_forecast(["2027-01-02 14:00"]), MORNING, data_dir=tmp_path)


def test_no_record_yet_is_an_empty_one(tmp_path: Path) -> None:
    """Before the first forecast there is nothing to read, which is not an error."""
    assert load_record(tmp_path).empty
