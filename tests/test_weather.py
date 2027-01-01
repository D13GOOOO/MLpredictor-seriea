"""Tests for the weather data (``seriea.data.weather``) and its context feature.

No test touches the internet: a fake session answers with prepared JSON in
the format of Open-Meteo's archive, and records which addresses were asked.
"""

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from seriea.context.weather import WEATHER_COVARIATES, add_weather
from seriea.data.football_data import DataFormatError
from seriea.data.http import HttpClient
from seriea.data.weather import ARCHIVE_URL, fetch_weather, update_weather
from tests.helpers import FakeResponse, FakeSession


def _archive_answer(
    days: list[str], tmax: list[float], rain: list[float], wind: list[float]
) -> FakeResponse:
    """An answer of Open-Meteo's archive with daily values for ``days``."""
    body = {
        "daily": {
            "time": days,
            "temperature_2m_max": tmax,
            "precipitation_sum": rain,
            "wind_speed_10m_max": wind,
        }
    }
    return FakeResponse(200, json.dumps(body).encode())


def _client(session: FakeSession) -> HttpClient:
    return HttpClient(session=session, min_interval=0.0)  # type: ignore[arg-type]


def test_fetch_weather_reads_the_daily_values() -> None:
    """The archive's daily series become a table with one row per day."""
    session = FakeSession(
        {
            f"{ARCHIVE_URL}*": _archive_answer(
                ["2020-09-20", "2020-09-21"], [25.0, 18.5], [0.0, 12.0], [10.0, 30.0]
            )
        }
    )

    weather = fetch_weather(41.9, 12.5, date(2020, 9, 20), date(2020, 9, 21), _client(session))

    assert list(weather.columns) == ["date", "temperature_max", "precipitation", "wind_max"]
    assert weather["precipitation"].tolist() == [0.0, 12.0]
    assert "latitude=41.9" in session.requested[0]
    assert "start_date=2020-09-20" in session.requested[0]


def test_an_unexpected_answer_is_refused() -> None:
    """An answer without the daily series stops the download with a clear error."""
    session = FakeSession({f"{ARCHIVE_URL}*": FakeResponse(200, b'{"error": true}')})

    with pytest.raises(DataFormatError, match="Open-Meteo"):
        fetch_weather(41.9, 12.5, date(2020, 9, 20), date(2020, 9, 21), _client(session))


def test_update_weather_asks_once_per_stadium(tmp_path: object) -> None:
    """Roma and Lazio share a stadium: one request covers both; one row per match comes back."""
    matches = pd.DataFrame(
        {
            "match_id": ["m1", "m2", "m3"],
            "date": pd.to_datetime(["2020-09-20", "2020-09-21", "2020-09-21"]),
            "home_team": ["Roma", "Lazio", "Milan"],
            "away_team": ["Lazio", "Milan", "Roma"],
        }
    )
    answer = _archive_answer(["2020-09-20", "2020-09-21"], [25.0, 18.5], [0.0, 12.0], [10.0, 30.0])
    session = FakeSession({f"{ARCHIVE_URL}*": answer})

    weather = update_weather(matches, data_dir=tmp_path, client=_client(session))  # type: ignore[arg-type]

    assert len(session.requested) == 2  # the Olimpico and San Siro
    assert weather["match_id"].tolist() == ["m1", "m2", "m3"]
    assert weather["precipitation"].tolist() == [0.0, 12.0, 12.0]


def test_weather_features_are_the_same_for_both_sides() -> None:
    """Rain, heat and wind describe the match, not one side; missing weather counts as mild."""
    matches = pd.DataFrame({"match_id": ["m1", "m2"]})
    weather = pd.DataFrame(
        {"match_id": ["m1"], "temperature_max": [30.0], "precipitation": [15.0], "wind_max": [45.0]}
    )

    table = add_weather(matches, weather)

    assert table.loc[0, "home_rain"] == pytest.approx(1.5)
    assert table.loc[0, "home_heat"] == pytest.approx(1.0)  # 10 degrees above 20
    assert table.loc[0, "home_wind"] == pytest.approx(1.5)
    for name in WEATHER_COVARIATES:
        assert table[f"home_{name}"].equals(table[f"away_{name}"])
        assert table.loc[1, f"home_{name}"] == 0.0
    assert not np.isnan(table[[f"home_{name}" for name in WEATHER_COVARIATES]].to_numpy()).any()


def test_update_weather_works_on_arrow_backed_tables(tmp_path: object) -> None:
    """The saved match table stores text as Arrow strings; grouping by stadium must still work.

    A regression test: the first version built (latitude, longitude) pairs with
    ``map``, which on Arrow-backed columns produced a type that could not be
    grouped, and failed on the real table while passing on plain test tables.
    """
    matches = pd.DataFrame(
        {
            "match_id": pd.Series(["m1", "m2"], dtype="string[pyarrow]"),
            "date": pd.to_datetime(["2020-09-20", "2020-09-21"]),
            "home_team": pd.Series(["Roma", "Milan"], dtype="string[pyarrow]"),
            "away_team": pd.Series(["Milan", "Roma"], dtype="string[pyarrow]"),
        }
    )
    answer = _archive_answer(["2020-09-20", "2020-09-21"], [25.0, 18.5], [0.0, 12.0], [10.0, 30.0])
    session = FakeSession({f"{ARCHIVE_URL}*": answer})

    weather = update_weather(matches, data_dir=tmp_path, client=_client(session))  # type: ignore[arg-type]

    assert weather["match_id"].tolist() == ["m1", "m2"]


def _two_matches() -> pd.DataFrame:
    """One match at the Olimpico and, a month later, one at San Siro."""
    return pd.DataFrame(
        {
            "match_id": ["m1", "m2"],
            "date": pd.to_datetime(["2020-09-20", "2020-10-20"]),
            "home_team": ["Roma", "Milan"],
            "away_team": ["Milan", "Roma"],
        }
    )


def test_the_weather_already_known_is_not_asked_again(tmp_path: Path) -> None:
    """Only the new matches: asking for thirty years each time made the archive refuse."""
    matches = _two_matches()
    first = FakeSession({f"{ARCHIVE_URL}*": _archive_answer(["2020-09-20"], [25.0], [1.0], [9.0])})
    update_weather(matches.iloc[:1], data_dir=tmp_path, client=_client(first))

    second = FakeSession({f"{ARCHIVE_URL}*": _archive_answer(["2020-10-20"], [15.0], [2.0], [8.0])})
    weather = update_weather(matches, data_dir=tmp_path, client=_client(second))

    assert len(second.requested) == 1
    assert "start_date=2020-10-20" in second.requested[0]
    assert weather["match_id"].tolist() == ["m1", "m2"]
    assert weather["temperature_max"].tolist() == [25.0, 15.0]

    third = FakeSession({})
    again = update_weather(matches, data_dir=tmp_path, client=_client(third))
    assert third.requested == []
    pd.testing.assert_frame_equal(again, weather)


def test_a_value_the_archive_did_not_have_yet_is_asked_again(tmp_path: Path) -> None:
    """The last few days arrive late: an empty value is not one already known."""
    matches = _two_matches().iloc[:1]
    nothing = float("nan")
    early = _archive_answer(["2020-09-20"], [nothing], [nothing], [nothing])
    update_weather(
        matches, data_dir=tmp_path, client=_client(FakeSession({f"{ARCHIVE_URL}*": early}))
    )

    late = FakeSession({f"{ARCHIVE_URL}*": _archive_answer(["2020-09-20"], [25.0], [1.0], [9.0])})
    weather = update_weather(matches, data_dir=tmp_path, client=_client(late))
    assert weather["temperature_max"].tolist() == [25.0]


def test_a_refresh_asks_for_everything(tmp_path: Path) -> None:
    """``seriea update --refresh`` does not trust what is saved."""
    matches = _two_matches().iloc[:1]
    for _ in range(2):
        answer = _archive_answer(["2020-09-20"], [25.0], [1.0], [9.0])
        session = FakeSession({f"{ARCHIVE_URL}*": answer})
        update_weather(matches, data_dir=tmp_path, client=_client(session), refresh=True)
        assert len(session.requested) == 1
