"""The weather at each match, from the archive of Open-Meteo.

`Open-Meteo <https://open-meteo.com/>`_ publishes historical weather for any
point on Earth, rebuilt from weather models and observations, free for
non-commercial use under the Creative Commons Attribution 4.0 licence. For
each match we want the weather at the home team's stadium on the day: the
highest temperature, the total rain and the strongest wind.

**One request per stadium, for the new matches only.** The archive answers for
one place and a range of dates at a time, so the module asks once per stadium
for every day from the first to the last home match whose weather is not saved
yet, and keeps only the match days. Long ranges weigh as much as many requests,
and a free service rightly refuses whoever asks for thirty years at every
update. Teams that share a stadium (Inter and Milan, Roma and Lazio...) share the request. The
answer is a few hundred kilobytes per stadium, well within the size limit of
the HTTP client, which also spaces the requests out politely.

**What was known before kick-off.** The archive holds the weather that
actually happened, while before a match only a forecast was available. For
the next day or two, forecasts of temperature, rain and wind are good, so the
difference is small; it is noted here as the one approximation of this
feature. Forecasting future matches will use Open-Meteo's forecast service
instead.

The weather is saved as ``data/processed/weather.parquet``, one row per
match, and read back with :func:`load_weather`.
"""

from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd

from seriea import config
from seriea.context.travel import STADIUMS
from seriea.data.football_data import DataFormatError
from seriea.data.http import HttpClient
from seriea.data.storage import write_parquet_atomic

log = logging.getLogger(__name__)

HOST = "archive-api.open-meteo.com"
ARCHIVE_URL = f"https://{HOST}/v1/archive"

DAILY_VARIABLES: dict[str, str] = {
    "temperature_2m_max": "temperature_max",
    "precipitation_sum": "precipitation",
    "wind_speed_10m_max": "wind_max",
}
"""Open-Meteo's name of each daily value we ask for, and the name we give it:
the day's highest temperature (°C), total precipitation (mm) and strongest
wind (km/h)."""

WEATHER_FILE_NAME = "weather.parquet"


def weather_path(data_dir: Path = config.DATA_DIR) -> Path:
    """Where the weather of every match is saved."""
    return config.processed_dir(data_dir) / WEATHER_FILE_NAME


def fetch_weather(
    latitude: float, longitude: float, first: date, last: date, client: HttpClient
) -> pd.DataFrame:
    """Download the daily weather at one place, for every day from ``first`` to ``last``.

    Returns:
        One row per day, with the columns ``date`` and those of
        :data:`DAILY_VARIABLES`.

    Raises:
        DownloadError: If the archive cannot be reached.
        DataFormatError: If its answer is not the expected JSON.
    """
    query = urlencode(
        {
            "latitude": latitude,
            "longitude": longitude,
            "start_date": first.isoformat(),
            "end_date": last.isoformat(),
            "daily": ",".join(DAILY_VARIABLES),
            "timezone": "Europe/Rome",
        }
    )
    content = client.get_bytes(f"{ARCHIVE_URL}?{query}")
    try:
        daily = json.loads(content)["daily"]
        table = pd.DataFrame({"date": pd.to_datetime(daily["time"])})
        for source, name in DAILY_VARIABLES.items():
            table[name] = pd.to_numeric(pd.Series(daily[source], dtype="float64"))
    except (ValueError, KeyError, TypeError) as exc:
        raise DataFormatError(f"Unexpected answer from Open-Meteo's archive: {exc}") from exc
    return table


def update_weather(
    matches: pd.DataFrame,
    *,
    data_dir: Path = config.DATA_DIR,
    client: HttpClient | None = None,
    refresh: bool = False,
) -> pd.DataFrame:
    """Download the weather of the matches that lack it, save it all and return it.

    The weather of a past day does not change, so what is saved is kept. Only an
    empty value is asked again: the archive gets the last few days late.

    Args:
        matches: The match table, with ``match_id``, ``date`` and ``home_team``.
        data_dir: The root data folder (tests use a temporary folder).
        client: The HTTP client to download with (tests pass a fake one).
        refresh: Ask again for every match, whatever is saved.

    Returns:
        One row per match, in the order of ``matches``: ``match_id`` and the
        columns of :data:`DAILY_VARIABLES` (empty when the archive has no
        value yet, as for the last few days).

    Raises:
        KeyError: If a home team has no stadium in
            :data:`seriea.context.travel.STADIUMS`.
    """
    client = client or HttpClient()
    # Each match's home stadium as two plain float columns: grouping on them
    # works whatever type the table's text columns have (the saved table
    # stores them as Arrow strings).
    homes = [STADIUMS[str(team)] for team in matches["home_team"]]
    located = pd.DataFrame(
        {
            "match_id": matches["match_id"].astype(str).to_numpy(),
            "date": matches["date"].to_numpy(),
            "latitude": [stadium.latitude for stadium in homes],
            "longitude": [stadium.longitude for stadium in homes],
        }
    )
    path = weather_path(data_dir)
    parts, missing = [], located
    if path.exists() and not refresh:
        saved = load_weather(data_dir).dropna()
        saved["match_id"] = saved["match_id"].astype(str)
        parts.append(saved)
        missing = located[~located["match_id"].isin(saved["match_id"])]
    for _, games in missing.groupby(["latitude", "longitude"], sort=False):
        days = fetch_weather(
            float(games["latitude"].iloc[0]),
            float(games["longitude"].iloc[0]),
            games["date"].min().date(),
            games["date"].max().date(),
            client,
        )
        found = games[["match_id", "date"]].merge(days, on="date", how="left")
        parts.append(found.drop(columns="date"))
    weather = pd.concat(parts).set_index("match_id").loc[located["match_id"]].reset_index()
    write_parquet_atomic(weather, path)
    log.info("Saved the weather of %d matches (%d new) to %s", len(weather), len(missing), path)
    return weather


def load_weather(data_dir: Path = config.DATA_DIR) -> pd.DataFrame:
    """Read the weather saved by :func:`update_weather`.

    Raises:
        FileNotFoundError: If it has not been downloaded yet.
    """
    path = weather_path(data_dir)
    if not path.exists():
        raise FileNotFoundError(f"No weather at {path}: run `seriea update` first")
    return pd.read_parquet(path)
