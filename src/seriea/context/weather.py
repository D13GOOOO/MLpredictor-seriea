"""The weather at the match: rain, heat and wind.

Heavy rain, summer heat and strong wind may change how a match is played,
perhaps with fewer goals. Three covariates describe the day at the home
stadium (the data comes from :mod:`seriea.data.weather`), each on a scale of
a few units:

* ``rain``: the day's precipitation in units of 10 mm, capped at 3;
* ``heat``: how far the day's highest temperature is above 20 °C, in units
  of 10 °C (negative on cold days);
* ``wind``: the day's strongest wind in units of 30 km/h.

The weather is the same for both sides, so the two columns of each pair are
equal: a covariate that affects both teams' scoring alike shows up in the
model as an own effect plus an opponent effect.

When the weather of a match is missing (the archive lags a few days behind),
the covariates are set to mild conditions: no rain, 20 °C, no wind. A test
checks that no value is ever left empty, since the models refuse them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

WEATHER_COVARIATES: tuple[str, ...] = ("rain", "heat", "wind")


def add_weather(matches: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Add the weather covariates, two equal columns each (``home_rain``, ``away_rain``...).

    Args:
        matches: The match table, with ``match_id``.
        weather: The weather of each match, as saved by
            :func:`seriea.data.weather.update_weather`.

    Returns:
        A copy of ``matches`` with six new columns.
    """
    found = matches[["match_id"]].merge(weather, on="match_id", how="left")
    rain = found["precipitation"].fillna(0.0).to_numpy(dtype=float)
    temperature = found["temperature_max"].fillna(20.0).to_numpy(dtype=float)
    wind = found["wind_max"].fillna(0.0).to_numpy(dtype=float)
    values = {
        "rain": np.minimum(rain / 10.0, 3.0),
        "heat": (temperature - 20.0) / 10.0,
        "wind": wind / 30.0,
    }
    table = matches.copy()
    for name in WEATHER_COVARIATES:
        table[f"home_{name}"] = values[name]
        table[f"away_{name}"] = values[name]
    return table
