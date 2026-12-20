"""How far the away side travelled: the distance between the two stadiums.

A long trip (Lecce to Udine is about 900 km) may tire the away side, while a
derby, with both teams in the same stadium, involves no travel at all. The
feature is the straight-line distance between the two home stadiums, in
units of 500 km; the home side travels nothing.

**Where the stadiums come from.** The coordinates of each team's home
stadium were taken from Wikidata (public domain, CC0) on 20 December 2026:
the stadium is the club's "home venue" (property P115) and the coordinates
are the stadium's (P625). They are kept here rather than downloaded each
time, since they are a few dozen stable facts. A club that moved to another
stadium in the same city, as Juventus did, travels essentially the same
distances either way. A team new to Serie A needs a line in
:data:`STADIUMS` before its matches can be given this feature (a test checks
that every team of the table has one).

The distance between two stadiums is known long before kick-off, so the
feature looks ahead at nothing.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import pandas as pd

EARTH_RADIUS_KM = 6371.0
TRAVEL_UNIT_KM = 500.0
"""The distance that counts as one unit of the feature."""


class Stadium(NamedTuple):
    """A team's home stadium: its Wikidata item for the club, its name and its position."""

    club_wikidata_id: str
    name: str
    latitude: float
    longitude: float


STADIUMS: dict[str, Stadium] = {
    "Ancona": Stadium("Q289029", "stadio del Conero", 43.5643, 13.5261),
    "Ascoli": Stadium("Q6630", "Stadio Cino e Lillo Del Duca", 42.8611, 13.5942),
    "Atalanta": Stadium("Q1886", "stadio di Bergamo", 45.7089, 9.6808),
    "Bari": Stadium("Q6641", "stadio San Nicola", 41.0847, 16.8401),
    "Benevento": Stadium("Q652516", "Stadio Ciro Vigorito", 41.1164, 14.7811),
    "Bologna": Stadium("Q1893", "stadio Renato Dall'Ara", 44.4922, 11.3098),
    "Brescia": Stadium("Q6651", "Stadio Mario Rigamonti", 45.5706, 10.2369),
    "Cagliari": Stadium("Q1900", "Unipol Domus", 39.1997, 9.1374),
    "Carpi": Stadium("Q610621", "stadio Alberto Braglia", 44.6536, 10.9233),
    "Catania": Stadium("Q2018", "stadio Angelo Massimino", 37.5158, 15.0714),
    "Cesena": Stadium("Q6664", "Stadio Dino Manuzzi", 44.1406, 12.2619),
    "Chievo": Stadium("Q2037", "stadio Marcantonio Bentegodi", 45.4354, 10.9686),
    "Como": Stadium("Q1120838", "stadio Giuseppe Sinigaglia", 45.8139, 9.0722),
    "Cremonese": Stadium("Q759482", "stadio Giovanni Zini", 45.1403, 10.0347),
    "Crotone": Stadium("Q6690", "stadio Ezio Scida", 39.0792, 17.1167),
    "Empoli": Stadium("Q6703", "Stadio Carlo Castellani", 43.7264, 10.9550),
    "Fiorentina": Stadium("Q2052", "stadio Artemio Franchi", 43.7808, 11.2823),
    "Foggia": Stadium("Q139399", "stadio Pino Zaccheria", 41.4544, 15.5425),
    "Frosinone": Stadium("Q845043", "Stadio Benito Stirpe", 41.6343, 13.3219),
    "Genoa": Stadium("Q2074", "stadio Luigi Ferraris", 44.4164, 8.9524),
    "Inter": Stadium("Q631", "stadio Giuseppe Meazza", 45.4781, 9.1239),
    "Juventus": Stadium("Q1422", "Juventus Stadium", 45.1096, 7.6412),
    "Lazio": Stadium("Q2609", "Stadio Olimpico", 41.9339, 12.4547),
    "Lecce": Stadium("Q13391", "stadio Via del Mare", 40.3653, 18.2089),
    "Livorno": Stadium("Q6767", "Stadio Armando Picchi", 43.5267, 10.3142),
    "Messina": Stadium("Q29390", "stadio San Filippo-Franco Scoglio", 38.1614, 15.5208),
    "Milan": Stadium("Q1543", "stadio Giuseppe Meazza", 45.4781, 9.1239),
    "Modena": Stadium("Q8408", "stadio Alberto Braglia", 44.6536, 10.9233),
    "Monza": Stadium("Q289482", "stadio Brianteo", 45.5828, 9.3081),
    "Napoli": Stadium("Q2641", "Stadio Diego Armando Maradona", 40.8280, 14.1930),
    "Novara": Stadium("Q8416", "stadio Silvio Piola", 45.4358, 8.5958),
    "Padova": Stadium("Q8428", "stadio Euganeo", 45.4322, 11.8583),
    "Palermo": Stadium("Q2674", "stadio Renzo Barbera", 38.1528, 13.3423),
    "Parma": Stadium("Q2693", "stadio Ennio Tardini", 44.7949, 10.3384),
    "Perugia": Stadium("Q16344", "stadio Renato Curi", 43.1061, 12.3572),
    "Pescara": Stadium("Q2710", "stadio Adriatico-Giovanni Cornacchia", 42.4553, 14.2294),
    "Piacenza": Stadium("Q459794", "stadio Leonardo Garilli", 45.0297, 9.6897),
    "Pisa": Stadium("Q289613", "stadio Arena Garibaldi-Romeo Anconetani", 43.7253, 10.4000),
    "Reggiana": Stadium("Q289707", "Mapei Stadium - Città del Tricolore", 44.7147, 10.6497),
    "Reggina": Stadium("Q8476", "stadio Oreste Granillo", 38.0928, 15.6353),
    "Roma": Stadium("Q2739", "Stadio Olimpico", 41.9339, 12.4547),
    "Salernitana": Stadium("Q847587", "stadio Arechi", 40.6450, 14.8239),
    "Sampdoria": Stadium("Q1457", "stadio Luigi Ferraris", 44.4164, 8.9524),
    "Sassuolo": Stadium("Q8603", "Mapei Stadium - Città del Tricolore", 44.7147, 10.6497),
    "Siena": Stadium("Q2756", "Stadio Artemio Franchi", 43.3217, 11.3261),
    "Spal": Stadium("Q13385", "Stadio Paolo Mazza", 44.8397, 11.6075),
    "Spezia": Stadium("Q8615", "stadio Alberto Picco", 44.1022, 9.8086),
    "Torino": Stadium("Q2768", "Stadio Olimpico Grande Torino", 45.0417, 7.6500),
    "Treviso": Stadium("Q611222", "stadio Omobono Tenni", 45.6700, 12.2558),
    "Udinese": Stadium("Q2798", "stadio Friuli", 46.0816, 13.2001),
    "Venezia": Stadium("Q501245", "stadio Pier Luigi Penzo", 45.4278, 12.3637),
    "Verona": Stadium("Q8639", "stadio Marcantonio Bentegodi", 45.4354, 10.9686),
    "Vicenza": Stadium("Q8643", "stadio Romeo Menti", 45.5442, 11.5556),
}
"""The home stadium of every team that has played in Serie A since 1993-94."""


def distance_km(team: str, other: str) -> float:
    """The straight-line distance between two teams' stadiums, in kilometres.

    It uses the haversine formula, which gives the distance along the
    Earth's surface between two points given by latitude and longitude.

    Raises:
        KeyError: If a team has no stadium in :data:`STADIUMS`.
    """
    first, second = STADIUMS[team], STADIUMS[other]
    lat1, lat2 = math.radians(first.latitude), math.radians(second.latitude)
    dlat = lat2 - lat1
    dlon = math.radians(second.longitude - first.longitude)
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def add_travel(matches: pd.DataFrame) -> pd.DataFrame:
    """Add ``home_travel`` (always 0) and ``away_travel``, in units of 500 km.

    Args:
        matches: The match table, with ``home_team`` and ``away_team``.

    Returns:
        A copy of ``matches`` with the two columns.
    """
    table = matches.copy()
    table["home_travel"] = 0.0
    table["away_travel"] = [
        distance_km(home, away) / TRAVEL_UNIT_KM
        for home, away in zip(table["home_team"], table["away_team"], strict=True)
    ]
    return table
