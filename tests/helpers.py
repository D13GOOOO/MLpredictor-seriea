"""Sample data and fake objects shared by the tests.

Tests must be fast, repeatable and independent of the internet: a test that
fails because a website is down tells us nothing about our code. So instead of
downloading real files, the tests use:

* two tiny CSV files written by hand, one in the old and one in the new
  football-data.co.uk format, containing exactly the quirks the parser must
  handle;
* a fake HTTP session that answers with prepared responses and records which
  addresses were requested, so tests can check what the code *would* have
  downloaded;
* builders for Understat match records, Understat pages and Internet Archive
  snapshot lists, in the same format as the real ones;
* a small made-up league (:func:`synthetic_league`) for testing models, where
  we know the true strength of every team.

(Checks against the real website exist too, in ``test_network.py``.)
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from typing import Any
from urllib.parse import quote

import numpy as np
import pandas as pd
from scipy.stats import poisson

OLD_FORMAT_CSV = (
    b"Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,FTR,HTHG,HTAG,HTR,HS,AS,BbAvH,BbAvD,BbAvA,,\n"
    b"I1,27/08/05,Fiorentina,Sampdoria,2,1,H,2,0,H,15,9,2.21,2.89,3.32,,\n"
    b"I1,28/08/05,Inter,Treviso,3,0,H,1,0,H,20,5,1.20,5.50,12.00,,,,\n"
    b"\n"
)
"""A file in the style of 2005-06.

It has two-digit years in the dates, the old ``Bb...`` names for average odds,
two unnamed columns at the end of the header, a row with more (empty) cells
than the header, and a blank last line.
"""

NEW_FORMAT_CSV = (
    "Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR,HTHG,HTAG,HTR,HxG,AxG,HS,AS,"
    "AvgH,AvgD,AvgA,AvgCH,AvgCD,AvgCA\n"
    "I1,22/08/2026,17:30,Inter,Monza,4,1,H,1,1,D,1.05,1.23,13,7,1.19,6.66,13.73,1.15,7.82,17.22\n"
    "I1,23/08/2026,20:45,Juventus,Napoli,1,1,D,0,0,D,1.40,1.10,12,9,2.40,3.20,3.10,2.35,3.25,3.20\n"
).encode("utf-8-sig")
"""A file in the style of 2026-27.

Encoding with ``utf-8-sig`` adds the invisible byte-order mark that real recent
files start with. It has four-digit years, kick-off times, xG and closing odds.
"""


class FakeResponse:
    """A stand-in for :class:`requests.Response` with a fixed status and body.

    It implements only what :class:`seriea.data.http.HttpClient` uses: the
    status code, the headers, the redirect flag, reading the body in pieces and
    the ``with`` statement.

    Args:
        status: The HTTP status code, e.g. 200 (OK), 302 (redirect), 404.
        body: The content returned by the "server".
        location: For redirects, the address the client is sent to.
    """

    def __init__(self, status: int = 200, body: bytes = b"", location: str | None = None) -> None:
        self.status_code = status
        self.headers: dict[str, str] = {"Location": location} if location else {}
        self._body = body

    @property
    def is_redirect(self) -> bool:
        """True when this is a redirect, by the same rule ``requests`` uses."""
        return "Location" in self.headers and self.status_code in (301, 302, 303, 307, 308)

    def iter_content(self, chunk_size: int) -> Iterator[bytes]:
        """Yield the body in pieces of ``chunk_size`` bytes, as a real download would."""
        for start in range(0, len(self._body), chunk_size):
            yield self._body[start : start + chunk_size]

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


class FakeSession:
    """A stand-in for :class:`requests.Session` that never touches the network.

    It answers each address with the response prepared for it in
    ``responses``, or with a 404 if there is none, and remembers every address
    requested in ``requested``, in order.

    A key ending with ``*`` matches every address that starts with the rest of
    the key. That is handy for addresses with long query strings, such as the
    Internet Archive's snapshot lists. Exact keys are tried first.
    """

    def __init__(self, responses: dict[str, FakeResponse]) -> None:
        self.responses = responses
        self.requested: list[str] = []

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        self.requested.append(url)
        if url in self.responses:
            return self.responses[url]
        for key, response in self.responses.items():
            if key.endswith("*") and url.startswith(key[:-1]):
                return response
        return FakeResponse(404)


# --- Understat and the Internet Archive -----------------------------------------------

CDX = "https://web.archive.org/cdx/search/cdx"
"""Address of the Internet Archive's snapshot search (see ``seriea.data.wayback``)."""


def cdx_key(page: str) -> str:
    """A FakeSession key matching any snapshot search for exactly ``page``.

    In the real query the page is URL-encoded ("/" becomes "%2F") and followed
    by "&" and the other parameters, which is what this key reproduces.
    """
    return f"{CDX}?url={quote(page, safe='')}&*"


def cdx_response(*snapshots: tuple[str, str, int]) -> FakeResponse:
    """A snapshot-search answer listing ``(timestamp, original_url, length)`` rows."""
    rows: list[list[str]] = [["timestamp", "original", "length"]]
    rows += [[timestamp, original, str(length)] for timestamp, original, length in snapshots]
    return FakeResponse(200, json.dumps(rows).encode())


def understat_record(
    match_id: str,
    when: str,
    home: str,
    away: str,
    score: tuple[int, int] | None,
    xg: tuple[float, float] = (1.0, 1.0),
) -> dict[str, Any]:
    """One match in Understat's format; ``score=None`` means not played yet."""
    played = score is not None
    goals = {"h": str(score[0]), "a": str(score[1])} if score else {"h": None, "a": None}
    return {
        "id": match_id,
        "isResult": played,
        "h": {"id": "1", "title": home, "short_title": home[:3].upper()},
        "a": {"id": "2", "title": away, "short_title": away[:3].upper()},
        "goals": goals,
        "xG": {"h": str(xg[0]), "a": str(xg[1])} if played else {"h": None, "a": None},
        "datetime": when,
    }


def understat_page(records: list[dict[str, Any]]) -> bytes:
    """An HTML page embedding ``records`` the way Understat did.

    The JSON is escaped like on the real site: every byte that is not a plain
    ASCII letter or digit is written as ``\\xNN``.
    """
    raw = json.dumps(records).encode("utf-8")
    escaped = "".join(chr(b) if b < 128 and chr(b).isalnum() else f"\\x{b:02X}" for b in raw)
    return f"<html><script>var datesData = JSON.parse('{escaped}');</script></html>".encode()


def synthetic_league(
    first_year: int = 2010,
    seasons: int = 4,
    teams: int = 6,
    seed: int = 0,
    home_advantage: float | Sequence[float] = 0.3,
    rho: float = 0.0,
    signal: float = 0.0,
) -> pd.DataFrame:
    """Build a made-up league in the format of the match table, for testing models.

    Every team has a fixed strength, evenly spread from weak to strong, and
    each season every team plays every other twice, once at home. The goals
    of each side are drawn at random from a Poisson distribution (the usual
    model for football scores) whose average grows with the team's strength
    advantage and with playing at home. Because we know the true strengths, we
    know what a sensible model should learn: strong teams win more, and home
    sides win more than away sides.

    Bookmaker odds (``odds_avg_*``) are included too, for the result and for
    more or fewer than 2.5 goals: the exact probabilities implied by the same
    Poisson model, with a 5% margin added, so the "bookmakers" in this league
    know the truth.

    ``home_advantage`` is the boost of the home side's average goals, on the
    log scale (0.3 means about 35% more goals at home). A list gives one value
    per season, to imitate a league whose home advantage changes over time,
    as that of Serie A did.

    ``rho`` adds the Dixon-Coles dependence between low scores (see
    ``seriea.models.scores``): with a negative value, 0-0 and 1-1 become more
    common and 1-0 and 0-1 less, as in real football. With the default of 0
    the goals of the two sides are independent, and drawn exactly as before
    the option existed, so older tests keep their data.

    ``signal`` adds a piece of pre-match information to every match: each
    side gets a value drawn at random (columns ``home_signal`` and
    ``away_signal``), and its expected goals are multiplied by
    exp(signal * its value). A model that uses the columns should beat one
    that does not. With the default of 0 nothing is added and the league is
    exactly as before.

    The same ``seed`` always gives the same league, so tests are repeatable.
    """
    rng = np.random.default_rng(seed)
    names = [f"Team {chr(ord('A') + number)}" for number in range(teams)]
    strengths = np.linspace(-0.5, 0.5, teams)
    goals = np.arange(11)  # 0 to 10 goals: more than enough for the probabilities
    boosts = (
        [float(home_advantage)] * seasons
        if isinstance(home_advantage, int | float)
        else [float(value) for value in home_advantage]
    )
    if len(boosts) != seasons:
        raise ValueError(f"Need one home advantage per season: got {len(boosts)} for {seasons}")

    rows = []
    for year, boost in zip(range(first_year, first_year + seasons), boosts, strict=True):
        label = f"{year}-{(year + 1) % 100:02d}"
        pairs = [(home, away) for home in range(teams) for away in range(teams) if home != away]
        rng.shuffle(pairs)
        for number, (home, away) in enumerate(pairs):
            home_average = np.exp(boost + strengths[home] - strengths[away])
            away_average = np.exp(strengths[away] - strengths[home])
            extra: dict[str, float] = {}
            if signal:
                home_value, away_value = rng.normal(), rng.normal()
                home_average *= np.exp(signal * home_value)
                away_average *= np.exp(signal * away_value)
                extra = {"home_signal": home_value, "away_signal": away_value}
            # Exact result probabilities: the chance of every scoreline, from
            # 0-0 to 10-10, added up by who won.
            scorelines = np.outer(
                poisson.pmf(goals, home_average), poisson.pmf(goals, away_average)
            )
            if rho == 0.0:
                home_goals = int(rng.poisson(home_average))
                away_goals = int(rng.poisson(away_average))
            else:
                scorelines[0, 0] *= 1 - home_average * away_average * rho
                scorelines[0, 1] *= 1 + home_average * rho
                scorelines[1, 0] *= 1 + away_average * rho
                scorelines[1, 1] *= 1 - rho
                scorelines /= scorelines.sum()
                drawn = rng.choice(scorelines.size, p=scorelines.ravel())
                home_goals, away_goals = (int(value) for value in divmod(drawn, len(goals)))
            p_home, p_draw = np.tril(scorelines, -1).sum(), np.trace(scorelines)
            p_away = np.triu(scorelines, 1).sum()
            p_over = scorelines[np.add.outer(goals, goals) > 2.5].sum()

            rows.append(
                {
                    "match_id": f"{label}-{home}-{away}",
                    "season": label,
                    "date": pd.Timestamp(year, 8, 20) + pd.Timedelta(days=3 * number),
                    "home_team": names[home],
                    "away_team": names[away],
                    "home_goals": home_goals,
                    "away_goals": away_goals,
                    "result": _result(home_goals, away_goals),
                    "odds_avg_home": 1 / (1.05 * p_home),
                    "odds_avg_draw": 1 / (1.05 * p_draw),
                    "odds_avg_away": 1 / (1.05 * p_away),
                    "odds_avg_over_2_5": 1 / (1.05 * p_over),
                    "odds_avg_under_2_5": 1 / (1.05 * (1 - p_over)),
                    **extra,
                }
            )
    return pd.DataFrame(rows)


def _result(home_goals: int, away_goals: int) -> str:
    """The result code of a score: ``"H"``, ``"D"`` or ``"A"``."""
    if home_goals > away_goals:
        return "H"
    return "A" if away_goals > home_goals else "D"


def synthetic_stadiums(teams: int = 8) -> dict[str, Any]:
    """Made-up stadiums for the teams of :func:`synthetic_league`, a degree of latitude apart.

    The travel feature needs every team's stadium; the real table in
    ``seriea.context.travel`` only knows real clubs, so tests that compute it
    on the made-up league put these in its place with ``monkeypatch``.
    """
    from seriea.context.travel import Stadium

    return {
        f"Team {chr(ord('A') + number)}": Stadium(f"Q{number}", "Stadium", 40.0 + number, 10.0)
        for number in range(teams)
    }
