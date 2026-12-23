"""The official list of team names used throughout the project.

Different data sources often spell the same club in different ways: "Inter"
or "Internazionale", "Verona" or "Hellas Verona", "Milan" or "AC Milan". If we
mixed them, a single club would look like two different teams and its matches
would be split in two. So every name that enters the project is translated
into one *canonical* spelling, the one football-data.co.uk uses.

The translation is deliberately strict: a name that is not recognised raises an
error instead of being guessed. A typo, or a new spelling coming from a new
source, should be noticed and fixed by a person, not quietly turned into a
"new team". When that happens, the error message says exactly what to do:

* if the name belongs to a club playing in Serie A for the first time (a newly
  promoted side), add it to ``CANONICAL_TEAMS``;
* if it is just another way of writing a club we already know, add it to
  ``ALIASES``, pointing to the canonical name.
"""

from __future__ import annotations

from collections.abc import Iterable

CANONICAL_TEAMS: frozenset[str] = frozenset(
    {
        "Ancona", "Ascoli", "Atalanta", "Bari", "Benevento", "Bologna", "Brescia",
        "Cagliari", "Carpi", "Catania", "Cesena", "Chievo", "Como", "Cremonese",
        "Crotone", "Empoli", "Fiorentina", "Foggia", "Frosinone", "Genoa", "Inter",
        "Juventus", "Lazio", "Lecce", "Livorno", "Messina", "Milan", "Modena",
        "Monza", "Napoli", "Novara", "Padova", "Palermo", "Parma", "Perugia",
        "Pescara", "Piacenza", "Pisa", "Reggiana", "Reggina", "Roma", "Salernitana",
        "Sampdoria", "Sassuolo", "Siena", "Spal", "Spezia", "Torino", "Treviso",
        "Udinese", "Venezia", "Verona", "Vicenza",
    }
)  # fmt: skip
"""Every club that has played in Serie A since 1993-94, as football-data.co.uk names it.

(The ``fmt: skip`` marker tells the code formatter to leave this compact layout
alone instead of putting one name per line.)
"""

ALIASES: dict[str, str] = {
    # Alternative spelling -> canonical name.
    # Understat uses the clubs' full or official names:
    "AC Milan": "Milan",
    "Parma Calcio 1913": "Parma",  # the club's name after its 2015 refoundation
    "SPAL 2013": "Spal",
    # Wikipedia's articles on the European cups and the Coppa Italia:
    "Inter Milan": "Inter",
    "Internazionale": "Inter",
    "Hellas Verona": "Verona",
    "SPAL": "Spal",
    # football-data.org's fixture list:
    "Bologna FC 1909": "Bologna",
    "FC Internazionale Milano": "Inter",
    "SS Lazio": "Lazio",
    "US Sassuolo Calcio": "Sassuolo",
    # Highlightly's line-ups:
    "AS Roma": "Roma",
    # transfermarkt-datasets, the past line-ups (docs/players.md):
    "AC Carpi": "Carpi",
    "AC Monza": "Monza",
    "ACF Fiorentina": "Fiorentina",
    "Associazione Sportiva Roma": "Roma",
    "Atalanta BC": "Atalanta",
    "Benevento Calcio": "Benevento",
    "Bologna Football Club 1909": "Bologna",
    "Brescia Calcio": "Brescia",
    "Cagliari Calcio": "Cagliari",
    "Catania FC": "Catania",
    "Cesena FC": "Cesena",
    "Chievo Verona": "Chievo",
    "Como 1907": "Como",
    "Delfino Pescara 1936": "Pescara",
    "FC Crotone": "Crotone",
    "FC Empoli": "Empoli",
    "Frosinone Calcio": "Frosinone",
    "Genoa CFC": "Genoa",
    "Juventus FC": "Juventus",
    "Palermo FC": "Palermo",
    "Pisa Sporting Club": "Pisa",
    "SSC Napoli": "Napoli",
    "Siena FC": "Siena",
    "Società Sportiva Lazio S.p.A.": "Lazio",
    "Spezia Calcio": "Spezia",
    "Torino FC": "Torino",
    "UC Sampdoria": "Sampdoria",
    "US Cremonese": "Cremonese",
    "US Lecce": "Lecce",
    "US Livorno 1915": "Livorno",
    "US Salernitana 1919": "Salernitana",
    "US Sassuolo": "Sassuolo",
    "Udinese Calcio": "Udinese",
    "Venezia FC": "Venezia",
}
"""Other spellings of known clubs, each mapped to its canonical name."""


class UnknownTeamError(ValueError):
    """Raised when one or more team names are neither canonical nor known aliases."""

    def __init__(self, names: list[str]) -> None:
        self.names = names
        super().__init__(
            f"Unknown team name(s) {names}. If a name belongs to a new club, add it to "
            "CANONICAL_TEAMS in src/seriea/teams.py; if it is another spelling of a known "
            "club, add it to ALIASES."
        )


def _lookup(name: str) -> str | None:
    """Return the canonical spelling of ``name``, or ``None`` if it is not recognised.

    Leading and trailing spaces are removed first. The name is then looked up
    among the canonical names and, failing that, among the aliases.
    """
    cleaned = name.strip()
    if cleaned in CANONICAL_TEAMS:
        return cleaned
    return ALIASES.get(cleaned)


def find_team(name: str) -> str | None:
    """The canonical spelling of ``name``, or ``None`` if it is not a known club.

    For sources that mix the clubs of the project with others (a Serie A
    club's article lists its European opponents too), where an unknown name
    is not an error.
    """
    return _lookup(name)


def canonical_team(name: str) -> str:
    """Return the canonical spelling of a single team name.

    Example: ``canonical_team(" Inter ")`` returns ``"Inter"``.

    Raises:
        UnknownTeamError: If the name is not recognised. The message explains
            how to teach the project the new name.
    """
    canonical = _lookup(name)
    if canonical is None:
        raise UnknownTeamError([name])
    return canonical


def canonical_teams(names: Iterable[str]) -> list[str]:
    """Return the canonical spelling of every name in ``names``, in the same order.

    The difference from calling :func:`canonical_team` on each name is in the
    error: here *all* unrecognised names are collected and reported together.
    When a new data source arrives with a dozen unfamiliar spellings, you see
    the full list at once instead of discovering them one run at a time.

    Raises:
        UnknownTeamError: Listing every unrecognised name (each one once).
    """
    names = list(names)
    found = [_lookup(name) for name in names]
    unknown = sorted({name for name, canonical in zip(names, found, strict=True) if not canonical})
    if unknown:
        raise UnknownTeamError(unknown)
    return [canonical for canonical in found if canonical is not None]
