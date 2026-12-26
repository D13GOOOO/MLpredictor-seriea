"""The colours of the clubs, as small swatches of their shirts.

The web app marks each team with a square of its shirt's fabric: the stripes of
Inter, the two halves of Genoa, the plain violet of Fiorentina. A fan finds a
team by its colours faster than by its name. The clubs' crests would do the
same, but they are registered trademarks; colours and stripes are not drawn
from any official artwork, and simplify the real shirts a good deal.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Pattern = Literal["plain", "stripes", "halves", "cross", "band"]


@dataclass(frozen=True)
class Kit:
    """A shirt, simplified.

    Attributes:
        pattern: ``plain`` (with the second colour at the collar), vertical
            ``stripes``, two ``halves``, a ``cross`` or a ``band`` across.
        first: The main colour.
        second: The other colour.
    """

    pattern: Pattern
    first: str
    second: str


_WHITE, _BLACK, _NAVY = "#ffffff", "#15171c", "#14264a"

KITS: dict[str, Kit] = {
    "Ancona": Kit("plain", "#c8102e", _WHITE),
    "Ascoli": Kit("stripes", _BLACK, _WHITE),
    "Atalanta": Kit("stripes", "#1f6fb5", _BLACK),
    "Bari": Kit("plain", _WHITE, "#d0112b"),
    "Benevento": Kit("stripes", "#ffcf1a", "#c8102e"),
    "Bologna": Kit("stripes", "#a51d2d", _NAVY),
    "Brescia": Kit("plain", "#1f5fae", _WHITE),
    "Cagliari": Kit("halves", "#a8142f", "#12284f"),
    "Carpi": Kit("halves", _WHITE, "#c8102e"),
    "Catania": Kit("stripes", "#c8102e", "#5fb2e5"),
    "Cesena": Kit("plain", _WHITE, _BLACK),
    "Chievo": Kit("plain", "#ffd21f", "#1b4a9c"),
    "Como": Kit("plain", "#1a4fa3", _WHITE),
    "Cremonese": Kit("stripes", "#c5122e", "#a4abb3"),
    "Crotone": Kit("stripes", "#c5122e", "#1b3f94"),
    "Empoli": Kit("plain", "#0f5fb0", _WHITE),
    "Fiorentina": Kit("plain", "#5b2d91", _WHITE),
    "Foggia": Kit("stripes", "#d0112b", _BLACK),
    "Frosinone": Kit("plain", "#ffd91a", "#1b4a9c"),
    "Genoa": Kit("halves", "#c01530", "#0f2347"),
    "Inter": Kit("stripes", "#0a5cad", "#0c0f16"),
    "Juventus": Kit("stripes", _WHITE, _BLACK),
    "Lazio": Kit("plain", "#8ccbee", _WHITE),
    "Lecce": Kit("stripes", "#ffd21f", "#d0112b"),
    "Livorno": Kit("plain", "#7c1c38", _WHITE),
    "Messina": Kit("plain", _WHITE, "#e0a800"),
    "Milan": Kit("stripes", "#d0112b", _BLACK),
    "Modena": Kit("plain", "#ffce1a", "#173f8a"),
    "Monza": Kit("plain", "#d9142f", _WHITE),
    "Napoli": Kit("plain", "#1c9bdc", _WHITE),
    "Novara": Kit("plain", "#3d9fdb", _WHITE),
    "Padova": Kit("plain", _WHITE, "#c8102e"),
    "Palermo": Kit("plain", "#f2a7c3", _BLACK),
    "Parma": Kit("cross", _WHITE, _BLACK),
    "Perugia": Kit("plain", "#cc1430", _WHITE),
    "Pescara": Kit("stripes", _WHITE, "#4aa8de"),
    "Piacenza": Kit("plain", "#d2152f", _WHITE),
    "Pisa": Kit("stripes", _BLACK, "#1c5fb0"),
    "Reggiana": Kit("plain", "#80192f", _WHITE),
    "Reggina": Kit("plain", "#7a1a36", _WHITE),
    "Roma": Kit("plain", "#8c1d2f", "#f3b229"),
    "Salernitana": Kit("plain", "#731a30", _WHITE),
    "Sampdoria": Kit("band", "#1a5dab", _WHITE),
    "Sassuolo": Kit("stripes", "#12a150", _BLACK),
    "Siena": Kit("stripes", _BLACK, _WHITE),
    "Spal": Kit("stripes", "#6db8e6", _WHITE),
    "Spezia": Kit("plain", _WHITE, _BLACK),
    "Torino": Kit("plain", "#8a1f33", _WHITE),
    "Treviso": Kit("plain", "#4aa8de", _WHITE),
    "Udinese": Kit("stripes", _BLACK, _WHITE),
    "Venezia": Kit("plain", "#17191d", "#f0791f"),
    "Verona": Kit("plain", "#16356f", "#ffd21f"),
    "Vicenza": Kit("stripes", _WHITE, "#d0112b"),
}
"""The colours of every club of :data:`seriea.teams.CANONICAL_TEAMS`."""

_UNKNOWN = Kit("plain", "#8b98ab", _WHITE)


def swatch(team: str) -> str:
    """The swatch of a team, as a small HTML element that ``style.css`` paints.

    It says nothing to screen readers, since the name is always written near
    it. A team without a kit gets a grey one. (A drawing in SVG would be more
    natural, but Streamlit removes those from the pages, for safety.)
    """
    kit = KITS.get(team, _UNKNOWN)
    return (
        f'<i class="kit {kit.pattern}" style="--first:{kit.first};--second:{kit.second}" '
        'aria-hidden="true"></i>'
    )
