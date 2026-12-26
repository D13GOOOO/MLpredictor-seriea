"""The emblems of the clubs, drawn for this project.

The web app marks each team with an emblem, which a fan finds faster than a
name. The clubs' own crests are registered trademarks, so they are neither
copied nor traced here. These emblems start instead from what belongs to
everybody: the colours of the shirts and the old symbols of the clubs and of
their cities. The wolf of Rome, the lily of Florence, the griffin of Genoa, the
ladder of the lords of Verona, the black and white shield of Siena.

An emblem is made like a coat of arms, and is described with the same words:

* a **shape**, the outline of the shield;
* a **field**, what covers it: stripes, two halves, a cross;
* a **charge**, the figure on top;
* sometimes a **chief**, the upper part of the shield with a field of its own;
* two **rims** that run around it.

The figures come from game-icons.net (see :data:`CREDITS`), the letters from
the typeface of the app. Both are kept as outlines in ``symbols.json``.
"""

from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Literal

CREDITS = (
    "The figures on them are by Lorc, Delapouite, Zajkonur and Skoll, recoloured and placed on "
    "the shields"
)
"""Their license, CC BY 3.0, asks to name the authors and to say what was changed."""

Shape = Literal["shield", "horned", "french", "round", "oval", "kite"]
Pattern = Literal["plain", "stripes", "halves", "cross", "band", "chevron", "vee", "fess"]

SHAPES: dict[Shape, str] = {
    "shield": "M10 6H90V50C90 75 70 90 50 98C30 90 10 75 10 50Z",
    "horned": "M9 15Q21 15 28 4Q39 12 50 5Q61 12 72 4Q79 15 91 15V50C91 75 70 90 50 98"
    "C30 90 9 75 9 50Z",
    "french": "M10 5H90V77Q90 88 79 88H63Q54 88 50 97Q46 88 37 88H21Q10 88 10 77Z",
    "round": "M50 3A47 47 0 1 1 50 97A47 47 0 1 1 50 3Z",
    "oval": "M50 2C76 2 89 22 89 50C89 78 76 98 50 98C24 98 11 78 11 50C11 22 24 2 50 2Z",
    "kite": "M50 2L92 40Q78 78 50 98Q22 78 8 40Z",
}
"""The outlines, on a square of 100 by 100."""


@dataclass(frozen=True)
class Field:
    """What covers a shield, or its chief.

    Attributes:
        pattern: How the two colours are laid out.
        first: The main colour.
        second: The other colour; a plain field has none.
    """

    pattern: Pattern
    first: str
    second: str = ""


@dataclass(frozen=True)
class Badge:
    """The emblem of a club.

    Attributes:
        shape: The outline.
        rims: The outer and the inner rim.
        field: What covers the shield.
        charge: The figure on top, a name of ``symbols.json``.
        ink: The colour of the figure.
        chief: The field of the upper part, if it has one. The figure then
            goes there.
    """

    shape: Shape
    rims: tuple[str, str]
    field: Field
    charge: str = ""
    ink: str = "#ffffff"
    chief: Field | None = None


_WHITE, _BLACK, _GOLD, _NAVY = "#ffffff", "#15171c", "#d9ab3f", "#12284f"
_RED, _BLUE, _YELLOW = "#cf1430", "#1a55a8", "#ffd21f"


def _plain(color: str) -> Field:
    return Field("plain", color)


def _stripes(first: str, second: str) -> Field:
    return Field("stripes", first, second)


def _cross(ground: str, cross: str) -> Field:
    return Field("cross", ground, cross)


BADGES: dict[str, Badge] = {
    "Ancona": Badge("shield", (_RED, _WHITE), _plain(_RED), "mounted-knight"),
    "Ascoli": Badge(
        "shield", (_BLACK, _WHITE), _stripes(_BLACK, _WHITE), "castle", _BLACK, _plain(_WHITE)
    ),
    "Atalanta": Badge("round", (_BLACK, _WHITE), Field("halves", "#1f6fb5", _BLACK), "A"),
    "Bari": Badge("shield", (_RED, _WHITE), _plain(_WHITE), "rooster", _RED),
    "Benevento": Badge("round", (_YELLOW, _RED), _plain(_RED), "witch-flight", _YELLOW),
    "Bologna": Badge(
        "oval", (_NAVY, _GOLD), _stripes("#a51d2d", _NAVY), chief=_cross(_WHITE, _RED)
    ),
    "Brescia": Badge("shield", (_BLUE, _WHITE), Field("vee", _BLUE, _WHITE)),
    "Cagliari": Badge("horned", (_NAVY, _WHITE), Field("halves", "#a8142f", _NAVY), "white-tower"),
    "Carpi": Badge("shield", (_WHITE, _RED), _plain(_RED), "hawk-emblem"),
    "Catania": Badge(
        "shield", ("#c8102e", _WHITE), _stripes("#c8102e", "#5fb2e5"), "elephant", "#c8102e",
        _plain(_WHITE),
    ),
    "Cesena": Badge("french", (_BLACK, _WHITE), _plain(_WHITE), "seahorse", _BLACK),
    "Chievo": Badge("shield", ("#1b4a9c", _YELLOW), _plain(_YELLOW), "mounted-knight", "#1b4a9c"),
    "Como": Badge("french", ("#1a4fa3", _WHITE), _plain("#1a4fa3"), "waves"),
    "Cremonese": Badge(
        "shield", ("#c5122e", "#c9ced4"), _stripes("#c5122e", "#a4abb3"), "violin", _WHITE,
        _plain("#c5122e"),
    ),
    "Crotone": Badge(
        "shield", ("#1b3f94", _WHITE), _stripes("#c5122e", "#1b3f94"), "greek-temple", _WHITE,
        _plain("#1b3f94"),
    ),
    "Empoli": Badge("shield", ("#0f5fb0", _WHITE), _plain("#0f5fb0"), "greek-temple"),
    "Fiorentina": Badge("kite", ("#5b2d91", _GOLD), _plain(_WHITE), "fleur-de-lys", "#d0112b"),
    "Foggia": Badge("shield", (_RED, _BLACK), _plain(_BLACK), "devil-mask", "#e2213a"),
    "Frosinone": Badge("shield", (_YELLOW, "#1b4a9c"), _plain("#1b4a9c"), "lion", _YELLOW),
    "Genoa": Badge(
        "shield", (_GOLD, _NAVY), Field("halves", "#b8142e", "#0f2347"), "griffin-symbol", "#f0c04a"
    ),
    "Inter": Badge("round", ("#0c0f16", _GOLD), _plain("#0a5cad"), "snake"),
    "Juventus": Badge(
        "oval", (_BLACK, _WHITE), _stripes(_BLACK, _WHITE), "horse-head", _BLACK, _plain(_WHITE)
    ),
    "Lazio": Badge("shield", (_WHITE, "#5fb2e0"), _plain("#8ccbee"), "eagle-emblem", "#14305c"),
    "Lecce": Badge(
        "shield", (_RED, _YELLOW), _stripes(_YELLOW, _RED), "oak", _RED, _plain(_YELLOW)
    ),
    "Livorno": Badge("shield", ("#7c1c38", _WHITE), _plain("#7c1c38"), "tower-flag"),
    "Messina": Badge("shield", (_WHITE, _RED), _cross(_RED, _YELLOW)),
    "Milan": Badge("oval", (_BLACK, _RED), _stripes(_RED, _BLACK), chief=_cross(_WHITE, _RED)),
    "Modena": Badge("shield", ("#173f8a", _YELLOW), _cross("#ffce1a", "#173f8a")),
    "Monza": Badge("shield", ("#d9142f", _WHITE), _plain("#d9142f"), "crown"),
    "Napoli": Badge("round", (_WHITE, "#1370b8"), _plain("#1c9bdc"), "N"),
    "Novara": Badge("shield", (_NAVY, _WHITE), _cross("#3d9fdb", _WHITE)),
    "Padova": Badge("shield", (_RED, _WHITE), _cross(_WHITE, _RED)),
    "Palermo": Badge("shield", (_BLACK, "#f2a7c3"), _plain("#f2a7c3"), "eagle-emblem", _BLACK),
    "Parma": Badge("shield", ("#1c3f94", _YELLOW), _cross(_WHITE, _BLACK)),
    "Perugia": Badge("shield", ("#cc1430", _WHITE), _plain("#cc1430"), "griffin-symbol"),
    "Pescara": Badge("round", (_WHITE, "#3a97d3"), _plain("#3a97d3"), "dolphin"),
    "Piacenza": Badge("shield", (_WHITE, "#d2152f"), _plain("#d2152f"), "wolf-head"),
    "Pisa": Badge(
        "shield", (_BLACK, "#1c5fb0"), _stripes(_BLACK, "#1c5fb0"), chief=_cross(_RED, _WHITE)
    ),
    "Reggiana": Badge(
        "shield", ("#80192f", _WHITE), _plain("#80192f"), chief=_cross(_WHITE, "#80192f")
    ),
    "Reggina": Badge("round", ("#7a1a36", _WHITE), _plain("#7a1a36"), "R"),
    "Roma": Badge("shield", ("#f0b02a", "#5e0f1f"), _plain("#8c1d2f"), "wolf-head", "#f7bd3a"),
    "Salernitana": Badge("french", (_WHITE, "#731a30"), _plain("#731a30"), "seahorse"),
    "Sampdoria": Badge("shield", (_WHITE, "#1a5dab"), Field("band", "#1a5dab", _WHITE)),
    "Sassuolo": Badge(
        "shield", ("#12a150", _WHITE), _stripes("#12a150", _BLACK), "S", _WHITE, _plain(_BLACK)
    ),
    "Siena": Badge("shield", (_BLACK, _GOLD), Field("fess", _WHITE, _BLACK)),
    "Spal": Badge(
        "shield", ("#3f97d1", _WHITE), _stripes("#6db8e6", _WHITE), "stag-head", _WHITE,
        _plain("#3f97d1"),
    ),
    "Spezia": Badge("round", (_BLACK, _GOLD), _plain(_WHITE), "eagle-emblem", _BLACK),
    "Torino": Badge("french", ("#8a1f33", _GOLD), _plain("#8a1f33"), "charging-bull"),
    "Treviso": Badge("round", ("#4aa8de", _WHITE), _plain("#4aa8de"), "T"),
    "Udinese": Badge("shield", (_BLACK, _WHITE), Field("chevron", _WHITE, _BLACK)),
    "Venezia": Badge("horned", ("#f0791f", "#0d6b45"), _plain(_BLACK), "lion", "#f2c14e"),
    "Verona": Badge("shield", (_YELLOW, "#16356f"), _plain("#16356f"), "ladder", _YELLOW),
    "Vicenza": Badge(
        "shield", (_RED, _WHITE), _stripes(_WHITE, _RED), chief=_cross(_RED, _WHITE)
    ),
}  # fmt: skip
"""The emblem of every club of :data:`seriea.teams.CANONICAL_TEAMS`."""

_UNKNOWN = Badge("shield", ("#8b98ab", _WHITE), _plain("#8b98ab"))


def badge(team: str) -> str:
    """The emblem of a team, as a small HTML element that :func:`stylesheet` paints.

    It says nothing to screen readers, since the name is always written near
    it. A team without an emblem gets a plain grey shield.
    """
    return f'<i class="badge {_class(team if team in BADGES else "")}" aria-hidden="true"></i>'


@cache
def stylesheet() -> str:
    """The style that paints every emblem.

    Each drawing is written once here, and not at each of the hundred places
    where a page shows it. (Streamlit removes drawings from the pages, for
    safety, but not from the styles.)
    """
    drawings = {"": _UNKNOWN, **BADGES}
    return "\n".join(
        f".{_class(team)}{{background-image:url(data:image/svg+xml;base64,"
        f"{base64.b64encode(draw(emblem).encode()).decode()})}}"
        for team, emblem in drawings.items()
    )


def _class(team: str) -> str:
    return f"badge-{re.sub('[^a-z]', '', team.lower()) or 'unknown'}"


@cache
def _symbols() -> dict[str, str]:
    path = Path(__file__).with_name("symbols.json")
    return dict(json.loads(path.read_text(encoding="utf-8")))


def draw(emblem: Badge) -> str:
    """Draw an emblem in SVG: rims, field, figure and a little light from above."""
    outline = SHAPES[emblem.shape]
    body = _field(emblem.field, 0, 100)
    if emblem.chief:
        body += _field(emblem.chief, 0, 47) + f'<path fill="{emblem.rims[1]}" d="M0 46h100v3H0z"/>'
    if emblem.charge:
        size, middle = (37, 27) if emblem.chief else (62, 48)
        corner = f"translate({50 - size / 2:g} {middle - size / 2:g})"
        body += (
            f'<path fill="{emblem.ink}" transform="{corner} scale({size / 512:.4f})" '
            f'd="{_symbols()[emblem.charge]}"/>'
        )
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><defs>'
        f'<clipPath id="c"><path d="{outline}"/></clipPath>'
        '<linearGradient id="g" x1="0" y1="0" x2=".7" y2="1">'
        '<stop offset="0" stop-color="#fff" stop-opacity=".3"/>'
        '<stop offset=".45" stop-color="#fff" stop-opacity="0"/>'
        '<stop offset="1" stop-color="#000" stop-opacity=".22"/></linearGradient></defs>'
        f'<path fill="{emblem.rims[0]}" d="{outline}"/>'
        f'<path fill="{emblem.rims[1]}" transform="{_shrunk(0.9)}" d="{outline}"/>'
        f'<g transform="{_shrunk(0.83)}"><g clip-path="url(#c)">{body}</g></g>'
        f'<path fill="url(#g)" d="{outline}"/>'
        f'<path fill="none" stroke="#0a1428" stroke-opacity=".45" stroke-width="1.5" '
        f'd="{outline}"/></svg>'
    )


def _shrunk(scale: float) -> str:
    """Make a drawing smaller around the centre of the square."""
    return f"translate({50 - 50 * scale:g} {50 - 50 * scale:g}) scale({scale:g})"


def _field(field: Field, top: float, bottom: float) -> str:
    """Cover the square from ``top`` to ``bottom`` with a field."""
    height = bottom - top
    middle = top + height / 2
    ground = f'<path fill="{field.first}" d="M0 {top:g}h100v{height:g}H0z"/>'
    if field.pattern == "plain":
        return ground
    if field.pattern == "band":
        # The four colours of Sampdoria: white, red, black and white again, with
        # the cross of Genoa in the middle.
        bands = zip((_WHITE, _RED, _BLACK, _WHITE), (34, 42, 50, 58), strict=True)
        lines = "".join(f'<path fill="{color}" d="M0 {y}h100v8H0z"/>' for color, y in bands)
        return (
            f'{ground}{lines}<path fill="{_WHITE}" d="M35 30h30v24q0 12-15 18q-15-6-15-18z"/>'
            f'<path fill="{_RED}" d="M47 30h6v42h-6zM35 45h30v6H35z"/>'
        )
    shape = {
        "stripes": "".join(f"M{x} {top:g}h14.3v{height:g}h-14.3z" for x in (14.3, 42.9, 71.4)),
        "halves": f"M50 {top:g}h50v{height:g}H50z",
        "cross": f"M41 {top:g}h18v{height:g}H41zM0 {middle - 9:g}h100v18H0z",
        "chevron": "M50 30L100 72V98L50 56L0 98V72Z",
        "vee": "M0 8L50 56L100 8V34L50 82L0 34Z",
        "fess": f"M0 {middle:g}h100v{height / 2:g}H0z",
    }[field.pattern]
    return f'{ground}<path fill="{field.second}" d="{shape}"/>'
