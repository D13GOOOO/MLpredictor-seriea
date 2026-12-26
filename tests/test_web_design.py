"""Tests for how the web app looks (``seriea.web.badges``, ``seriea.web.blocks``).

Whether a page is beautiful is for people to say. Tests can check what must
not break behind the looks: every club has its colours, the numbers on the
page are those of the tables, and names from outside cannot become code.
"""

import re
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import numpy as np
import pandas as pd

from seriea.models.poisson import TeamStrengths
from seriea.teams import CANONICAL_TEAMS
from seriea.web import blocks, server
from seriea.web.badges import BADGES, badge, draw, stylesheet

FIXTURE = pd.Series(
    {
        "kickoff": pd.Timestamp("2027-01-02 11:30", tz="UTC"),
        "confirmed": True,
        "home_team": "Cagliari",
        "away_team": "Genoa",
        "p_home": 0.334,
        "p_draw": 0.301,
        "p_away": 0.365,
    }
)


def _plain(html: str) -> str:
    """The words of a piece of HTML, without the tags."""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html)).strip()


def test_every_club_has_its_emblem() -> None:
    """A newly promoted side needs one too: this test is the reminder."""
    assert set(BADGES) == CANONICAL_TEAMS
    style = stylesheet()
    for team in BADGES:
        (name,) = re.findall(r"badge-\w+", badge(team))
        assert f".{name}{{" in style


def test_no_two_emblems_are_the_same() -> None:
    """Not even those of clubs with the same colours."""
    drawings = {draw(emblem) for emblem in BADGES.values()}
    assert len(drawings) == len(BADGES)


def test_an_emblem_is_a_drawing_that_contacts_nobody() -> None:
    """Well-formed, with no link inside: the figures are in the project."""
    for team, emblem in BADGES.items():
        drawing = ElementTree.fromstring(draw(emblem))  # noqa: S314 (drawn here, not downloaded)
        assert drawing.tag.endswith("svg"), team
        assert "href" not in draw(emblem)


def test_a_club_without_an_emblem_gets_a_plain_shield() -> None:
    """The page must not break on the day a new club comes up."""
    assert "badge-unknown" in badge("Newcomers")
    assert ".badge-unknown{" in stylesheet()


def test_a_match_shows_its_time_teams_and_chances() -> None:
    """In Italian time, with whole percentages and a bar of the same proportions."""
    row = blocks.fixture_row(FIXTURE, chosen=True)
    words = _plain(row)
    for expected in ("12:30", "Cagliari", "Genoa", "33%", "30%", "36%"):
        assert expected in words
    assert "33.4%" in row  # the width of the bar is not rounded


def test_an_unsettled_kick_off_is_not_shown_as_certain() -> None:
    """A provisional date has no hour yet."""
    row = blocks.fixture_row(FIXTURE.where(FIXTURE.index != "confirmed", False), chosen=False)
    assert "12:30" not in row
    assert "time to be set" in _plain(row)


def test_the_score_grid_is_a_table_with_the_right_numbers() -> None:
    """Home goals down, away goals across; tiny chances are left blank, not rounded to zero."""
    scores = np.zeros((11, 11))
    scores[1, 0], scores[0, 0], scores[0, 2], scores[5, 5] = 0.5, 0.3, 0.198, 0.002
    grid = blocks.score_grid(scores, "Cagliari", "Genoa")
    assert "<table" in grid
    cells = re.findall(r'<td class="(\w+)"[^>]*>([^<]*)</td>', grid)
    assert len(cells) == 36
    assert cells[0] == ("draw", "30%")
    assert cells[2] == ("away", "20%")
    assert cells[6] == ("home", "50%")
    assert cells[35] == ("draw", "")


def test_the_season_table_says_what_the_command_line_says() -> None:
    """Same words as ``seriea simulate``: "<1%" is not "never"."""
    summary = pd.DataFrame(
        {
            "played": [16, 16],
            "points": [37, 11],
            "expected_points": [84.4, 27.0],
            "low": [77, 21],
            "high": [92, 35],
            "title": [0.996, 0.0],
            "top_4": [1.0, 0.0],
            "top_6": [1.0, 0.004],
            "relegation": [0.0, 0.87],
        },
        index=pd.Index(["Inter", "Parma"], name="team"),
    )
    words = _plain(blocks.season_table(summary))
    for expected in ("Inter", "84", "77 to 92", "&gt;99%", "&lt;1%", "87%"):
        assert expected in words


def test_the_map_puts_the_best_teams_at_the_top_right() -> None:
    """Attack to the right, defence upwards. No drawing in SVG: Streamlit would remove it."""
    strengths = TeamStrengths(
        attack={"Inter": 0.5, "Parma": -0.4, "Roma": 0.1},
        defence={"Inter": 0.4, "Parma": -0.3, "Roma": 0.0},
        home_advantage=0.2,
        intercept=0.1,
    )
    drawn = blocks.strength_map(strengths, ["Inter", "Parma", "Roma"])
    assert "<svg" not in drawn
    places = re.findall(r"left:([\d.]+)%;bottom:([\d.]+)%", drawn)
    inter, parma, roma = [(float(x), float(y)) for x, y in places]
    assert parma[0] < roma[0] < inter[0]
    assert parma[1] < roma[1] < inter[1]
    assert all(0 < value < 100 for place in (inter, parma, roma) for value in place)


def test_what_is_wider_than_a_phone_says_so() -> None:
    """Without a word about it, half of the map looks like the whole map."""
    even = {"Inter": 0.1, "Roma": -0.1}
    strengths = TeamStrengths(attack=even, defence=even, home_advantage=0.2, intercept=0.1)
    assert "Swipe sideways" in _plain(blocks.strength_map(strengths, ["Inter", "Roma"]))


def test_text_from_outside_cannot_become_code() -> None:
    """Names are written as text: a "<" stays a "<"."""
    hostile = FIXTURE.where(FIXTURE.index != "home_team", "<img src=x>")
    assert "<img" not in blocks.fixture_row(hostile, chosen=False)
    assert "<img" not in blocks.notice("<img src=x>")


def test_the_page_asks_nothing_of_other_sites() -> None:
    """The font is in the project: opening the app contacts nobody."""
    style = (server.APP.parent / "style.css").read_text(encoding="utf-8")
    assert not re.search(r"https?://|@import", style)
    fonts = re.findall(r'url\("app/static/([^"]+)"\)', style)
    assert fonts
    assert all((server.APP.parent / "static" / font).stat().st_size > 10_000 for font in fonts)
    assert (server.APP.parent / "static" / "OFL.txt").exists()


def test_no_emoji_anywhere_in_the_app() -> None:
    """The look of the app comes from type and colour."""
    for path in Path(server.APP.parent).glob("*.*"):
        text = path.read_text(encoding="utf-8")
        assert not re.search("[\u2600-\u27bf\U0001f000-\U0001faff]", text), path.name
