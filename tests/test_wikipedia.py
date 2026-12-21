"""Tests for reading match boxes out of Wikipedia pages (``seriea.data.wikipedia``).

Wikipedia's football articles describe each match with a *football box*, a
template whose fields hold the date, the two teams and the score. Editors
have written it in several ways over twenty years; each test below takes a
piece of wikitext in one of those ways, as it appears in the real articles.
No test touches the internet: the downloads are served by a fake session.
"""

import json
from datetime import UTC, datetime

import pandas as pd

from seriea.data.http import HttpClient
from seriea.data.wikipedia import (
    ITALIAN_GOAL_COLUMNS,
    fetch_page,
    list_titles,
    page_url,
    parse_italian_goals,
    parse_italian_match_boxes,
    parse_match_boxes,
    titles_url,
)
from seriea.seasons import Season
from tests.helpers import FakeResponse, FakeSession

TEMPLATE_BOX = """
===Matchday 1===
{{Football box
|date       = {{Start date|2005|9|14|df=y}}
|time       = 20:45
|team1      = [[Club Brugge KV|Club Brugge]] {{fbaicon|BEL}}
|score      = 1–2
|team2      = {{fbaicon|ITA|2003}} [[Juventus FC|Juventus]]
|goals1     =
*[[Jeanvion Yulu-Matondo|Yulu-Matondo]] {{goal|85}}
|stadium    = [[Jan Breydel Stadium]], [[Bruges]]
}}
"""

MODULE_BOX = """
{{#invoke:Football box|main
|date       = {{Start date|2026|9|16|df=y}}
|team1      = [[AC Milan|Milan]] {{fbaicon|ITA}}
|score      = [[2026–27 UEFA Europa League|2–0]]
|team2      = {{fbaicon|POR}} [[S.L. Benfica|Benfica]]
|referee    = [[Mohammed Al-Hakim]] ([[Swedish Football Association|Sweden]])
}}
"""

PLAIN_DATE_BOXES = """
{{football box
|id = Virtus Lanciano v Carpi
|date=8 August 2010
|team1=[[S.S. Virtus Lanciano 1924|Virtus Lanciano]]
|score=2–1 ([[Overtime (sports)|a.e.t.]])
|team2=[[Carpi F.C. 1909|Carpi]]
}}
{{footballbox collapsible
|date=January 12, 2011
|team1='''[[Inter Milan|Internazionale]]'''
|score=3-2
|team2=[[Genoa C.F.C.|Genoa]]
}}
"""

FUTURE_BOX = """
{{Football box
|date       = {{Start date|2027|1|28|df=y}}
|team1      = [[Juventus FC|Juventus]] {{fbaicon|ITA}}
|score      = v
|team2      = {{fbaicon|ENG}} [[Liverpool F.C.|Liverpool]]
}}
"""


def test_a_box_written_with_the_template_gives_date_teams_and_score() -> None:
    """The classic ``{{Football box`` with ``{{Start date}}``: labels of the links, goals."""
    boxes = parse_match_boxes(TEMPLATE_BOX)

    assert boxes.to_dict("records") == [
        {
            "date": pd.Timestamp("2005-09-14"),
            "home_team": "Club Brugge",
            "away_team": "Juventus",
            "home_goals": 1,
            "away_goals": 2,
            "home_country": "BEL",
            "away_country": "ITA",
        }
    ]


def test_a_box_written_with_the_module_is_read_the_same_way() -> None:
    """Newer articles call the Lua module (``{{#invoke:Football box|main``) instead.

    The score here is a link whose target contains a season ("2026–27"),
    which must not be taken for a score.
    """
    boxes = parse_match_boxes(MODULE_BOX)

    assert boxes.loc[0, "date"] == pd.Timestamp("2026-09-16")
    assert (boxes.loc[0, "home_team"], boxes.loc[0, "away_team"]) == ("Milan", "Benfica")
    assert (boxes.loc[0, "home_goals"], boxes.loc[0, "away_goals"]) == (2, 0)


def test_dates_written_in_plain_text_are_read_too() -> None:
    """Older articles write the date as text, day first or month first; bold names are cleaned."""
    boxes = parse_match_boxes(PLAIN_DATE_BOXES)

    assert boxes["date"].tolist() == [pd.Timestamp("2010-08-08"), pd.Timestamp("2011-01-12")]
    assert boxes["home_team"].tolist() == ["Virtus Lanciano", "Internazionale"]
    assert boxes["home_goals"].tolist() == [2, 3]
    assert boxes["away_goals"].tolist() == [1, 2]


def test_fields_sharing_a_line_are_separated() -> None:
    """Some editors write several fields on one line (``|id=|date = ...``, ``|goals1=|team2 =``).

    Fields are separated where MediaWiki separates them: at every ``|`` that
    is not inside a link or a template. An unlinked name loses the division
    shown in brackets after it.
    """
    box = """
{{Football box collapsible
|id=|date = 29 July 2018
|team1 = [[Casertana F.C.|Casertana]] (3)
|round=|score = 2–0
|goals1=|team2 = '''AZ Picerno (4)'''
}}
"""
    boxes = parse_match_boxes(box)

    assert boxes.loc[0, "date"] == pd.Timestamp("2018-07-29")
    assert (boxes.loc[0, "home_team"], boxes.loc[0, "away_team"]) == ("Casertana", "AZ Picerno")
    assert (boxes.loc[0, "home_goals"], boxes.loc[0, "away_goals"]) == (2, 0)


def test_each_side_s_country_is_read_from_its_flag() -> None:
    """European articles flag each team with its country; both ways of writing the flag count.

    The country is what tells an Italian club apart in a European match, and
    a team not decided yet (an empty flag) has none.
    """
    module_flags = """
{{#invoke:Football box|main
|date  = {{Start date|2024|10|1|df=y}}
|team1 = [[Inter Milan]] {{#invoke:flag|fbaicon|ITA}}
|score = 4–0
|team2 = {{#invoke:flag|fbaicon|SRB}} [[Red Star Belgrade|Red Star]]
}}
{{Football box
|date  = {{Start date|2027|3|9|df=y}}
|team1 = {{fbaicon|}} Winner QF1
|score = v
|team2 = {{fbaicon|}} Winner QF2
}}
"""
    boxes = parse_match_boxes(TEMPLATE_BOX + module_flags)

    assert boxes["home_country"].iloc[:2].tolist() == ["BEL", "ITA"]
    assert boxes["away_country"].iloc[:2].tolist() == ["ITA", "SRB"]
    assert boxes.loc[2, ["home_country", "away_country"]].isna().all()


def test_older_articles_flag_teams_with_flagicon() -> None:
    """Articles of the 1990s use ``{{flagicon|...}}`` rather than ``{{fbaicon|...}}``."""
    box = """
{{football box
|date = 13 August 1997
|team1 = [[Havnar Bóltfelag|HB]] {{flagicon|FRO}}
|score = 1–1
|team2 = {{flagicon|ITA}} [[L.R. Vicenza|Vicenza]]
}}
"""
    boxes = parse_match_boxes(box)

    assert (boxes.loc[0, "home_country"], boxes.loc[0, "away_country"]) == ("FRO", "ITA")


def test_a_match_not_played_yet_has_no_goals() -> None:
    """Scheduled matches matter too (a coming cup match is known in advance): no score yet."""
    boxes = parse_match_boxes(FUTURE_BOX)

    assert boxes.loc[0, "date"] == pd.Timestamp("2027-01-28")
    assert pd.isna(boxes.loc[0, "home_goals"])
    assert pd.isna(boxes.loc[0, "away_goals"])


def test_a_box_without_a_readable_date_is_left_out() -> None:
    """A match without a date cannot be placed in time, so it is skipped rather than guessed."""
    undated = TEMPLATE_BOX.replace("{{Start date|2005|9|14|df=y}}", "TBD")

    boxes = parse_match_boxes(undated + MODULE_BOX)

    assert boxes["home_team"].tolist() == ["Milan"]


def test_a_page_without_boxes_gives_an_empty_table_with_the_columns() -> None:
    """An article that lists its matches differently simply yields no rows."""
    boxes = parse_match_boxes("{{OneLegResult|[[Empoli F.C.|Empoli]]||2–1|[[AS Pizzighettone]]|}}")

    assert boxes.empty
    assert list(boxes.columns) == [
        "date",
        "home_team",
        "away_team",
        "home_goals",
        "away_goals",
        "home_country",
        "away_country",
    ]


ITALIAN_BOXES = """
{{Incontro di club
|Sport = calcio
|Giornomese = 19 agosto
|Anno = 2006
|Turno = Primo turno
|Squadra 1 = Sansovino
|Squadra 2 = Messina
|Punteggio 1 = 0
|Punteggio 2 = 1
|Marcatori 1 =
}}
{{Incontro di club
|Giornomese = 1º novembre
|Anno = 2006
|Squadra 1 = [[Inter]]
|Squadra 2 = {{Calcio Roma|N}}
|Punteggio 1 = 3
|Punteggio 2 = 1
}}
"""


def test_italian_match_boxes_are_read_too() -> None:
    """Italian Wikipedia has the dates of the 2005-06 to 2007-08 Coppa Italia, in its own template.

    ``{{Incontro di club}}`` gives the day and month in Italian, the year
    apart, the two teams and the goals of each.
    """
    boxes = parse_italian_match_boxes(ITALIAN_BOXES)

    assert boxes["date"].tolist() == [pd.Timestamp("2006-08-19"), pd.Timestamp("2006-11-01")]
    assert boxes["home_team"].tolist() == ["Sansovino", "Inter"]
    assert boxes["away_team"].tolist() == ["Messina", "Roma"]
    assert boxes["home_goals"].tolist() == [0, 3]
    assert boxes["away_goals"].tolist() == [1, 1]
    assert boxes["home_country"].isna().all()


SCORER_BOXES = """
{{Incontro di club
|Giornomese = 26 agosto
|Anno = 2007
|Turno = 1ª giornata
|Squadra 1 = Napoli
|Squadra 2 = Cagliari
|Punteggio 1 = 0
|Punteggio 2 = 2
|Marcatori 2 = {{Goal|49}} [[Alessandro Matri|Matri]]<br/>{{Goal|59|rig.}} [[Pasquale Foggia]]
}}
{{Incontro di club
|Giornomese = 2 settembre
|Anno = 2007
|Turno = 2ª giornata
|Squadra 1 = {{Calcio Cagliari|N}}
|Squadra 2 = Juventus
|Punteggio 1 = 3
|Punteggio 2 = 1
|Marcatori 1 = [[Alessandro Matri|Matri]] {{gol|20||81}}<br/ >[[Daniele Conti]] {{Gol|45+2}}
|Marcatori 2 = {{Goal|30|aut.}} [[Michele Canini|Canini]]
}}
"""


def test_the_scorers_of_italian_boxes_are_read_with_their_goals() -> None:
    """Each side's scorers, linked to their articles, with one goal per minute listed.

    Editors write the minutes before or after the name, with ``{{Goal}}`` or
    ``{{Gol}}``, several minutes in one template (``{{gol|20||81}}``: two
    goals, the empty field being the note of the first), and separate the
    scorers with ``<br/>`` in several spellings. A minute noted ``aut.`` is an
    own goal: it counts for the side whose field lists it, but is the other
    side's player's.
    """
    goals = parse_italian_goals(SCORER_BOXES)

    assert list(goals.columns) == ITALIAN_GOAL_COLUMNS
    rows = goals[["round", "home_team", "side", "player", "goals", "own_goal"]].values.tolist()
    assert rows == [
        ["1ª giornata", "Napoli", "away", "Alessandro Matri", 1, False],
        ["1ª giornata", "Napoli", "away", "Pasquale Foggia", 1, False],
        ["2ª giornata", "Cagliari", "home", "Alessandro Matri", 2, False],
        ["2ª giornata", "Cagliari", "home", "Daniele Conti", 1, False],
        ["2ª giornata", "Cagliari", "away", "Michele Canini", 1, True],
    ]
    assert goals["date"].tolist()[0] == pd.Timestamp("2007-08-26")
    assert goals["away_team"].tolist()[-1] == "Juventus"


def test_an_italian_year_followed_by_a_reference_is_read() -> None:
    """Editors cite a source right after the year (the matches moved by COVID in 2020)."""
    box = """
{{Incontro di club
|Giornomese = 20 giugno
|Anno = 2020<ref name="rinvio">{{cita web|url=https://example.org|titolo=Rinvio}}</ref>
|Turno = 27ª giornata
|Squadra 1 = Torino
|Squadra 2 = Parma
|Punteggio 1 = 1
|Punteggio 2 = 1
|Marcatori 1 = [[Andrea Belotti]] {{Goal|90|rig.}}
}}
"""
    assert parse_italian_match_boxes(box)["date"].tolist() == [pd.Timestamp("2020-06-20")]
    assert parse_italian_goals(box)["player"].tolist() == ["Andrea Belotti"]


def test_a_page_without_scorers_gives_an_empty_table_with_the_columns() -> None:
    goals = parse_italian_goals("No boxes here.")

    assert goals.empty
    assert list(goals.columns) == ITALIAN_GOAL_COLUMNS


# --- Downloading -----------------------------------------------------------------


def _client(session: FakeSession) -> HttpClient:
    return HttpClient(session=session, min_interval=0.0)  # type: ignore[arg-type]


def test_page_url_asks_for_the_raw_wikitext_of_the_title() -> None:
    """Titles are encoded (spaces, the en dash of season names) and the raw text is asked for."""
    url = page_url("2005–06 UEFA Cup")

    assert url.startswith("https://en.wikipedia.org/w/index.php?")
    assert "title=2005%E2%80%9306+UEFA+Cup" in url
    assert url.endswith("action=raw")


def test_pages_of_italian_wikipedia_have_their_own_address() -> None:
    """The language picks the edition of Wikipedia."""
    assert page_url("Coppa Italia 2005-2006", language="it").startswith(
        "https://it.wikipedia.org/w/index.php?"
    )


def test_fetch_page_follows_wikipedia_redirects(tmp_path: object) -> None:
    """A page that is only a ``#REDIRECT`` is replaced by the page it points to."""
    session = FakeSession(
        {
            page_url("Old title"): FakeResponse(200, b"#REDIRECT [[New title#Section]]"),
            page_url("New title"): FakeResponse(200, TEMPLATE_BOX.encode()),
        }
    )

    text = fetch_page("Old title", Season(2005), _client(session), tmp_path)  # type: ignore[arg-type]

    assert "Club Brugge" in text


def test_a_missing_page_gives_empty_text(tmp_path: object) -> None:
    """Not every competition has every article: a missing page is not an error."""
    text = fetch_page("No such page", Season(2005), _client(FakeSession({})), tmp_path)  # type: ignore[arg-type]

    assert text == ""


def test_pages_of_finished_seasons_are_downloaded_once(tmp_path: object) -> None:
    """Once a season is over its articles are kept: the second read uses the saved copy."""
    session = FakeSession({page_url("A page"): FakeResponse(200, TEMPLATE_BOX.encode())})
    client = _client(session)
    now = datetime(2026, 12, 21, tzinfo=UTC)

    fetch_page("A page", Season(2005), client, tmp_path, now=now)  # type: ignore[arg-type]
    again = fetch_page("A page", Season(2005), client, tmp_path, now=now)  # type: ignore[arg-type]

    assert "Club Brugge" in again
    assert len(session.requested) == 1


def test_refresh_downloads_again(tmp_path: object) -> None:
    """``refresh`` ignores the saved copy, as ``seriea update --refresh`` does for every file."""
    session = FakeSession({page_url("A page"): FakeResponse(200, TEMPLATE_BOX.encode())})
    client = _client(session)

    fetch_page("A page", Season(2005), client, tmp_path)  # type: ignore[arg-type]
    fetch_page("A page", Season(2005), client, tmp_path, refresh=True)  # type: ignore[arg-type]

    assert len(session.requested) == 2


def test_wikipedia_is_on_the_allowlist() -> None:
    """The default client may contact the English and Italian Wikipedia."""
    assert {"en.wikipedia.org", "it.wikipedia.org"} <= HttpClient().allowed_hosts


def test_list_titles_gives_every_article_starting_with_a_prefix(tmp_path: object) -> None:
    """Wikipedia's own list of articles replaces guessing their titles, which change over time."""
    answer = {
        "query": {
            "allpages": [{"title": "2005–06 UEFA Cup"}, {"title": "2005–06 UEFA Cup group stage"}]
        }
    }
    session = FakeSession(
        {titles_url("2005–06 UEFA"): FakeResponse(200, json.dumps(answer).encode())}
    )
    client = _client(session)

    titles = list_titles("2005–06 UEFA", Season(2005), client, tmp_path)  # type: ignore[arg-type]
    again = list_titles("2005–06 UEFA", Season(2005), client, tmp_path)  # type: ignore[arg-type]

    assert titles == again == ["2005–06 UEFA Cup", "2005–06 UEFA Cup group stage"]
    assert len(session.requested) == 1  # the list of a finished season is kept, like a page
    assert "apfilterredir=nonredirects" in titles_url("2005–06 UEFA")
