"""Matches read out of Wikipedia's football articles.

Wikipedia's articles on each season of the European cups and of the Coppa
Italia describe every match with a *football box*: a template whose fields
hold the date, the two teams, the score and more. It is the only free source
found that covers those competitions for every season since 2005, with the
date of each match (see ``docs/sources.md`` and ``docs/cups.md``). The text
of Wikipedia is published under the Creative Commons Attribution-ShareAlike
licence; the project uses only facts from it (who played whom, when, and the
score), and credits it in the README.

**Downloading.** Each article is asked for as *raw wikitext*, the markup its
editors write, which is far simpler to read than the web page. A page that
only redirects to another (``#REDIRECT [[...]]``) is followed. Articles are
cached like every other download: kept forever once their season is over,
refreshed after a few hours while it is running (see
:func:`seriea.data.storage.cache_is_fresh`).

**Reading.** Editors have written football boxes in several ways over twenty
years: the ``{{Football box}}`` template or the Lua module behind it, dates
as a ``{{Start date}}`` template or as plain text, day first or month first.
:func:`parse_match_boxes` accepts all of them, and skips a box whose date it
cannot read rather than guess it.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd

from seriea.data.football_data import DataFormatError
from seriea.data.http import HttpClient, NotFoundError
from seriea.data.storage import cache_is_fresh, write_bytes_atomic
from seriea.seasons import Season

log = logging.getLogger(__name__)

LANGUAGES = ("en", "it")
"""The editions of Wikipedia the project reads: English, and Italian for the
Coppa Italia seasons the English edition gives without dates."""

MAX_CACHE_AGE = timedelta(hours=6)
"""How long the copy of an article of the running season is reused."""

MAX_REDIRECTS = 3
"""How many Wikipedia redirects in a row are followed."""

BOX_COLUMNS = [
    "date",
    "home_team",
    "away_team",
    "home_goals",
    "away_goals",
    "home_country",
    "away_country",
]
"""The columns of the tables :func:`parse_match_boxes` and
:func:`parse_italian_match_boxes` return. The countries are the three-letter
codes of the flags European articles show beside each team (``ITA``), written
``{{fbaicon|ITA}}`` or, in older articles, ``{{flagicon|ITA}}``."""

ITALIAN_GOAL_COLUMNS = [
    "date",
    "round",
    "home_team",
    "away_team",
    "side",
    "player",
    "goals",
    "own_goal",
]
"""The columns of the table :func:`parse_italian_goals` returns: one row per
match, side and scorer, with the scorer's goals in that match. ``side`` is
the side the goals count for (``home`` or ``away``); an own goal counts for
one side and was scored by a player of the other."""

_BOX_START = re.compile(r"\{\{\s*(?:#invoke:\s*)?football ?box", re.IGNORECASE)
_ITALIAN_BOX_START = re.compile(r"\{\{\s*Incontro di club", re.IGNORECASE)
_FLAG = re.compile(r"(?:fbaicon|flagicon)\s*\|\s*([A-Z]{3})\b")
_ITALIAN_CLUB_TEMPLATE = re.compile(r"\{\{\s*Calcio ([^|}]+)")
_REDIRECT = re.compile(r"#REDIRECT\s*\[\[([^\]#|]+)", re.IGNORECASE)
_START_DATE = re.compile(
    r"\{\{\s*start date\s*\|\s*(\d{4})\s*\|\s*(\d{1,2})\s*\|\s*(\d{1,2})", re.IGNORECASE
)
_LINK = re.compile(r"\[\[(?:[^\]|]*\|)?([^\]|]*)\]\]")
_TEMPLATE = re.compile(r"\{\{[^{}]*\}\}")
_REFERENCE = re.compile(r"<ref[^>/]*/>|<ref[^>]*>.*?</ref>", re.DOTALL)
_SCORE = re.compile(r"(?<!\d)(\d{1,2})\s*[–—-]\s*(\d{1,2})(?!\d)")
_PLAIN_DATE_FORMATS = ("%d %B %Y", "%B %d, %Y", "%B %d %Y", "%Y-%m-%d", "%d %b %Y", "%b %d, %Y")
_GOAL_TEMPLATE = re.compile(r"\{\{\s*goa?l\s*\|([^{}]*)\}\}", re.IGNORECASE)
_MINUTE = re.compile(r"\s*\d{1,3}'?(?:\+\d{1,2})?'?\s*")
_LINE_BREAK = re.compile(r"<br\s*/?\s*>", re.IGNORECASE)
_PLAYER_LINK = re.compile(r"\[\[([^\]|#]+)")
_ITALIAN_MONTHS = {
    "gennaio": 1, "febbraio": 2, "marzo": 3, "aprile": 4, "maggio": 5, "giugno": 6,
    "luglio": 7, "agosto": 8, "settembre": 9, "ottobre": 10, "novembre": 11, "dicembre": 12,
}  # fmt: skip


# --- Downloading ---------------------------------------------------------------------


def page_url(title: str, language: str = "en") -> str:
    """The address of the raw wikitext of the article called ``title``.

    Raises:
        ValueError: If ``language`` is not one of :data:`LANGUAGES`.
    """
    if language not in LANGUAGES:
        raise ValueError(f"Unknown Wikipedia edition {language!r}: expected one of {LANGUAGES}")
    query = urlencode({"title": title, "action": "raw"})
    return f"https://{language}.wikipedia.org/w/index.php?{query}"


def cached_path(title: str, raw_dir: Path, language: str = "en") -> Path:
    """Where the copy of the article ``title`` is kept (a file name safe on every system)."""
    safe = re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_")
    return raw_dir / "wikipedia" / language / f"{safe}.txt"


def fetch_page(
    title: str,
    season: Season,
    client: HttpClient,
    raw_dir: Path,
    *,
    language: str = "en",
    refresh: bool = False,
    now: datetime | None = None,
) -> str:
    """Return the wikitext of the article ``title``, about ``season``, from the cache or the web.

    Args:
        title: The article's title, as on Wikipedia ("2005–06 UEFA Cup").
        season: The season the article is about, which decides how long its
            copy stays valid.
        client: The HTTP client to download with.
        raw_dir: The folder of raw downloads.
        language: The edition of Wikipedia (see :data:`LANGUAGES`).
        refresh: If true, ignore the saved copy.
        now: The current time (tests use it to simulate a given date).

    Returns:
        The article's wikitext, or an empty string if there is no such
        article (an absence is cached too, like a page).

    Raises:
        DownloadError: If Wikipedia cannot be reached.
    """
    now = now or datetime.now(tz=UTC)
    path = cached_path(title, raw_dir, language)
    if path.exists() and not refresh and cache_is_fresh(path, season, now, MAX_CACHE_AGE):
        return path.read_text(encoding="utf-8")

    log.info("Downloading %r from Wikipedia (%s)", title, language)
    text = _download(title, client, language)
    write_bytes_atomic(path, text.encode("utf-8"))
    return text


def titles_url(prefix: str) -> str:
    """The address of English Wikipedia's list of the articles whose title starts with ``prefix``.

    Redirects are left out of the list: each article appears once, under its
    current title.
    """
    query = urlencode(
        {
            "action": "query",
            "list": "allpages",
            "apprefix": prefix,
            "apfilterredir": "nonredirects",
            "aplimit": 500,
            "format": "json",
        }
    )
    return f"https://en.wikipedia.org/w/api.php?{query}"


def list_titles(
    prefix: str,
    season: Season,
    client: HttpClient,
    raw_dir: Path,
    *,
    refresh: bool = False,
    now: datetime | None = None,
) -> list[str]:
    """The titles of the English articles starting with ``prefix`` ("2005–06 UEFA").

    Article titles change over the years ("knockout stage" became "knockout
    phase", qualifying rounds were split over several articles), so instead
    of guessing them the project asks Wikipedia for the list. The list is
    cached like an article, by the same rule.

    Raises:
        DownloadError: If Wikipedia cannot be reached.
        DataFormatError: If its answer is not the expected JSON.
    """
    now = now or datetime.now(tz=UTC)
    path = cached_path(f"list {prefix}", raw_dir).with_suffix(".json")
    if not (path.exists() and not refresh and cache_is_fresh(path, season, now, MAX_CACHE_AGE)):
        log.info("Listing the Wikipedia articles starting with %r", prefix)
        try:
            content = client.get_bytes(titles_url(prefix))
        except NotFoundError:  # never seen from Wikipedia, but means "no articles"
            content = b'{"query": {"allpages": []}}'
        write_bytes_atomic(path, content)
    try:
        pages = json.loads(path.read_text(encoding="utf-8"))["query"]["allpages"]
        return [str(page["title"]) for page in pages]
    except (ValueError, KeyError, TypeError) as exc:
        raise DataFormatError(f"Unexpected list of Wikipedia articles for {prefix!r}") from exc


def _download(title: str, client: HttpClient, language: str) -> str:
    """Download an article's wikitext, following Wikipedia's own redirects."""
    for _ in range(MAX_REDIRECTS + 1):
        try:
            text = client.get_bytes(page_url(title, language)).decode("utf-8")
        except NotFoundError:
            return ""
        redirect = _REDIRECT.match(text.lstrip())
        if redirect is None:
            return text
        title = redirect.group(1).strip()
    log.warning("Too many redirects from %r: treating it as missing", title)
    return ""


# --- Reading ---------------------------------------------------------------------


def parse_match_boxes(text: str) -> pd.DataFrame:
    """Read every football box of an article into a table of matches.

    Args:
        text: An article's wikitext.

    Returns:
        One row per box with a readable date, in the order of the article,
        with the columns of :data:`BOX_COLUMNS`. Team names are the labels
        the article shows ("Inter Milan", "Juventus"); goals are missing for
        a match not played yet.
    """
    rows = []
    for fields in _boxes(text, _BOX_START):
        goals = _score(fields.get("score", ""))
        rows.append(
            {
                "date": _date(fields.get("date", "")),
                "home_team": _team(fields.get("team1", "")),
                "away_team": _team(fields.get("team2", "")),
                "home_goals": goals[0] if goals else None,
                "away_goals": goals[1] if goals else None,
                "home_country": _country(fields.get("team1", "")),
                "away_country": _country(fields.get("team2", "")),
            }
        )
    return _table(rows)


def parse_italian_match_boxes(text: str) -> pd.DataFrame:
    """Read every ``{{Incontro di club}}`` box of an article of Italian Wikipedia.

    Italian Wikipedia writes the day and month in Italian (``19 agosto``,
    ``1º novembre``) and the year in a field of its own, and gives each side's
    goals separately. Teams are written as plain names, links or the
    ``{{Calcio <club>}}`` template; their country is not shown.

    Returns:
        The same table as :func:`parse_match_boxes`, without countries.
    """
    rows = []
    for fields in _boxes(text, _ITALIAN_BOX_START):
        home_goals, away_goals = fields.get("punteggio 1", ""), fields.get("punteggio 2", "")
        played = home_goals.strip().isdigit() and away_goals.strip().isdigit()
        rows.append(
            {
                "date": _italian_date(fields.get("giornomese", ""), fields.get("anno", "")),
                "home_team": _italian_team(fields.get("squadra 1", "")),
                "away_team": _italian_team(fields.get("squadra 2", "")),
                "home_goals": int(home_goals) if played else None,
                "away_goals": int(away_goals) if played else None,
                "home_country": None,
                "away_country": None,
            }
        )
    return _table(rows)


def parse_italian_goals(text: str) -> pd.DataFrame:
    """Read the scorers of every ``{{Incontro di club}}`` box of an Italian article.

    Each side's scorers are in a field of their own (``Marcatori 1`` and
    ``Marcatori 2``), one per line (lines separated by ``<br/>``, spelt in
    several ways). A scorer is the article the line links to, which names a
    player the same way in every article, whatever label is shown. His goals
    are the minutes in the line's ``{{Goal}}`` (or ``{{Gol}}``) templates,
    written before or after the name; a template may hold several minutes,
    each followed by a note (``{{Goal|20|rig.|81}}``: a penalty in the 20th
    minute and a goal in the 81st). A minute noted ``aut.`` is an own goal.

    Returns:
        One row per match, side and scorer (own goals apart), in the order of
        the article, with the columns of :data:`ITALIAN_GOAL_COLUMNS`. Team
        names are those the article shows, as :func:`parse_italian_match_boxes`
        reads them; ``round`` is the box's ``Turno`` ("5ª giornata",
        "Ottavi di finale"), which tells league matches from the others.
    """
    rows: list[dict[str, object]] = []
    for fields in _boxes(text, _ITALIAN_BOX_START):
        match = {
            "date": _italian_date(fields.get("giornomese", ""), fields.get("anno", "")),
            "round": _clean(fields.get("turno", "")),
            "home_team": _italian_team(fields.get("squadra 1", "")),
            "away_team": _italian_team(fields.get("squadra 2", "")),
        }
        if match["date"] is None:
            continue
        for number, side in (("1", "home"), ("2", "away")):
            scored: dict[tuple[str, bool], int] = {}
            for line in _LINE_BREAK.split(fields.get(f"marcatori {number}", "")):
                link = _PLAYER_LINK.search(line)
                if link is None:
                    continue
                for own_goal in _goal_minutes(line):
                    key = (link.group(1).strip(), own_goal)
                    scored[key] = scored.get(key, 0) + 1
            rows.extend(
                {**match, "side": side, "player": name, "goals": goals, "own_goal": own_goal}
                for (name, own_goal), goals in scored.items()
            )
    table = pd.DataFrame(rows, columns=ITALIAN_GOAL_COLUMNS)
    table["date"] = pd.to_datetime(table["date"])
    return table.astype({"goals": int, "own_goal": bool})


def _goal_minutes(line: str) -> list[bool]:
    """One entry per goal listed in a scorer's line: whether it is an own goal."""
    goals = []
    for template in _GOAL_TEMPLATE.findall(line):
        parameters = template.split("|")
        for position, parameter in enumerate(parameters):
            if _MINUTE.fullmatch(parameter):
                note = parameters[position + 1] if position + 1 < len(parameters) else ""
                goals.append(note.strip().lower().startswith("aut"))
    return goals


def _boxes(text: str, start: re.Pattern[str]) -> list[dict[str, str]]:
    """The fields of every box of an article whose opening matches ``start``."""
    starts = [match.start() for match in start.finditer(text)]
    ends = [*starts[1:], len(text)] if starts else []
    return [_fields(text[first:last]) for first, last in zip(starts, ends, strict=True)]


def _table(rows: Sequence[Mapping[str, object]]) -> pd.DataFrame:
    """The table of matches, leaving out (and logging) those without a date or a team."""
    table = pd.DataFrame(rows, columns=BOX_COLUMNS)
    readable = table["date"].notna() & table["home_team"].ne("") & table["away_team"].ne("")
    if not readable.all():
        log.debug("Skipping %d boxes without a readable date or teams", (~readable).sum())
    table = table[readable].reset_index(drop=True)
    table["date"] = pd.to_datetime(table["date"])
    for column in ("home_goals", "away_goals"):
        table[column] = table[column].astype("Int64")
    for column in ("home_country", "away_country"):
        table[column] = table[column].astype("string")
    return table


def _fields(box: str) -> dict[str, str]:
    """The named fields of a football box (``|name = value``).

    The box is read up to the braces that close it, counting the links
    (``[[ ]]``) and templates (``{{ }}``) opened and closed inside it, so text
    after the box is never taken for one of its fields. Fields are separated
    where MediaWiki separates them: at each ``|`` outside any link or
    template. A value may therefore span several lines (the list of scorers)
    and a line may hold several fields (``|id=|date = 8 August 2010``).
    """
    pieces: list[str] = []
    current: list[str] = []
    depth = 0  # how many links and templates are open, the box's own included
    index = 0
    while index < len(box):
        pair = box[index : index + 2]
        if pair in ("{{", "[["):
            depth += 1
        elif pair in ("}}", "]]"):
            depth -= 1
            if depth == 0:
                break  # the end of the box itself
        elif box[index] == "|" and depth == 1:
            pieces.append("".join(current))
            current = []
            index += 1
            continue
        else:
            current.append(box[index])
            index += 1
            continue
        current.append(pair)
        index += 2
    pieces.append("".join(current))

    fields: dict[str, str] = {}
    for piece in pieces[1:]:  # the first piece is the template's own name
        name, equals, value = piece.partition("=")
        if equals and re.fullmatch(r"\s*[A-Za-z0-9_ ]+\s*", name):
            fields[" ".join(name.split()).lower()] = value
    return fields


def _date(value: str) -> pd.Timestamp | None:
    """The date in a box's ``date`` field, written as a template or as plain text."""
    template = _START_DATE.search(value)
    if template:
        year, month, day = (int(part) for part in template.groups())
        return pd.Timestamp(year=year, month=month, day=day)
    text = _clean(value)
    for date_format in _PLAIN_DATE_FORMATS:
        try:
            return pd.Timestamp(datetime.strptime(text, date_format))
        except ValueError:
            continue
    return None


def _italian_date(day_and_month: str, year: str) -> pd.Timestamp | None:
    """The date of an Italian box: ``19 agosto`` (or ``1º novembre``) and the year apart."""
    found = re.match(r"\s*(\d{1,2})º?\s+([a-z]+)", day_and_month.lower())
    year = _clean(year)  # editors may cite a source right after the year
    if found is None or found.group(2) not in _ITALIAN_MONTHS or not year.isdigit():
        return None
    return pd.Timestamp(
        year=int(year), month=_ITALIAN_MONTHS[found.group(2)], day=int(found.group(1))
    )


def _italian_team(value: str) -> str:
    """The team of an Italian box, also when written as ``{{Calcio Roma|N}}``."""
    template = _ITALIAN_CLUB_TEMPLATE.search(value)
    return template.group(1).strip() if template else _team(value)


def _country(value: str) -> str | None:
    """The three-letter code of the flag beside a team, if there is one."""
    flag = _FLAG.search(value)
    return flag.group(1) if flag else None


def _team(value: str) -> str:
    """The team's name as the article shows it: the label of its link, without flags or bold."""
    link = _LINK.search(_REFERENCE.sub("", value))
    name = (link.group(1) if link else _clean(value)).replace("'''", "")
    # An unlinked name may carry its division in brackets: "AZ Picerno (4)".
    return re.sub(r"\s*\(\d\)\s*$", "", name).strip()


def _score(value: str) -> tuple[int, int] | None:
    """The goals of the two sides, or ``None`` if the match has no score yet.

    Links are reduced to their labels first, so that the target of a link
    such as ``[[2026–27 UEFA Europa League|2–0]]`` is not read as a score.
    """
    found = _SCORE.search(_LINK.sub(r"\1", _REFERENCE.sub("", value)))
    return (int(found.group(1)), int(found.group(2))) if found else None


def _clean(value: str) -> str:
    """Plain text: references, templates, link markup and bold removed, spaces collapsed."""
    text = _REFERENCE.sub("", value)
    text = _LINK.sub(r"\1", text)
    while _TEMPLATE.search(text):
        text = _TEMPLATE.sub("", text)
    return " ".join(text.replace("'''", "").split())
