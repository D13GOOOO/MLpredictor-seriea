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

import logging
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd

from seriea.data.http import HttpClient, NotFoundError
from seriea.data.storage import cache_is_fresh, write_bytes_atomic
from seriea.seasons import Season

log = logging.getLogger(__name__)

HOST = "en.wikipedia.org"
WIKIPEDIA_URL = f"https://{HOST}/w/index.php"

MAX_CACHE_AGE = timedelta(hours=6)
"""How long the copy of an article of the running season is reused."""

MAX_REDIRECTS = 3
"""How many Wikipedia redirects in a row are followed."""

BOX_COLUMNS = ["date", "home_team", "away_team", "home_goals", "away_goals"]
"""The columns of the table :func:`parse_match_boxes` returns."""

_BOX_START = re.compile(r"\{\{\s*(?:#invoke:\s*)?football ?box", re.IGNORECASE)
_REDIRECT = re.compile(r"#REDIRECT\s*\[\[([^\]#|]+)", re.IGNORECASE)
_START_DATE = re.compile(
    r"\{\{\s*start date\s*\|\s*(\d{4})\s*\|\s*(\d{1,2})\s*\|\s*(\d{1,2})", re.IGNORECASE
)
_LINK = re.compile(r"\[\[(?:[^\]|]*\|)?([^\]|]*)\]\]")
_TEMPLATE = re.compile(r"\{\{[^{}]*\}\}")
_REFERENCE = re.compile(r"<ref[^>/]*/>|<ref[^>]*>.*?</ref>", re.DOTALL)
_SCORE = re.compile(r"(?<!\d)(\d{1,2})\s*[–—-]\s*(\d{1,2})(?!\d)")
_PLAIN_DATE_FORMATS = ("%d %B %Y", "%B %d, %Y", "%B %d %Y", "%Y-%m-%d", "%d %b %Y", "%b %d, %Y")


# --- Downloading ---------------------------------------------------------------------


def page_url(title: str) -> str:
    """The address of the raw wikitext of the article called ``title``."""
    return f"{WIKIPEDIA_URL}?{urlencode({'title': title, 'action': 'raw'})}"


def cached_path(title: str, raw_dir: Path) -> Path:
    """Where the copy of the article ``title`` is kept (a file name safe on every system)."""
    safe = re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_")
    return raw_dir / "wikipedia" / f"{safe}.txt"


def fetch_page(
    title: str,
    season: Season,
    client: HttpClient,
    raw_dir: Path,
    *,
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
        refresh: If true, ignore the saved copy.
        now: The current time (tests use it to simulate a given date).

    Returns:
        The article's wikitext, or an empty string if there is no such
        article (an absence is cached too, like a page).

    Raises:
        DownloadError: If Wikipedia cannot be reached.
    """
    now = now or datetime.now(tz=UTC)
    path = cached_path(title, raw_dir)
    if path.exists() and not refresh and cache_is_fresh(path, season, now, MAX_CACHE_AGE):
        return path.read_text(encoding="utf-8")

    log.info("Downloading %r from Wikipedia", title)
    text = _download(title, client)
    write_bytes_atomic(path, text.encode("utf-8"))
    return text


def _download(title: str, client: HttpClient) -> str:
    """Download an article's wikitext, following Wikipedia's own redirects."""
    for _ in range(MAX_REDIRECTS + 1):
        try:
            text = client.get_bytes(page_url(title)).decode("utf-8")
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
    starts = [match.start() for match in _BOX_START.finditer(text)]
    for start, end in zip(starts, [*starts[1:], len(text)], strict=False):
        fields = _fields(text[start:end])
        day = _date(fields.get("date", ""))
        home, away = _team(fields.get("team1", "")), _team(fields.get("team2", ""))
        if day is None or not home or not away:
            log.debug("Skipping a football box without a readable date or teams")
            continue
        goals = _score(fields.get("score", ""))
        rows.append(
            {
                "date": day,
                "home_team": home,
                "away_team": away,
                "home_goals": goals[0] if goals else None,
                "away_goals": goals[1] if goals else None,
            }
        )
    table = pd.DataFrame(rows, columns=BOX_COLUMNS)
    table["date"] = pd.to_datetime(table["date"])
    for column in ("home_goals", "away_goals"):
        table[column] = table[column].astype("Int64")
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
        if equals and re.fullmatch(r"\s*[A-Za-z0-9_]+\s*", name):
            fields[name.strip().lower()] = value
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
