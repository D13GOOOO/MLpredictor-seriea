"""The table of line-ups: who was in each squad, and for how many minutes.

One row per player of the squad (bench included) of each side of each match::

    season, home_team, away_team, team, player, minutes

``player`` is the source's own number for him. The two sources below number
players differently, which does no harm: each season comes from one source
only, and players are only compared within a season.

* **The season in progress** comes from Highlightly
  (:mod:`seriea.data.highlightly`). Its free plan allows 100 requests a day and
  a match costs two, so :func:`update_lineups` asks for the latest matches
  first, stops at a limit and goes on at the next run. A match is downloaded
  once.
* **The seasons from 2013-14 to 2025-26** come from ``transfermarkt-datasets``,
  published under CC0 and stopped in July 2026. It is used **for research
  only** (``docs/sources.md``, decision 6): with it ``seriea evaluate`` can show
  what the line-ups would have been worth. A forecast of the current season
  never uses it. You download its three files yourself and
  :func:`import_research_lineups` reads them.

The table is saved as ``data/processed/lineups.parquet``.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

from seriea import config
from seriea.data import highlightly
from seriea.data.http import HttpClient, RateLimitError
from seriea.data.storage import write_bytes_atomic, write_parquet_atomic
from seriea.seasons import Season
from seriea.teams import canonical_team, canonical_teams

log = logging.getLogger(__name__)

KEY_VARIABLE = "HIGHLIGHTLY_KEY"
"""The environment variable holding the user's own key for Highlightly."""

MATCH_COLUMNS = ("season", "home_team", "away_team")
"""What identifies a match: in a season two teams meet once at each home."""

LINEUP_COLUMNS = (*MATCH_COLUMNS, "team", "player", "minutes")

MAX_REQUESTS = 90
"""How many requests one update may make: a little less than a day's quota."""

ANNOUNCED_BEFORE = timedelta(hours=2)
"""How long before a match it makes sense to ask for its squads: they are
published about an hour before, and every request counts."""

RESEARCH_FILES = ("games.csv.gz", "appearances.csv.gz", "game_lineups.csv.gz")
"""The files of ``transfermarkt-datasets`` that :func:`import_research_lineups` reads."""

_RESEARCH_LEAGUE = "IT1"


def lineups_path(data_dir: Path = config.DATA_DIR) -> Path:
    """Where the table is saved."""
    return config.processed_dir(data_dir) / "lineups.parquet"


def load_lineups(data_dir: Path = config.DATA_DIR) -> pd.DataFrame:
    """Read the table of line-ups.

    Raises:
        FileNotFoundError: If it was never built.
    """
    path = lineups_path(data_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} does not exist yet: set {KEY_VARIABLE} and run `seriea update`"
        )
    return pd.read_parquet(path)


def update_lineups(
    season: Season,
    key: str,
    *,
    data_dir: Path = config.DATA_DIR,
    client: HttpClient | None = None,
    max_requests: int = MAX_REQUESTS,
) -> pd.DataFrame:
    """Download the line-ups of ``season`` that are still missing, the latest first.

    Args:
        season: The season in progress.
        key: The user's key for Highlightly.
        data_dir: The root data folder (tests use a temporary one).
        client: The HTTP client to download with (tests pass a fake one).
        max_requests: How many requests to make at most.

    Returns:
        The whole table, as saved.
    """
    client = client or HttpClient()
    folder = config.raw_dir(data_dir) / "highlightly"
    left = max_requests
    played = []
    for page in highlightly.season_matches(client, season, key):
        left -= 1
        played += [match for match in page if match["state"]["description"] == "Finished"]
    played.sort(key=lambda match: match["date"], reverse=True)

    frames = []
    for number, match in enumerate(played):
        path = folder / f"{int(match['id'])}.json"
        if not path.exists():
            if left < 2:
                log.warning("Line-ups: %d matches left for the next run", len(played) - number)
                break
            left -= 2
            try:
                found = {
                    "lineups": highlightly.fetch(client, highlightly.lineups_url(match["id"]), key),
                    "events": highlightly.fetch(client, highlightly.events_url(match["id"]), key),
                }
            except RateLimitError:
                log.warning("Line-ups: today's quota is over, the next run will go on")
                break
            # Kept only when complete, so that a gap is asked for again.
            if not all(highlightly.match_minutes(**found).values()):
                log.warning("No line-ups yet for %s", _title(match))
                continue
            write_bytes_atomic(path, json.dumps(found).encode())
        frames.append(_match_rows(season, match, json.loads(path.read_bytes())))
    # After a stop, matches downloaded by earlier runs may still be on disk
    # but not in ``frames``: they are already in the saved table, which _save keeps.
    return _save(frames, data_dir)


def announced_squads(
    season: Season,
    key: str,
    *,
    now: datetime | None = None,
    client: HttpClient | None = None,
) -> pd.DataFrame:
    """The squads of the matches about to start, if they have been announced.

    It costs one request, plus one for each match that starts within
    :data:`ANNOUNCED_BEFORE`. Nothing is saved: the minutes, all 0 here, will
    only be known at the end, when :func:`update_lineups` downloads the match.

    Args:
        season: The season in progress.
        key: The user's key for Highlightly.
        now: The current time (tests use it to simulate a given moment).
        client: The HTTP client to download with (tests pass a fake one).

    Returns:
        Rows in the format of the table of line-ups; none for a match whose
        squads are not both out.
    """
    now = now or datetime.now(tz=UTC)
    client = client or HttpClient()
    frames = [_empty()]
    # Kick-offs are given in universal time, by which no match crosses midnight.
    for match in highlightly.fetch(client, highlightly.day_url(season, now.date()), key)["data"]:
        wait = datetime.fromisoformat(match["date"]) - now
        if not timedelta(0) < wait <= ANNOUNCED_BEFORE:
            continue
        found = highlightly.fetch(client, highlightly.lineups_url(match["id"]), key)
        if not all(highlightly.match_minutes(found, []).values()):
            log.warning("Squads not announced yet for %s", _title(match))
            continue
        rows = _match_rows(season, match, {"lineups": found, "events": []})
        frames.append(rows.assign(minutes=0.0))
    return pd.concat(frames, ignore_index=True)


def _title(match: dict[str, dict[str, str]]) -> str:
    """The two teams of a match, for messages."""
    return f"{match['homeTeam']['name']} - {match['awayTeam']['name']}"


def _match_rows(season: Season, match: dict[str, dict[str, str]], found: dict) -> pd.DataFrame:  # type: ignore[type-arg]
    """One match of Highlightly as rows of the table, with the project's team names."""
    home, away = (canonical_team(match[side]["name"]) for side in ("homeTeam", "awayTeam"))
    return pd.DataFrame(
        [
            (str(season), home, away, canonical_team(team), str(player), float(minutes))
            for team, players in highlightly.match_minutes(**found).items()
            for player, minutes in players.items()
        ],
        columns=list(LINEUP_COLUMNS),
    )


def import_research_lineups(folder: Path, *, data_dir: Path = config.DATA_DIR) -> pd.DataFrame:
    """Add Serie A's past line-ups from the files of ``transfermarkt-datasets``.

    Args:
        folder: Where :data:`RESEARCH_FILES` were downloaded.
        data_dir: The root data folder.

    Returns:
        The whole table, as saved.

    Raises:
        FileNotFoundError: If a file is not there.
    """
    for name in RESEARCH_FILES:
        if not (folder / name).exists():
            raise FileNotFoundError(f"{folder / name} does not exist: download it first")
    games, appearances, squads = (folder / name for name in RESEARCH_FILES)

    clubs = ["home_club_id", "away_club_id", "home_club_name", "away_club_name"]
    match = pd.read_csv(games, usecols=["game_id", "competition_id", "season", *clubs])
    match = match[match["competition_id"] == _RESEARCH_LEAGUE]
    in_league = match["game_id"]
    squad = pd.read_csv(squads, usecols=["game_id", "player_id", "club_id"])
    squad = squad[squad["game_id"].isin(in_league)].drop_duplicates(["game_id", "player_id"])
    minutes = pd.read_csv(
        appearances, usecols=["game_id", "player_id", "player_club_id", "minutes_played"]
    ).rename(columns={"player_club_id": "club_id"})
    # Minutes without a squad (2012-13) are left out: absences need the bench.
    minutes = minutes[minutes["game_id"].isin(squad["game_id"])]

    table = squad.merge(minutes, on=["game_id", "player_id", "club_id"], how="outer")
    table = table.merge(match, on="game_id")
    for side in ("home", "away"):
        table[f"{side}_team"] = canonical_teams(table[f"{side}_club_name"])
    at_home = table["club_id"] == table["home_club_id"]
    table["team"] = table["home_team"].where(at_home, table["away_team"])
    table["season"] = [str(Season(int(year))) for year in table["season"]]
    table["player"] = table["player_id"].astype(str)
    table["minutes"] = table["minutes_played"].fillna(0.0).astype(float)
    return _save([table[list(LINEUP_COLUMNS)]], data_dir)


def _save(frames: list[pd.DataFrame], data_dir: Path) -> pd.DataFrame:
    """Add ``frames`` to the saved table, in place of older rows of the same matches."""
    path = lineups_path(data_dir)
    new = pd.concat([_empty(), *frames], ignore_index=True)
    if path.exists():
        old = pd.read_parquet(path)
        keys = list(MATCH_COLUMNS)
        again = pd.MultiIndex.from_frame(old[keys]).isin(pd.MultiIndex.from_frame(new[keys]))
        new = pd.concat([old[~again], new], ignore_index=True)
    new = new.sort_values(
        [*MATCH_COLUMNS, "team", "minutes", "player"],
        ascending=[True, True, True, True, False, True],
        ignore_index=True,
    )
    write_parquet_atomic(new, path)
    return pd.read_parquet(path)


def _empty() -> pd.DataFrame:
    """A table with no rows, but with the right columns and types."""
    return pd.DataFrame(
        {name: pd.Series(dtype=float if name == "minutes" else str) for name in LINEUP_COLUMNS}
    )
