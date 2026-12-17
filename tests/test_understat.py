"""Tests for Understat's historical xG (``seriea.data.understat``).

Three areas are covered:

* **reading** an Understat page and turning its records into a clean table;
* **choosing** the best archived copy of a season among several candidates;
* **joining** the xG to the main match table, with the cross-checks between
  the two sources.

Everything runs on hand-made pages and a fake Internet Archive.
"""

from pathlib import Path

import pandas as pd
import pytest

from seriea.data import understat
from seriea.data.football_data import DataFormatError, parse_season_csv
from seriea.data.http import HttpClient
from seriea.data.validation import DataValidationError
from seriea.seasons import Season
from seriea.teams import UnknownTeamError
from tests.helpers import (
    NEW_FORMAT_CSV,
    FakeResponse,
    FakeSession,
    cdx_key,
    cdx_response,
    understat_page,
    understat_record,
)

SEASON = Season(2023)

# A complete two-team season: each side hosts the other once.
COMPLETE = [
    understat_record("1", "2023-08-19 18:30:00", "AC Milan", "Roma", (2, 1), (1.9, 0.7)),
    understat_record("2", "2024-01-14 20:45:00", "Roma", "AC Milan", (0, 0), (0.8, 1.1)),
]
# The same season seen in autumn: the return match is not played yet.
PARTIAL = [COMPLETE[0], understat_record("2", "2024-01-14 20:45:00", "Roma", "AC Milan", None)]
# A page showing a different season (2024-25).
OTHER_SEASON = [understat_record("9", "2024-08-20 18:30:00", "AC Milan", "Roma", (1, 0))]


# --- Reading a page ---------------------------------------------------------------------


def test_page_round_trip() -> None:
    """Records embedded and escaped the way Understat does are read back intact."""
    assert understat.parse_dates_data(understat_page(COMPLETE)) == COMPLETE


def test_page_without_data_is_rejected() -> None:
    """A page with no match data (the maintenance page, the 2026 layout) is a format error."""
    with pytest.raises(DataFormatError, match="datesData"):
        understat.parse_dates_data(b"<html>We will come back soon</html>")


def test_records_become_a_clean_table() -> None:
    """Only played matches are kept, with proper types and canonical team names."""
    table = understat.records_to_table(PARTIAL, SEASON)

    assert len(table) == 1
    row = table.iloc[0]
    assert (row["home_team"], row["away_team"]) == ("Milan", "Roma")  # "AC Milan" translated
    assert (row["home_goals"], row["away_goals"]) == (2, 1)
    assert row["home_xg"] == pytest.approx(1.9)
    assert row["date"] == pd.Timestamp("2023-08-19 18:30:00")


@pytest.mark.parametrize(
    ("field", "value"),
    [("xG", {"h": "nan", "a": "1.0"}), ("xG", {"h": "-0.5", "a": "1.0"}), ("goals", {"h": "x"})],
)
def test_malformed_records_are_rejected(field: str, value: dict[str, str]) -> None:
    """A missing, unreadable, negative or not-a-number value stops the season."""
    record = {**COMPLETE[0], field: value}
    with pytest.raises(DataFormatError):
        understat.records_to_table([record], SEASON)


def test_unknown_teams_are_rejected() -> None:
    """A team Understat names in a way we do not know stops the season, as in the main source."""
    record = understat_record("1", "2023-08-19 18:30:00", "Real Ostia", "Roma", (1, 0))
    with pytest.raises(UnknownTeamError, match="Real Ostia"):
        understat.records_to_table([record], SEASON)


# --- Choosing the best archived copy ---------------------------------------------------------


def archive(*copies: tuple[str, str, int, list[dict[str, object]] | None]) -> FakeSession:
    """A fake Internet Archive holding ``copies`` of Understat's pages.

    Each copy is ``(timestamp, page, stored length, records)``; ``page`` is
    ``"season"`` for the season's own page or ``"main"`` for the league page.
    ``records=None`` stands for a copy without data.
    """
    listings: dict[str, list[tuple[str, str, int]]] = {"season": [], "main": []}
    responses = {}
    for timestamp, page, length, records in copies:
        original = "https://" + understat.LEAGUE_PAGE + ("/2023" if page == "season" else "")
        listings[page].append((timestamp, original, length))
        body = understat_page(records) if records is not None else b"<html>no data</html>"
        responses[f"https://web.archive.org/web/{timestamp}id_/{original}"] = FakeResponse(
            200, body
        )
    responses[cdx_key(f"{understat.LEAGUE_PAGE}/2023")] = cdx_response(*listings["season"])
    responses[cdx_key(understat.LEAGUE_PAGE)] = cdx_response(*listings["main"])
    return FakeSession(responses)


def search(session: FakeSession) -> understat.SeasonXg:
    """Run the search for 2023-24 against the fake Archive ``session``."""
    return understat.find_season(SEASON, HttpClient(session=session, min_interval=0))  # type: ignore[arg-type]


def test_prefers_a_complete_copy_and_skips_tiny_ones() -> None:
    """The complete copy wins; copies too small to hold data are never even downloaded."""
    session = archive(
        ("20260101000000", "season", 5_000, None),  # 2026 layout: no data
        ("20240908000000", "season", 150_000, COMPLETE),
        ("20231101000000", "main", 90_000, PARTIAL),
    )

    found = search(session)

    assert found.complete
    assert found.source_url is not None and "20240908000000" in found.source_url
    assert not any("20260101000000" in url for url in session.requested)


def test_ignores_copies_of_another_season_and_keeps_the_fullest() -> None:
    """Content decides: a copy showing 2024-25 is ignored; the partial copy is the best left."""
    session = archive(
        ("20240901000000", "main", 60_000, OTHER_SEASON),
        ("20231101000000", "main", 90_000, PARTIAL),
        ("20230901000000", "main", 30_000, None),
    )

    found = search(session)

    assert found.played == 1
    assert not found.complete
    assert found.source_url is not None and "20231101000000" in found.source_url


def test_no_usable_copy_gives_empty_result() -> None:
    """When the Archive holds nothing usable, the result is empty rather than an error."""
    found = search(archive())
    assert found.source_url is None
    assert found.records == []


def test_result_is_cached(tmp_path: Path) -> None:
    """The search runs once; later calls read the saved file, unless asked to refresh."""
    session = archive(("20240908000000", "season", 150_000, COMPLETE))
    client = HttpClient(session=session, min_interval=0)  # type: ignore[arg-type]

    first = understat.fetch_season(SEASON, client, tmp_path)
    requests_after_first = len(session.requested)
    second = understat.fetch_season(SEASON, client, tmp_path)

    assert second == first
    assert len(session.requested) == requests_after_first
    understat.fetch_season(SEASON, client, tmp_path, refresh=True)
    assert len(session.requested) > requests_after_first


# --- Joining with the main table -------------------------------------------------------------


@pytest.fixture
def matches() -> pd.DataFrame:
    """The main table sample: Inter-Monza 4-1 and Juventus-Napoli 1-1, in 2026-27."""
    return parse_season_csv(NEW_FORMAT_CSV, Season(2026))


def xg_table(*rows: tuple[str, str, tuple[int, int]]) -> pd.DataFrame:
    """An Understat table for 2026-27 with the given ``(home, away, score)`` matches."""
    records = [
        understat_record(str(i), "2026-08-22 18:30:00", home, away, score, (1.5, 0.5))
        for i, (home, away, score) in enumerate(rows)
    ]
    return understat.records_to_table(records, Season(2026))


def test_attaches_xg_to_the_right_matches(matches: pd.DataFrame) -> None:
    """xG lands on the matching row; matches without Understat data stay empty."""
    result = understat.attach_xg(matches, xg_table(("Inter", "Monza", (4, 1))))

    assert list(result["match_id"]) == list(matches["match_id"])  # same rows, same order
    assert result.loc[0, "home_xg_understat"] == pytest.approx(1.5)
    assert pd.isna(result.loc[1, "home_xg_understat"])


def test_match_missing_from_main_table_is_an_error(matches: pd.DataFrame) -> None:
    """Every Understat match must exist in the main table: otherwise one source is wrong."""
    with pytest.raises(DataValidationError, match="missing from football-data"):
        understat.attach_xg(matches, xg_table(("Roma", "Lazio", (1, 0))))


def test_different_scores_are_an_error(matches: pd.DataFrame) -> None:
    """If the two sources disagree on a score, one of them is wrong: stop."""
    with pytest.raises(DataValidationError, match="disagree on the score"):
        understat.attach_xg(matches, xg_table(("Inter", "Monza", (2, 1))))


def test_documented_score_difference_is_accepted(
    matches: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A difference listed in KNOWN_SCORE_DIFFERENCES (e.g. an awarded match) is allowed."""
    monkeypatch.setitem(understat.KNOWN_SCORE_DIFFERENCES, "2627-inter-monza", "awarded")
    result = understat.attach_xg(matches, xg_table(("Inter", "Monza", (2, 1))))
    assert result.loc[0, "home_xg_understat"] == pytest.approx(1.5)
