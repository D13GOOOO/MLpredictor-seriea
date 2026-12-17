"""Tests for the ``Season`` type (``seriea.seasons``).

Seasons are used everywhere, from download addresses to validation, so a
mistake here (a wrong two-digit code, a wrong boundary date) would spread
through the whole project.
"""

from datetime import date

import pytest

from seriea.seasons import Season


def test_formats() -> None:
    """Label and code come out right, including across the turn of the century."""
    season = Season(2025)
    assert season.label == "2025-26"
    assert season.code == "2526"
    assert str(season) == "2025-26"
    assert Season(1999).code == "9900"
    assert Season(1999).label == "1999-00"


@pytest.mark.parametrize("text", ["2025-26", "2025/26", "2025-2026", "2025", " 2025-26 "])
def test_parse_accepts_common_spellings(text: str) -> None:
    """All the usual ways of writing a season are understood."""
    assert Season.parse(text) == Season(2025)


@pytest.mark.parametrize("text", ["2025-27", "25-26", "season", "", "2025-2027"])
def test_parse_rejects_invalid_text(text: str) -> None:
    """Text that is not a season, or whose two years do not follow, is rejected."""
    with pytest.raises(ValueError):
        Season.parse(text)


def test_containing_uses_july_as_boundary() -> None:
    """30 June still belongs to the old season, 1 July to the new one."""
    assert Season.containing(date(2026, 6, 30)) == Season(2025)
    assert Season.containing(date(2026, 7, 1)) == Season(2026)
    assert Season.containing(date(2026, 12, 17)) == Season(2026)


def test_span_includes_both_ends() -> None:
    """A range of seasons includes its first and last season, and must go forwards."""
    assert Season.span(Season(2023), Season(2025)) == [Season(2023), Season(2024), Season(2025)]
    with pytest.raises(ValueError):
        Season.span(Season(2025), Season(2023))


def test_covid_season_window_reaches_august() -> None:
    """2019-20 ended on 2 August 2020; that date must be inside the season's window."""
    assert Season(2019).last_possible_date >= date(2020, 8, 2)
