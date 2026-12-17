"""Serie A seasons, such as ``2025-26``.

A football season straddles two calendar years: Serie A 2025-26 starts in
August 2025 and ends in May 2026. Different places write it differently: we
show ``2025-26`` to people, football-data.co.uk puts ``2526`` in its web
addresses, and someone typing on the command line may write ``2025/26``.

To keep all these formats in one place, the rest of the project never passes
seasons around as strings. It uses the :class:`Season` type defined here, which
stores only the starting year and can produce or read any of the formats.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

_SEASON_START_MONTH = 7
"""Month (July) used as the boundary between seasons.

Serie A starts in August and ends in May or June, so July is the natural gap:
a date from July onwards belongs to the season starting that year, an earlier
date to the season that started the year before.
"""

_LABEL_PATTERN = re.compile(r"^(\d{4})(?:[-/](\d{2}|\d{4}))?$")
"""Accepted ways of typing a season: four digits for the start year, optionally
followed by ``-`` or ``/`` and the end year in two or four digits."""


@dataclass(frozen=True, order=True)
class Season:
    """A Serie A season, identified by the year it starts in.

    ``Season(2025)`` is the 2025-26 season. The object is *frozen* (it cannot be
    changed after creation), and seasons can be compared and sorted
    chronologically: ``Season(2024) < Season(2025)`` is true.

    Attributes:
        start_year: The calendar year in which the season starts.
    """

    start_year: int

    def __post_init__(self) -> None:
        """Reject years that cannot be right, to catch typos such as ``Season(225)``."""
        if not 1900 <= self.start_year <= 2100:
            raise ValueError(f"Implausible season start year: {self.start_year}")

    # --- Formats -------------------------------------------------------------

    @property
    def end_year(self) -> int:
        """The calendar year in which the season ends: ``Season(2025).end_year == 2026``."""
        return self.start_year + 1

    @property
    def label(self) -> str:
        """The form shown to people: ``"2025-26"``.

        ``% 100`` keeps the last two digits of the end year, and ``:02d`` pads
        them with a zero when needed, so 1999-2000 becomes ``"1999-00"``.
        """
        return f"{self.start_year}-{self.end_year % 100:02d}"

    @property
    def code(self) -> str:
        """The four-digit form used in football-data.co.uk addresses: ``"2526"``."""
        return f"{self.start_year % 100:02d}{self.end_year % 100:02d}"

    def __str__(self) -> str:
        """Printing a season shows its label, e.g. in messages: ``"2025-26"``."""
        return self.label

    # --- Dates ---------------------------------------------------------------

    @property
    def first_possible_date(self) -> date:
        """The earliest date on which a match of this season could be played: 1 July."""
        return date(self.start_year, _SEASON_START_MONTH, 1)

    @property
    def last_possible_date(self) -> date:
        """The latest date on which a match of this season could be played: 31 August.

        One would expect the end of June, but the 2019-20 season was suspended
        for months because of COVID-19 and its last round was played on
        2 August 2020. Allowing the whole of August covers that case. The next
        season can start before that date, so the windows of two consecutive
        seasons overlap a little; that is fine, because these dates are only
        used for sanity checks, never to decide which season a match is in.
        """
        return date(self.end_year, 8, 31)

    # --- Constructors --------------------------------------------------------

    @classmethod
    def parse(cls, text: str) -> Season:
        """Read a season from text.

        Accepted spellings: ``"2025-26"``, ``"2025/26"``, ``"2025-2026"`` and
        ``"2025"`` (the start year alone). Surrounding spaces are ignored.

        Raises:
            ValueError: If the text is not a season, including when the second
                year does not follow the first (``"2025-27"``).
        """
        match = _LABEL_PATTERN.match(text.strip())
        if match is None:
            raise ValueError(f"Not a season: {text!r} (expected e.g. '2025-26')")
        season = cls(int(match.group(1)))
        end = match.group(2)  # None when only the start year was given
        if end is not None and int(end) not in (season.end_year, season.end_year % 100):
            raise ValueError(f"Not a season: {text!r} (the second year must follow the first)")
        return season

    @classmethod
    def containing(cls, day: date) -> Season:
        """Return the season that a match played on ``day`` belongs to.

        Uses the July boundary described above: 30 June 2026 is in 2025-26,
        1 July 2026 is in 2026-27.
        """
        start = day.year if day.month >= _SEASON_START_MONTH else day.year - 1
        return cls(start)

    @classmethod
    def current(cls) -> Season:
        """Return the season in progress today (in July, the one about to start)."""
        return cls.containing(date.today())

    @staticmethod
    def span(first: Season, last: Season) -> list[Season]:
        """Return all seasons from ``first`` to ``last``, both included, in order.

        Raises:
            ValueError: If ``first`` comes after ``last``.
        """
        if first > last:
            raise ValueError(f"First season {first} comes after last season {last}")
        return [Season(year) for year in range(first.start_year, last.start_year + 1)]
