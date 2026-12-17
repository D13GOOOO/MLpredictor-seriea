"""Tests for canonical team names (``seriea.teams``)."""

import pytest

from seriea.teams import UnknownTeamError, canonical_team, canonical_teams


def test_canonical_and_alias_names_are_translated() -> None:
    """Canonical names pass through (spaces trimmed), aliases become canonical."""
    assert canonical_team(" Inter ") == "Inter"
    assert canonical_team("AC Milan") == "Milan"
    assert canonical_teams(["Parma Calcio 1913", "Roma", "SPAL 2013"]) == ["Parma", "Roma", "Spal"]


def test_all_unknown_names_are_reported_together() -> None:
    """Every unknown name appears in a single error, each once, so they can all be fixed at once."""
    with pytest.raises(UnknownTeamError) as error:
        canonical_teams(["Inter", "Real Ostia", "Atletico Mars", "Real Ostia"])
    assert error.value.names == ["Atletico Mars", "Real Ostia"]
