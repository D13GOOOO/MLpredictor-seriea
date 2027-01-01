"""Tests for the sealed final check (``seriea.evaluation.holdout``).

The matches played from January 2027 onwards are kept out of every
evaluation and tuning, so that the final model can be judged on matches no
choice was based on. These tests make sure the seal holds, including in the
commands people actually run.
"""

import pandas as pd
import pytest

from seriea import cli
from seriea.evaluation import holdout
from seriea.evaluation.holdout import HOLDOUT_START, seal
from tests.helpers import synthetic_league


@pytest.fixture(autouse=True)
def no_saved_lineups(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tests must not depend on the line-ups saved on this computer."""

    def missing() -> pd.DataFrame:
        raise FileNotFoundError("no line-ups")

    monkeypatch.setattr(cli, "load_lineups", missing)


def test_seal_keeps_only_the_matches_before_the_start() -> None:
    """Matches on the start date or later are left out; earlier ones are all kept."""
    matches = synthetic_league(seasons=2)
    start = pd.Timestamp("2011-01-01")

    sealed = seal(matches, start)

    assert (sealed["date"] < start).all()
    assert len(sealed) == (matches["date"] < start).sum()
    pd.testing.assert_frame_equal(sealed, matches[matches["date"] < start])


def test_the_seal_starts_in_january_2027() -> None:
    """The date announced in the README; by default it changes nothing for older data."""
    assert pd.Timestamp("2027-01-01") == HOLDOUT_START
    matches = synthetic_league(seasons=2)  # 2010-11 and 2011-12
    assert len(seal(matches)) == len(matches)


def test_evaluate_leaves_the_sealed_matches_out(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``seriea evaluate`` never scores a sealed match, and says how many it left out."""
    matches = synthetic_league(seasons=3)
    monkeypatch.setattr(cli, "load_matches", lambda: matches)
    monkeypatch.setattr(holdout, "HOLDOUT_START", pd.Timestamp("2012-01-01"))
    sealed = int((matches["date"] >= pd.Timestamp("2012-01-01")).sum())

    assert cli.main(["evaluate", "--from", "2011-12"]) == 0

    output = capsys.readouterr().out
    assert f"{sealed} matches from 1 January 2012 onwards are sealed" in output
    in_season = matches[(matches["season"] == "2011-12") & (matches["date"] < "2012-01-01")]
    assert f"{len(in_season)} matches forecast by every model" in output


def test_tuning_leaves_the_sealed_matches_out(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The tuning commands respect the seal too: a sealed season cannot even be asked for."""
    monkeypatch.setattr(cli, "load_matches", lambda: synthetic_league(seasons=3))
    monkeypatch.setattr(holdout, "HOLDOUT_START", pd.Timestamp("2012-07-01"))
    monkeypatch.setattr(cli, "DEFAULT_GRID", {"k_factor": (15.0,)})

    assert cli.main(["tune-elo", "--from", "2012-13", "--to", "2012-13"]) == 1
    assert cli.main(["tune-elo", "--from", "2011-12", "--to", "2011-12"]) == 0
    assert "sealed" in capsys.readouterr().out
