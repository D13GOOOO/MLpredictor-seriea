"""Tests for the squad features of each match (``seriea.context.squad``)."""

import pandas as pd
import pytest

from seriea.context.squad import SQUAD_COVARIATES, add_squad

PER_MATCH = 38

SQUADS = pd.DataFrame(
    {
        "season": ["2010-11"] * 3,
        "team": ["Genoa", "Inter", "Cesena"],
        "squad_lost": [3 / PER_MATCH, 0.0, float("nan")],
        "squad_new": [1 / PER_MATCH, 2 / PER_MATCH, 1 / PER_MATCH],
        "window_closes": pd.to_datetime(["2010-08-31"] * 3),
    }
)

MATCHES = pd.DataFrame(
    {
        "season": ["2009-10", "2010-11", "2010-11", "2010-11"],
        "date": pd.to_datetime(["2010-05-16", "2010-08-29", "2010-09-12", "2010-09-19"]),
        "home_team": ["Genoa", "Genoa", "Cesena", "Inter"],
        "away_team": ["Bari", "Inter", "Genoa", "Lecce"],
    }
)


def test_the_features_are_centred_on_the_season_s_median_club() -> None:
    """0 is a typical summer: Genoa lost 3 goals where the median club lost 1.5.

    Cesena's ``squad_lost`` is unknown (promoted), so it is 0; Lecce has no
    row at all, so both are 0.
    """
    table = add_squad(MATCHES, SQUADS)

    cesena_genoa = table.iloc[2]
    assert cesena_genoa["home_squad_lost"] == 0.0
    assert cesena_genoa["home_squad_new"] == pytest.approx(0.0)  # 1 goal, the median
    assert cesena_genoa["away_squad_lost"] == pytest.approx(1.5 / PER_MATCH)
    assert cesena_genoa["away_squad_new"] == pytest.approx(0.0)
    inter_lecce = table.iloc[3]
    assert inter_lecce["home_squad_lost"] == pytest.approx(-1.5 / PER_MATCH)
    assert inter_lecce["home_squad_new"] == pytest.approx(1 / PER_MATCH)
    assert inter_lecce[["away_squad_lost", "away_squad_new"]].tolist() == [0.0, 0.0]


def test_before_the_window_closes_nothing_is_known_yet() -> None:
    """Matches up to the window's last day, and of seasons without a table, get 0."""
    table = add_squad(MATCHES, SQUADS)

    columns = [f"{side}_{name}" for side in ("home", "away") for name in SQUAD_COVARIATES]
    assert (table.loc[[0, 1], columns] == 0.0).all().all()


def test_no_feature_looks_ahead() -> None:
    """Cutting the history short changes nothing already computed."""
    full = add_squad(MATCHES, SQUADS)

    for cut in (1, 2, 3):
        pd.testing.assert_frame_equal(add_squad(MATCHES.iloc[:cut], SQUADS), full.iloc[:cut])
