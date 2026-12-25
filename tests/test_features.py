"""Tests for the feature table (``seriea.features.table``).

The most important test here is the one against look-ahead. Cutting the
history short, as the older tests do, shows whether a feature uses *later*
matches, but not whether it uses the result of the match itself, which is
there in both tables. So here everything that happened from a certain day on
is replaced with nonsense: no feature up to that day may notice.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from seriea.context import travel
from seriea.evaluation.backtest import POST_MATCH_COLUMNS
from seriea.features import table as feature_table
from seriea.features.table import (
    GROUPS,
    FeatureGroup,
    Moment,
    Sources,
    StaleFeaturesError,
    build_features,
    columns_looking_ahead,
    coverage,
    load_features,
    save_features,
)
from seriea.models.past_odds import PastOddsModel
from seriea.models.poisson import GOAL_COLUMNS
from tests.helpers import synthetic_league, synthetic_stadiums


@pytest.fixture(autouse=True)
def stadiums(monkeypatch: pytest.MonkeyPatch) -> None:
    """The made-up teams need a stadium for the travel feature."""
    monkeypatch.setattr(travel, "STADIUMS", synthetic_stadiums())


@pytest.fixture(scope="module")
def matches() -> pd.DataFrame:
    """Three seasons with shots, and xG in the second half of them."""
    table = synthetic_league(seasons=3)
    rng = np.random.default_rng(5)
    for side in ("home", "away"):
        table[f"{side}_shots_on_target"] = pd.array(rng.integers(1, 9, len(table)), dtype="Int64")
        table[f"{side}_xg_understat"] = rng.uniform(0.3, 2.5, len(table))
        table.loc[: len(table) // 2, f"{side}_xg_understat"] = np.nan
    return table.astype({"home_goals": "Int64", "away_goals": "Int64"})


@pytest.fixture(scope="module")
def sources(matches: pd.DataFrame) -> Sources:
    """A little of everything: weather, cup matches, summer transfers and line-ups."""
    rng = np.random.default_rng(6)
    first, last = matches["home_team"].iloc[0], matches["season"].iloc[-1]
    squads = [
        (season, home, away, team, f"{team} {number}", float(rng.integers(0, 91)))
        for season, home, away in matches[["season", "home_team", "away_team"]].itertuples(
            index=False
        )
        for team in (home, away)
        for number in rng.choice(22, 18, replace=False)
    ]
    return Sources(
        weather=pd.DataFrame(
            {
                "match_id": matches["match_id"],
                "temperature_max": rng.uniform(0, 35, len(matches)),
                "precipitation": rng.uniform(0, 20, len(matches)),
                "wind_max": rng.uniform(0, 50, len(matches)),
            }
        ),
        cups=pd.DataFrame(
            {
                "date": matches["date"].iloc[[10, 35]] + pd.Timedelta(days=1),
                "competition": "Coppa Italia",
                "home_team": first,
                "away_team": "Foreign club",
            }
        ),
        squads=pd.DataFrame(
            {
                "season": [last],
                "team": [first],
                "squad_lost": [0.1],
                "squad_new": [0.05],
                "window_closes": pd.to_datetime([f"{last[:4]}-08-31"]),
            }
        ),
        lineups=pd.DataFrame(
            squads, columns=["season", "home_team", "away_team", "team", "player", "minutes"]
        ),
    )


@pytest.fixture(scope="module")
def features(matches: pd.DataFrame, sources: Sources) -> pd.DataFrame:
    """The whole feature table, built once: the models' columns take a few seconds."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(travel, "STADIUMS", synthetic_stadiums())
        return build_features(matches, sources)


def test_the_table_has_every_column_of_every_group(
    matches: pd.DataFrame, features: pd.DataFrame
) -> None:
    """One row per match, the columns of the groups in order, and each known at least once."""
    assert list(features) == [column for group in GROUPS.values() for column in group.columns]
    assert features.index.equals(matches.index)
    assert not features.columns.duplicated().any()
    assert features.notna().any().all()


def test_nothing_that_happens_in_a_match_is_in_the_table(features: pd.DataFrame) -> None:
    """No score, no statistic, and not the match's own odds."""
    assert not features.columns.isin(POST_MATCH_COLUMNS).any()
    odds = features.columns[features.columns.str.contains("odds_")]
    assert all("past_odds" in column for column in odds)


@pytest.mark.parametrize("row", [25, 50, 85])
def test_no_feature_looks_ahead(
    matches: pd.DataFrame, sources: Sources, features: pd.DataFrame, row: int
) -> None:
    """Nonsense from the day of a match onwards changes nothing up to that day."""
    day = matches["date"].iloc[row]
    assert columns_looking_ahead(matches, sources, day, features) == []


@pytest.mark.parametrize(
    "column", ["home_goals", "odds_avg_home", "home_shots_on_target", "home_xg_understat"]
)
def test_a_feature_that_looks_ahead_is_caught(
    matches: pd.DataFrame, monkeypatch: pytest.MonkeyPatch, column: str
) -> None:
    """The check works: a group that copies something of the match itself does not pass."""
    leak = FeatureGroup(("leak",), lambda table, _: table.assign(leak=table[column]), "a leak")
    monkeypatch.setattr(feature_table, "GROUPS", {"leak": leak})
    built = build_features(matches, Sources())
    day = matches["date"].iloc[50]
    assert columns_looking_ahead(matches, Sources(), day, built) == ["leak"]


def test_a_feature_that_reads_later_matches_is_caught(
    matches: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other kind of look-ahead: an average over the whole table, future included."""

    def average(table: pd.DataFrame, _: Sources) -> pd.DataFrame:
        return table.assign(leak=float(table["home_goals"].mean()))

    monkeypatch.setattr(
        feature_table, "GROUPS", {"leak": FeatureGroup(("leak",), average, "a leak")}
    )
    built = build_features(matches, Sources())
    assert columns_looking_ahead(matches, Sources(), matches["date"].iloc[50], built) == ["leak"]


def test_who_played_is_only_for_the_groups_of_the_last_hour(
    matches: pd.DataFrame, sources: Sources, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Calling today's squads known days before is caught too."""
    today = GROUPS["missing_today"]
    wrong = FeatureGroup(today.columns, today.build, today.about, Moment.DAYS_BEFORE, "lineups")
    monkeypatch.setattr(feature_table, "GROUPS", {"missing_today": wrong})
    built = build_features(matches, sources)
    day = matches["date"].iloc[85]
    assert columns_looking_ahead(matches, sources, day, built)


def test_a_match_still_to_be_played_gets_the_features_of_the_backtest(
    matches: pd.DataFrame, sources: Sources, features: pd.DataFrame
) -> None:
    """The same row, whether the match has been played or not: only then are the two alike.

    The matches to come are those of the last week, as in a real table: the
    results of the weeks before are always known.
    """
    monday = matches["date"].iloc[-1] - pd.Timedelta(days=matches["date"].iloc[-1].day_of_week)
    first = matches.index[matches["date"] >= monday][0]
    unknown = matches.columns[
        matches.columns.isin(POST_MATCH_COLUMNS) | matches.columns.str.startswith("odds_")
    ]
    coming = matches.copy()
    coming.loc[first:, unknown] = pd.NA
    built = build_features(coming, sources)
    # Up to the first of them: any other may also lack the result of a match of its sides.
    pd.testing.assert_frame_equal(built.loc[:first], features.loc[:first])


def test_the_models_columns_are_their_forecasts(
    matches: pd.DataFrame, features: pd.DataFrame
) -> None:
    """The expected goals beside a match are exactly those the model would use."""
    expected = PastOddsModel().add_features(matches)[GOAL_COLUMNS]
    ours = features[["home_past_odds_goals", "away_past_odds_goals"]]
    np.testing.assert_array_equal(ours.to_numpy(), expected.to_numpy())


def test_groups_without_their_source_are_left_out_unless_asked_for(matches: pd.DataFrame) -> None:
    """Other leagues have no line-ups or cup table: what is left can still be built."""
    groups = [name for name, group in GROUPS.items() if group.needs is None]
    only = build_features(matches, Sources(), groups=["elo", "form"])
    assert list(only) == [*GROUPS["elo"].columns, *GROUPS["form"].columns]
    assert "missing" not in groups
    assert Sources().available_groups() == groups
    with pytest.raises(ValueError, match="lineups"):
        build_features(matches, Sources(), groups=["missing"])
    with pytest.raises(ValueError, match="Unknown"):
        build_features(matches, Sources(), groups=["horoscope"])


def test_the_coverage_is_the_share_of_known_values() -> None:
    """By group and season, over all the columns of the group."""
    matches = pd.DataFrame({"season": ["2010-11", "2010-11", "2011-12"]})
    built = pd.DataFrame({"home_elo": [1.0, np.nan, 1.0], "away_elo": [1.0, 1.0, 1.0]})
    found = coverage(matches, built)
    assert found.loc["elo", "2010-11"] == pytest.approx(0.75)
    assert found.loc["elo", "2011-12"] == pytest.approx(1.0)
    assert list(found.index) == ["elo"]


# --- Saving and loading ------------------------------------------------------------------


def _saved(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Three matches and two of their features, saved in ``folder``."""
    matches = pd.DataFrame({"match_id": ["a", "b", "c"]}, index=[4, 5, 6])
    built = pd.DataFrame({"home_elo": [1.0, np.nan, 3.0]}, index=matches.index)
    save_features(matches, built, folder)
    return matches, built


def test_the_saved_table_comes_back_beside_the_same_matches(tmp_path: Path) -> None:
    """Whatever matches are asked for, and in any order: they are found by their id."""
    matches, built = _saved(tmp_path)
    pd.testing.assert_frame_equal(load_features(matches, tmp_path), built)
    some = matches.iloc[[2, 0]]
    pd.testing.assert_frame_equal(load_features(some, tmp_path), built.loc[some.index])


def test_features_never_built_or_out_of_date_are_refused(tmp_path: Path) -> None:
    """An old table would silently lack the last matches, or their corrections."""
    with pytest.raises(FileNotFoundError, match="seriea features"):
        load_features(pd.DataFrame({"match_id": ["a"]}), tmp_path)

    matches, _ = _saved(tmp_path)
    more = pd.DataFrame({"match_id": [*matches["match_id"], "d"]})
    with pytest.raises(StaleFeaturesError, match="seriea features"):
        load_features(more, tmp_path)

    newer = tmp_path / "processed" / "matches.parquet"
    newer.write_bytes(b"")
    later = (tmp_path / "processed" / "features.parquet").stat().st_mtime + 10
    os.utime(newer, (later, later))
    with pytest.raises(StaleFeaturesError, match="matches"):
        load_features(matches, tmp_path)
