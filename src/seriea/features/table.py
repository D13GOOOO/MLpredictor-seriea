"""The feature table: which numbers describe a match, when they are known, and where they are kept.

**The groups.** :data:`GROUPS` is the list of everything the table holds.
Each group says which columns it has, how to compute them, what they are, the
extra table it needs, if any, and the **moment** from which it is known. The
rest of this module works on the list without knowing what is in it, so a new
kind of information is one more entry there.

**The moments.** "Known before kick-off" is not precise enough. The squads of
a match are published an hour before it: a forecast made on Friday that used
them would look better in the backtest than it could ever be in life. So
every group belongs to a :class:`Moment`, and whoever reads the table picks
the groups that suit the forecast to be made.

**No look-ahead, checked for every column.** :func:`columns_looking_ahead`
does not trust anybody's word. It takes a day, replaces with nonsense
everything that happened from that day on (scores, statistics, odds, minutes
played), builds the table again, and lists the columns that changed for the
matches up to that day. There must be none. It runs in the tests on a made-up
league, and on the real table with ``seriea features --check``.

**What is not in the table.** The odds of the match itself: they are the
benchmark, and a model that reads them is no longer comparable with it
(``docs/market.md``). And the result: the saved file holds the features alone,
to be put beside the matches when needed.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np
import pandas as pd

from seriea import config
from seriea.context.absences import MISSING_COLUMNS, add_absences
from seriea.context.fixtures import add_fixtures
from seriea.context.schedule import add_rest
from seriea.context.squad import add_squad
from seriea.context.standings import STANDINGS_COLUMNS, add_standings
from seriea.context.travel import add_travel
from seriea.context.weather import add_weather
from seriea.data.cups import cups_path, load_cup_matches
from seriea.data.lineups import lineups_path, load_lineups
from seriea.data.pipeline import matches_path
from seriea.data.squads import load_squads, squads_path
from seriea.data.storage import write_parquet_atomic
from seriea.data.weather import load_weather, weather_path
from seriea.evaluation.backtest import POST_MATCH_COLUMNS
from seriea.features.history import add_chances, add_form, add_surprise, add_venue
from seriea.models.dixon_coles import RHO_COLUMN
from seriea.models.past_odds import PastOddsModel, priced_goals
from seriea.models.poisson import GOAL_COLUMNS, PoissonModel
from seriea.models.two_speed import TwoSpeedModel
from seriea.ratings.elo import compute_elo

FEATURES_FILE_NAME = "features.parquet"

CHECK_MARGIN = pd.Timedelta(days=28)
"""How many days after the one being checked are kept, all nonsense: a feature
that looks further ahead than this notices that the rest is gone."""


CHECK_SEASONS = ("2010-11", "2019-20")
"""Two of the seasons in which ``seriea features --check`` looks for look-ahead;
the third is the latest. In the first only the goals and the shots are known,
in the second everything is."""


class StaleFeaturesError(ValueError):
    """The saved features are older than the data they come from."""


class Moment(StrEnum):
    """From when a group of features is known."""

    DAYS_BEFORE = "days before"
    """As soon as each side has played its previous match."""

    HOUR_BEFORE = "an hour before"
    """Once the squads are published."""

    MATCH_DAY = "match day"
    """Observed on the day. Before the match only a forecast of it exists."""


@dataclass(frozen=True)
class Sources:
    """The tables, besides that of the matches, that some features come from.

    Each may be missing (``None``): the groups that need it are then left out.

    Attributes:
        weather: The weather of each match (:mod:`seriea.data.weather`).
        cups: The matches in other competitions (:mod:`seriea.data.cups`).
        squads: The summer squad changes (:mod:`seriea.data.squads`).
        lineups: The players of each squad and their minutes
            (:mod:`seriea.data.lineups`).
    """

    weather: pd.DataFrame | None = None
    cups: pd.DataFrame | None = None
    squads: pd.DataFrame | None = None
    lineups: pd.DataFrame | None = None

    def table(self, name: str) -> pd.DataFrame:
        """One of the tables, by name.

        Raises:
            ValueError: If it is missing.
        """
        found: pd.DataFrame | None = getattr(self, name)
        if found is None:
            raise ValueError(f"The table of the {name} is needed and was not given")
        return found

    def available_groups(self) -> list[str]:
        """The groups of :data:`GROUPS` that can be built from these tables."""
        return [
            name
            for name, group in GROUPS.items()
            if group.needs is None or getattr(self, group.needs) is not None
        ]


@dataclass(frozen=True)
class FeatureGroup:
    """Some columns that describe the same thing.

    Attributes:
        columns: The names of the columns.
        build: From the match table and the other sources to a table that
            has, for the same matches, the columns (and any others, ignored).
        about: What they are, in a few words.
        known: From when.
        needs: Which of the :class:`Sources` they come from; ``None`` if the
            match table is enough.
    """

    columns: tuple[str, ...]
    build: Callable[[pd.DataFrame, Sources], pd.DataFrame]
    about: str
    known: Moment = Moment.DAYS_BEFORE
    needs: str | None = None


def _both(*names: str) -> tuple[str, ...]:
    """The columns of both sides: ``home_<name>``, ``away_<name>``, name by name."""
    return tuple(f"{side}_{name}" for name in names for side in ("home", "away"))


def _model_group(model: type[PoissonModel], about: str) -> FeatureGroup:
    """The pre-match output of a goals model, under the model's own name.

    That is, the goals it expects from both sides and its ``rho``: all it takes
    to work out the probability of every result, as the model does.
    """
    prefix = model.name.replace("-", "_")
    columns = (*_both(f"{prefix}_goals"), f"{prefix}_rho")

    def build(matches: pd.DataFrame, _: Sources) -> pd.DataFrame:
        found = model().add_features(matches)
        return found.rename(columns=dict(zip((*GOAL_COLUMNS, RHO_COLUMN), columns, strict=True)))

    return FeatureGroup(columns, build, about)


def _missing(matches: pd.DataFrame, sources: Sources, squad: str, suffix: str) -> pd.DataFrame:
    """The missing regulars, looked for in one of the two squads."""
    found = add_absences(matches, sources.table("lineups"), squad)
    return found.rename(columns={name: name + suffix for name in MISSING_COLUMNS})


GROUPS: dict[str, FeatureGroup] = {
    "elo": FeatureGroup(
        _both("elo"),
        lambda matches, _: compute_elo(matches),
        "Elo ratings",
    ),
    "form": FeatureGroup(
        _both("played", "points", "scored", "conceded"),
        lambda matches, _: add_form(matches),
        "matches played; points and goals a match in the last five",
    ),
    "chances": FeatureGroup(
        _both("shots_for", "shots_against", "xg_for", "xg_against"),
        lambda matches, _: add_chances(matches),
        "shots on target and xG a match in the last ten",
    ),
    "surprise": FeatureGroup(
        _both("surprise", "surprise_last"),
        lambda matches, _: add_surprise(matches, priced_goals(matches)),
        "goal difference beyond what the odds expected, last five and last one",
    ),
    "venue": FeatureGroup(
        _both("venue"),
        lambda matches, _: add_venue(matches, priced_goals(matches)),
        "the same surprise, on this kind of ground, in two years",
    ),
    "rest": FeatureGroup(
        _both("rest"),
        lambda matches, _: add_rest(matches),
        "weeks since the last league match",
    ),
    "cups": FeatureGroup(
        _both("rest_all", "next_cup"),
        lambda matches, sources: add_fixtures(matches, sources.table("cups")),
        "weeks since the last match of any kind, and to the next cup match",
        needs="cups",
    ),
    "standings": FeatureGroup(
        tuple(STANDINGS_COLUMNS),
        lambda matches, _: add_standings(matches),
        "distance from the top four and from relegation",
    ),
    "travel": FeatureGroup(
        ("away_travel",),
        lambda matches, _: add_travel(matches),
        "distance between the stadiums",
    ),
    "squad": FeatureGroup(
        _both("squad_lost", "squad_new"),
        lambda matches, sources: add_squad(matches, sources.table("squads")),
        "goals let go and signed in the summer",
        needs="squads",
    ),
    "missing": FeatureGroup(
        MISSING_COLUMNS,
        lambda matches, sources: _missing(matches, sources, "last", ""),
        "regulars missing from the last squad",
        needs="lineups",
    ),
    "missing_today": FeatureGroup(
        tuple(f"{name}_today" for name in MISSING_COLUMNS),
        lambda matches, sources: _missing(matches, sources, "today", "_today"),
        "regulars missing from today's squad",
        known=Moment.HOUR_BEFORE,
        needs="lineups",
    ),
    "weather": FeatureGroup(
        # The weather is the same for both sides: one column of each pair is enough.
        ("home_rain", "home_heat", "home_wind"),
        lambda matches, sources: add_weather(matches, sources.table("weather")),
        "rain, heat and wind at the stadium",
        known=Moment.MATCH_DAY,
        needs="weather",
    ),
    "two_speed": _model_group(TwoSpeedModel, "goals expected by the two-speed model"),
    "past_odds": _model_group(PastOddsModel, "goals expected by the past-odds model"),
}
"""Everything the table holds, in the order of its columns."""


def build_features(
    matches: pd.DataFrame, sources: Sources, groups: Sequence[str] | None = None
) -> pd.DataFrame:
    """Compute the features of every match.

    Args:
        matches: The match table, sorted by date. Matches still to be played
            may stand at the end, with their outcome empty.
        sources: The other tables.
        groups: Which groups of :data:`GROUPS` to build; by default, all those
            the sources allow.

    Returns:
        The columns of the groups and nothing else, one row per match, with
        the index of ``matches``. An empty value means unknown.

    Raises:
        ValueError: If a group does not exist, or needs a table that is missing.
    """
    if groups is None:
        groups = sources.available_groups()
    unknown = [name for name in groups if name not in GROUPS]
    if unknown:
        raise ValueError(f"Unknown groups {unknown}; available: {', '.join(GROUPS)}")
    built = [GROUPS[name].build(matches, sources)[list(GROUPS[name].columns)] for name in groups]
    return pd.concat(built, axis=1).astype(float)


def columns_looking_ahead(
    matches: pd.DataFrame, sources: Sources, day: pd.Timestamp, features: pd.DataFrame
) -> list[str]:
    """The columns that know something of what happened on ``day`` or later.

    From that day on, every score, statistic and price is replaced with
    nonsense, and so are the line-ups: gone altogether, except for the groups
    known an hour before, which may see who is in the squad of the day but
    not how long each played. A feature that respects the rule has the same
    values as before for every match up to that day, those of the day itself
    included.

    The dates of the matches, the weather and the summer transfers are left
    as they are: when each of those is known is the business of the module
    that reads them, and of its tests.

    Args:
        matches: The match table, sorted by date.
        sources: The other tables.
        day: The day from which everything is replaced.
        features: What :func:`build_features` gives for the same tables.
    """
    altered = _nonsense_from(matches, day)
    lineups = sources.lineups
    names_only = lineups_before = lineups
    if lineups is not None:
        key = ["season", "home_team", "away_team"]
        later = pd.MultiIndex.from_frame(matches.loc[matches["date"] >= day, key].astype(str))
        late = pd.MultiIndex.from_frame(lineups[key].astype(str)).isin(later)
        lineups_before = lineups[~late]
        names_only = lineups.assign(minutes=lineups["minutes"].where(~late, 1.0))

    built = set(features.columns)
    groups = [name for name in sources.available_groups() if set(GROUPS[name].columns) <= built]
    again = []
    for name in groups:
        last_hour = GROUPS[name].known == Moment.HOUR_BEFORE
        seen = Sources(
            weather=sources.weather,
            cups=sources.cups,
            squads=sources.squads,
            lineups=names_only if last_hour else lineups_before,
        )
        again.append(build_features(altered, seen, [name]))
    rebuilt = pd.concat(again, axis=1)

    until = altered.index[altered["date"] <= day]
    before, after = features.loc[until, list(rebuilt)], rebuilt.loc[until]
    same = np.isclose(before, after, rtol=1e-9, atol=1e-9, equal_nan=True).all(axis=0)
    return [str(column) for column in rebuilt.columns[~same]]


def days_to_check(matches: pd.DataFrame) -> list[pd.Timestamp]:
    """A match day in the middle of each of the :data:`CHECK_SEASONS` and of the latest one."""
    seasons = dict.fromkeys([*CHECK_SEASONS, str(matches["season"].iloc[-1])])
    days = [matches.loc[matches["season"] == season, "date"].unique() for season in seasons]
    return [pd.Timestamp(played[len(played) // 2]) for played in days if len(played)]


def _nonsense_from(matches: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    """The matches up to a few weeks after ``day``, with absurd outcomes and odds from it on.

    Every home side wins 9-0, with nine of everything else too, and every
    price says the opposite of what a price for that match would.
    """
    table = matches[matches["date"] < day + CHECK_MARGIN].copy()
    late = table["date"] >= day
    for column in table.columns:
        if column == "result":
            table.loc[late, column] = "H"
        elif column in POST_MATCH_COLUMNS:
            table.loc[late, column] = 9 if column.startswith("home_") else 0
        elif column.startswith("odds_"):
            table.loc[late, column] = _absurd_price(column)
    return table


def _absurd_price(column: str) -> float:
    """A valid price (the probabilities add up to a little more than 1), far from any real one."""
    prices = {"home": 15.0, "draw": 7.0, "away": 1.2, "over_2_5": 1.05, "under_2_5": 12.0}
    return next(price for outcome, price in prices.items() if column.endswith(outcome))


def coverage(matches: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """How much of each group is known, season by season, from 0 to 1.

    Returns:
        One row per group present in ``features`` and one column per season.
    """
    known = features.notna().groupby(matches["season"].to_numpy()).mean()
    shares = {}
    for name, group in GROUPS.items():
        columns = [column for column in group.columns if column in features]
        if columns:
            shares[name] = known[columns].mean(axis=1)
    return pd.DataFrame(shares).T


# --- Saving and loading ------------------------------------------------------------------


def features_path(data_dir: Path = config.DATA_DIR) -> Path:
    """Where the feature table is saved."""
    return config.processed_dir(data_dir) / FEATURES_FILE_NAME


def load_sources(data_dir: Path = config.DATA_DIR) -> Sources:
    """Read the tables the features come from, leaving out those never built."""

    def read(load: Callable[[Path], pd.DataFrame]) -> pd.DataFrame | None:
        try:
            return load(data_dir)
        except FileNotFoundError:
            return None

    return Sources(
        weather=read(load_weather),
        cups=read(load_cup_matches),
        squads=read(load_squads),
        lineups=read(load_lineups),
    )


def save_features(
    matches: pd.DataFrame, features: pd.DataFrame, data_dir: Path = config.DATA_DIR
) -> None:
    """Save the features, each row under the ``match_id`` of its match."""
    table = features.copy()
    table.insert(0, "match_id", matches["match_id"])
    write_parquet_atomic(table, features_path(data_dir))


def load_features(matches: pd.DataFrame, data_dir: Path = config.DATA_DIR) -> pd.DataFrame:
    """Read the saved features of ``matches``, as :func:`build_features` returned them.

    Raises:
        FileNotFoundError: If they were never built.
        StaleFeaturesError: If a table they come from has changed since, or
            one of the matches is not there. Old features would not fail by
            themselves: they would quietly miss the last results.
    """
    path = features_path(data_dir)
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist yet: run `seriea features` first")
    for origin in (matches_path, weather_path, cups_path, squads_path, lineups_path):
        source = origin(data_dir)
        if source.exists() and source.stat().st_mtime > path.stat().st_mtime:
            raise StaleFeaturesError(
                f"{source.name} has changed since the features were built: "
                "run `seriea features` again"
            )
    saved = pd.read_parquet(path).set_index("match_id")
    unknown = ~matches["match_id"].isin(saved.index)
    if unknown.any():
        raise StaleFeaturesError(
            f"{int(unknown.sum())} matches have no saved features: run `seriea features` again"
        )
    found: pd.DataFrame = saved.loc[matches["match_id"]].set_axis(matches.index)
    return found
