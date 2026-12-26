"""The pages of the web app.

Each page is a function. It opens with a few words on what it shows and how to
read it, and closes with the author and the sources, like the notebooks. In
between there are charts, each with a table that holds its numbers.

When something is missing, for instance because the data were never
downloaded, the page says what to do instead of failing (:func:`_explained`).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import pandas as pd
import streamlit as st

from seriea.charts import (
    SERIES_COLORS,
    lines_chart,
    places_chart,
    points_chart,
    round_chart,
    score_chart,
    strength_map,
)
from seriea.data.fixtures import CREDIT
from seriea.forecasts import PROBABILITY_COLUMNS
from seriea.models.dixon_coles import score_tables
from seriea.models.poisson import GOAL_COLUMNS
from seriea.tables import forecast_table, season_table
from seriea.upcoming import SeasonOverError, unknown_results
from seriea.web import data

REPOSITORY = "https://github.com/D13GOOOO/MLpredictor-seriea"
"""Where the code, the documents and the notebooks can be read."""

FOOTER = f"""
**Serie A Predictor**, by **Diego Guerini** · Copyright (c) 2026, all rights reserved
([license]({REPOSITORY}/blob/master/LICENSE)).
Results, statistics and odds: [football-data.co.uk](https://www.football-data.co.uk/).
Fixtures: [football-data.org](https://www.football-data.org/). {CREDIT}.
xG: [Understat](https://understat.com/), from the
[Internet Archive](https://web.archive.org/).
Line-ups: [Highlightly](https://highlightly.net/).
Nothing here is betting advice.
"""


@contextmanager
def _page(title: str, summary: str) -> Iterator[None]:
    """The frame of every page: title and summary above, author and sources below."""
    st.title(title)
    st.markdown(summary)
    with _explained():
        yield
    st.divider()
    st.caption(FOOTER)


@contextmanager
def _explained() -> Iterator[None]:
    """Turn what can go wrong in normal use into a sentence on the page."""
    try:
        yield
    except FileNotFoundError as error:
        st.error(f"Some data are missing. {error}")
    except SeasonOverError as error:
        st.info(f"The season is over: there is nothing left to forecast. {error}")


def _say_how_old() -> None:
    """Up to when the data go, and a warning if results are missing."""
    matches = data.matches()
    st.caption(f"With the matches played up to {matches['date'].max():%d %B %Y}.")
    late = len(unknown_results(matches, data.fixtures()))
    if late:
        st.warning(
            f"{late} matches already played are not in the data yet, and the forecasts do not "
            "know their results. Run `seriea update`, then reload the page."
        )


def next_round() -> None:
    """The forecasts of the next round and, for one match, of every score."""
    with _page(
        "The next round",
        "How likely each result is, for the matches about to be played. A chance of 60% does "
        "not mean that the team will win: out of ten matches like that one, it wins about six.",
    ):
        _say_how_old()
        forecast = data.round_forecast()
        st.pyplot(
            round_chart(forecast),
            alt="For each match, the chances of a home win, a draw and an away win",
        )
        table = forecast_table(forecast)
        st.dataframe(table, hide_index=True)
        st.caption(_notes(forecast))

        st.subheader("One match, score by score")
        number = table["match"].tolist().index(st.selectbox("Match", table["match"]))
        _one_match(forecast.iloc[[number]])


def _notes(forecast: pd.DataFrame) -> str:
    """How to read the table, including what it does not have yet."""
    notes = ["Italian time. 1 = home win, X = draw, 2 = away win."]
    if not forecast["confirmed"].all():
        notes.append("(?) means that the day is still provisional.")
    if forecast["bookmakers_home"].isna().all():
        notes.append("The bookmakers' odds come out a few days before the round.")
    if (forecast["squads"] == "unknown").all():
        notes.append("The missing regulars are not known, so the forecast does not count them.")
    else:
        notes.append(
            "Missing: the share of each side's recent minutes played by those absent from its "
            "last squad. An hour before kick-off, `seriea predict --squads` reads the new ones."
        )
    return " ".join(notes)


def _one_match(match: pd.DataFrame) -> None:
    """The chances of one match, given as a table with a single row, and of its scores."""
    home, away = str(match["home_team"].iloc[0]), str(match["away_team"].iloc[0])
    st.markdown(f"**{home} - {away}**")
    chances = match[PROBABILITY_COLUMNS].to_numpy(dtype=float)[0]
    for column, name, chance in zip(
        st.columns(3), ("Home win", "Draw", "Away win"), chances, strict=True
    ):
        column.metric(name, f"{chance:.0%}")

    scores = score_tables(match)[0]
    st.pyplot(score_chart(scores, home, away), alt=f"The chances of each score of {home} - {away}")
    goals = match[GOAL_COLUMNS].to_numpy(dtype=float)[0]
    best = np.unravel_index(scores.argmax(), scores.shape)
    st.caption(
        f"Goals expected: {home} {goals[0]:.1f}, {away} {goals[1]:.1f}. The most likely score is "
        f"{best[0]}-{best[1]}, with {scores.max():.0%}: even the best guess is usually wrong. The "
        "scores come from the goals model as it is, while the three chances above are corrected "
        "afterwards (draws, missing regulars), so adding up the cells may give slightly "
        "different numbers."
    )


def season() -> None:
    """How the season may end: chances, places and points."""
    with _page(
        "How the season may end",
        "The matches left are played on the computer ten thousand times, each time drawing the "
        "scores from the model's chances. A team that comes first in 6,000 of these seasons has "
        "a 60% chance of the title. On past seasons, such chances came true about as often as "
        "they said.",
    ):
        _say_how_old()
        simulated = data.simulated_season()
        summary = simulated.summary()
        st.dataframe(season_table(summary).rename_axis("team"), height="content")
        st.caption(
            "Final points: the average, and the range that holds 80% of the simulated seasons. "
            '"-" means in none of them. The chances are about places in the table: who goes to '
            "which European cup also depends on the cups."
        )
        st.subheader("Every place")
        st.pyplot(places_chart(simulated), alt="How often each team ends in each place")
        st.subheader("The points")
        st.pyplot(points_chart(summary), alt="The points of each team today and at the end")


def teams() -> None:
    """How strong the teams are today, and how they got there."""
    with _page(
        "The teams",
        "Two ways of measuring a team. The first has two numbers, how well it attacks and how "
        "well it defends, learned from goals, chances and the odds of past matches. The second "
        "has only one, the Elo rating: it goes up with the wins, down with the defeats, and "
        "more if the result was a surprise.",
    ):
        matches = data.matches()
        latest = matches["season"].iloc[-1]
        current = sorted(matches.loc[matches["season"] == latest, "home_team"].astype(str).unique())
        history = data.ratings()

        st.subheader("Today")
        with _explained():
            st.pyplot(
                strength_map(data.strengths().strengths, current),
                alt="The attack and the defence of each team",
            )
            st.caption("The best teams are at the top right. 0 is an average team.")

        st.subheader("Over the years")
        years = (int(history.index.min().year), int(history.index.max().year))
        since = st.slider("Since", *years, value=max(years[0], years[1] - 10))
        shown = history.loc[str(since) :].dropna(axis="columns", how="all")
        ranking = shown[current].ffill().iloc[-1].sort_values(ascending=False)
        chosen = st.multiselect(
            "Teams, up to four",
            shown.columns.tolist(),
            default=ranking.index[:3].tolist(),
            max_selections=len(SERIES_COLORS),
        )
        if chosen:
            st.pyplot(
                lines_chart(shown[chosen], "Elo ratings", "rating"),
                alt=f"The Elo ratings of {', '.join(chosen)}",
            )
            st.caption("A line that stops is a team that was not in Serie A.")
        st.dataframe(
            pd.DataFrame({"team": ranking.index, "Elo": ranking.round().astype(int)}),
            hide_index=True,
            height="content",
        )


def about() -> None:
    """What the project does, how good it is, who made it and with whose data."""
    with _page(
        "How it works",
        "A statistical model of Serie A: it learns from past matches how strong each team is, "
        "and turns that into chances. Here is how, how far to trust it, and where everything "
        "comes from.",
    ):
        st.markdown(ABOUT)


ABOUT = f"""
### From past matches to chances

1. **The data.** Every Serie A match since 1993, with shots, chances and odds where they
   exist, collected and checked by `seriea update`.
2. **The strengths.** Each team gets a number for its attack and one for its defence.
   Recent matches count more than old ones. The model also learns from the bookmakers'
   odds, but only those of matches **already played**, never those of the match it forecasts.
3. **The chances.** Two strengths and the home advantage give the goals each side can
   expect; from those comes the chance of every score, and so of every result. A last
   correction puts the draws right and counts the regulars who are missing.
4. **The season.** The matches left are played ten thousand times, and the endings counted.

### How far to trust it

The model was tried on the 4,339 matches from August 2015 to December 2026, each time
knowing only what came before. Its forecasts are close to the bookmakers', who are still a
little better: an average penalty of 0.1895 against 0.1882 (it is called RPS, and lower is
better), where someone who only knows how often home sides win gets 0.2316.

This page will not say how the forecasts of this season are doing. The matches from
January 2027 are kept for one last check at the end of the project, and looking at the
score along the way would spoil it.

The four [notebooks]({REPOSITORY}/tree/master/notebooks) tell the whole story with charts, and
the [documents]({REPOSITORY}/tree/master/docs) give every detail, failures included.

### Sources

- [football-data.co.uk](https://www.football-data.co.uk/): results, statistics and odds.
- [football-data.org](https://www.football-data.org/): the fixture list. {CREDIT}.
- [Understat](https://understat.com/): the xG of past seasons, from the copies kept by the
  [Internet Archive](https://web.archive.org/).
- [Highlightly](https://highlightly.net/): the line-ups of this season, with the user's own key.
- The methods: the Poisson model of
  [Maher (1982)](https://doi.org/10.1111/j.1467-9574.1982.tb00782.x), the correction of
  [Dixon and Coles (1997)](https://doi.org/10.1111/1467-9876.00065), and the ratings that
  Arpad Elo invented for chess.
- The [complete list]({REPOSITORY}/blob/master/docs/sources.md), with the sources tried and
  not used.
- Software: Python, NumPy, pandas, SciPy, matplotlib and Streamlit.
"""
"""The text of the last page. Its figures are those of docs/evaluation.md."""
