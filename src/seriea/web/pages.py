"""The pages of the web app.

Each page is a function. It opens with a few words on what it shows and how to
read it, and closes with the author and the sources, like the notebooks. What
is in between is drawn by :mod:`seriea.web.blocks`; Streamlit does the controls
and the one chart to explore with the mouse.

When something is missing, for instance because the data were never
downloaded, the page says what to do instead of failing (:func:`_explained`).
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import numpy as np
import pandas as pd
import streamlit as st

from seriea.data.fixtures import CREDIT
from seriea.models.dixon_coles import score_tables
from seriea.simulation.season import SimulatedSeason
from seriea.tables import ITALY, chance
from seriea.upcoming import SeasonOverError, unknown_results
from seriea.web import badges, blocks, data

REPOSITORY = "https://github.com/D13GOOOO/MLpredictor-seriea"
"""Where the code, the documents and the notebooks can be read."""

LINE_COLORS = ("#1759b8", "#d97a00", "#8d3fb0", "#0f9f7f")
"""The lines of the ratings, in order. Four is as many as can be told apart by
everyone, colour-blind people included."""

FOOTER = f"""
<footer>
<div><strong>Serie A Predictor</strong>
<p>Designed and built by Diego Guerini.<br>Copyright 2026, all rights reserved
(<a href="{REPOSITORY}/blob/master/LICENSE">license</a>).</p>
<p>Nothing here is betting advice.</p></div>
<div><strong>Sources</strong>
<ul>
<li>Results, statistics and odds: <a href="https://www.football-data.co.uk/">football-data.co.uk</a></li>
<li>Fixtures: <a href="https://www.football-data.org/">football-data.org</a>. {CREDIT}</li>
<li>Expected goals: <a href="https://understat.com/">Understat</a>, from the
<a href="https://web.archive.org/">Internet Archive</a></li>
<li>Line-ups: <a href="https://highlightly.net/">Highlightly</a></li>
</ul></div>
</footer>
"""


def _hero(
    title: str, summary: str, note: str = "", clubs: Sequence[str] = (), *, key: str = "hero"
) -> None:
    """The top of a page (:func:`seriea.web.blocks.hero`), on its blue background."""
    with st.container(key=key):
        st.html(blocks.hero(title, summary, note, clubs))


@contextmanager
def _explained(title: str) -> Iterator[None]:
    """Turn what can go wrong in normal use into a page that says what to do.

    Args:
        title: The title of the page, if it stops before showing its own.
    """
    try:
        yield
    except FileNotFoundError as error:
        _hero(title, "Some of the data this page needs are not on this computer yet.")
        st.html(blocks.notice(str(error)))
    except SeasonOverError as error:
        _hero(title, "The season is over: there is nothing left to forecast.")
        st.html(blocks.notice(str(error)))
    st.html(FOOTER)


def _known_until() -> str:
    """Up to when the data go."""
    last = data.matches()["date"].max()
    return f"With the results up to {last.day} {last:%B %Y}"


def _warn_if_late() -> None:
    """Say so if some matches have been played but their results are not known."""
    late = len(unknown_results(data.matches(), data.fixtures()))
    if late:
        what = "1 match already played is" if late == 1 else f"{late} matches already played are"
        st.html(
            blocks.notice(
                f"{what} not in the data yet, and the forecasts do not know the result. "
                "Run seriea update, then reload the page."
            )
        )


def next_round() -> None:
    """The forecasts of the next round and, for one match, of every score."""
    with _explained("Next round"):
        coming = data.coming()
        _hero(
            _round_name(),
            "How likely each result is. A 60% chance is not a promise: out of ten matches like "
            "that one, the team wins about six.",
            _known_until(),
            coming[["home_team", "away_team"]].to_numpy().ravel().tolist(),
        )
        _warn_if_late()
        forecast = data.round_forecast()  # slow the first time: the title is already there
        chosen = min(int(st.session_state.get("match", 0)), len(forecast) - 1)
        fixtures, details = st.columns([1.35, 1], gap="large")
        with fixtures:
            _fixture_list(forecast, chosen)
            st.html(blocks.small_print(_notes(forecast)))
        with details, st.container(key="details"):
            match = forecast.iloc[[chosen]]
            st.html(blocks.match_card(match.iloc[0], score_tables(match)[0]))


def _round_name() -> str:
    """ "Round 17", or "Rounds 17 and 20" when a postponed match falls in between."""
    rounds = sorted(int(number) for number in data.coming()["round"].unique())
    if len(rounds) == 1:
        return f"Round {rounds[0]}"
    return f"Rounds {', '.join(map(str, rounds[:-1]))} and {rounds[-1]}"


def _choose(number: int) -> None:
    st.session_state["match"] = number


def _fixture_list(forecast: pd.DataFrame, chosen: int) -> None:
    """The matches day by day. The whole row can be pressed: a button lies over it."""
    days = forecast["kickoff"].dt.tz_convert(ITALY).dt.date
    with st.container(key="fixtures", gap=None):
        for number, (_, match) in enumerate(forecast.iterrows()):
            if number == 0 or days.iloc[number] != days.iloc[number - 1]:
                st.html(blocks.day_title(match["kickoff"]))
            with st.container(key=f"fixture-{number}", gap=None):
                st.html(blocks.fixture_row(match, chosen=number == chosen))
                st.button(
                    f"Show the scores of {match['home_team']} - {match['away_team']}",
                    key=f"pick-{number}",
                    on_click=_choose,
                    args=(number,),
                )


def _notes(forecast: pd.DataFrame) -> list[str]:
    """How to read the list, including what it does not have yet."""
    notes = [
        "Choose a match to see its scores.",
        "From the left: home win, draw, away win. Italian time.",
    ]
    if forecast["bookmakers_home"].isna().all():
        notes.append("The bookmakers' odds come out a few days before the round.")
    if (forecast["squads"] == "unknown").all():
        notes.append("The missing regulars are not known, so the forecast does not count them.")
    else:
        notes.append(
            "The missing regulars are those absent from each side's last squad, counted by the "
            "minutes they play."
        )
    notes.append(
        "The scores come from the goals model as it is, while the three chances are corrected "
        "afterwards: adding up the cells may give slightly different numbers."
    )
    return notes


def season() -> None:
    """How the season may end: chances, points and places."""
    with _explained("The season"):
        top = st.empty()
        with top.container():  # what to look at while the seasons are being played
            _hero(
                "How the season may end",
                "The computer is playing the matches left.",
                key="hero-waiting",
            )
        try:
            simulated = data.simulated_season()
        finally:
            top.empty()
        summary = simulated.summary()
        first = str(summary["title"].idxmax())
        with top.container():
            _hero(
                f"{first} win the title {chance(float(summary['title'].max()))} of the time",
                f"The computer plays the matches left {len(simulated.positions):,} times, drawing "
                "the scores from the model's chances, and counts how each season ends.",
                _known_until(),
                summary.index.astype(str).tolist(),
            )
        _warn_if_late()
        st.html(blocks.heading("The final table"))
        st.html(blocks.season_table(summary))
        st.html(
            blocks.small_print(
                [
                    "Points at the end: the average. Likely range: 80% of the simulated seasons "
                    "fall in it; the hollow dot is the points of today.",
                    'A "-" means that it never happened in the simulations.',
                    "The chances are about places in the table: who goes to which European cup "
                    "also depends on the cups.",
                    "On past seasons, chances like these came true about as often as they said.",
                ]
            )
        )
        st.html(
            blocks.heading(
                "Every place", "How often each team ends in each place, from 1st to last."
            )
        )
        st.html(blocks.places_grid(*_places(simulated)))


def _places(simulated: SimulatedSeason) -> tuple[list[str], np.ndarray]:
    """The teams, best first, and how often each one ends in each place."""
    order = [simulated.teams.index(name) for name in simulated.summary().index]
    places = np.arange(1, len(order) + 1)
    shares = (simulated.positions[:, order, None] == places).mean(axis=0)
    return [simulated.teams[number] for number in order], shares


def teams() -> None:
    """How strong the teams are today, and how they got there."""
    with _explained("The teams"):
        matches = data.matches()
        latest = matches["season"].iloc[-1]
        current = sorted(matches.loc[matches["season"] == latest, "home_team"].astype(str).unique())
        history = data.ratings()
        ranking = history[current].ffill().iloc[-1].sort_values(ascending=False)
        _hero(
            "The strength of every team",
            "Two ways of measuring a team: how well it attacks and defends, learned from goals, "
            "chances and past odds, and one overall rating that goes up with the wins and down "
            "with the defeats.",
            _known_until(),
            ranking.index.astype(str).tolist(),
        )
        st.html(
            blocks.heading(
                "Attack and defence",
                "The further to the right, the more a team scores; the higher, the less it "
                "concedes. The two lines cross at the average team.",
            )
        )
        try:
            st.html(blocks.strength_map(data.strengths().strengths, current))
        except (FileNotFoundError, SeasonOverError) as error:
            st.html(blocks.notice(f"The map needs matches still to be played. {error}"))

        st.html(
            blocks.heading(
                "Ratings over the years",
                "The Elo rating: a win against a stronger side is worth more. A line that stops "
                "is a team that was not in Serie A.",
            )
        )
        chart, table = st.columns([1.7, 1], gap="large")
        with chart:
            _rating_history(history, ranking)
        with table:
            st.html(blocks.ranking(ranking))


def _rating_history(history: pd.DataFrame, ranking: pd.Series) -> None:
    """The ratings of up to four teams, to be explored with the mouse."""
    years = (int(history.index.min().year), int(history.index.max().year))
    since = st.slider("From", *years, value=max(years[0], years[1] - 10))
    shown = history.loc[str(since) :].dropna(axis="columns", how="all")
    chosen = st.multiselect(
        "Teams, up to four",
        shown.columns.tolist(),
        default=[name for name in ranking.index[:3] if name in shown],
        max_selections=len(LINE_COLORS),
    )
    if chosen:
        st.echarts_chart(
            _lines(shown[chosen]),
            height=640,
            alt=f"The ratings of {', '.join(chosen)} since {since}",
        )


def _lines(ratings: pd.DataFrame) -> dict[str, object]:
    """The chart of the ratings, as ECharts wants it described."""
    names: Sequence[str] = ratings.columns.tolist()
    source = ratings.round().rename_axis("date").reset_index()
    return {
        "color": list(LINE_COLORS),
        "dataset": {"source": source},
        "grid": {"left": 0, "right": 12, "top": 44, "bottom": 4, "containLabel": True},
        "legend": {"top": 0, "left": 0, "icon": "roundRect", "itemHeight": 4, "itemWidth": 18},
        "tooltip": {"trigger": "axis"},
        "xAxis": {"type": "time"},
        "yAxis": {"type": "value", "scale": True, "axisLabel": {"formatter": "%.0f"}},
        "series": [
            {
                "type": "line",
                "name": name,
                "encode": {"x": "date", "y": name},
                "showSymbol": False,
                "lineStyle": {"width": 2},
            }
            for name in names
        ],
    }


def about() -> None:
    """What the project does, how good it is, who made it and with whose data."""
    with _explained("How it works"):
        _hero(
            "How it works",
            "A statistical model learns from past matches how strong each team is, and turns "
            "that into chances. Here is how, and how far to trust it.",
            clubs=CLUBS_OF_THE_COVER,
        )
        st.html(METHOD)
        st.html(
            blocks.heading(
                "How far to trust it",
                "The model was tried on 4,339 matches, from August 2015 to December 2026, each "
                "time knowing only what came before. This is the average penalty for being wrong "
                "(the ranked probability score): the shorter the bar, the better the forecasts.",
            )
        )
        st.html(blocks.penalties(PENALTIES, perfect=0.17, worst=0.235))
        st.html(TRUST)


CLUBS_OF_THE_COVER = [
    "Sampdoria",
    "Palermo",
    "Verona",
    "Parma",
    "Catania",
    "Roma",
    "Udinese",
    "Napoli",
    "Cremonese",
    "Inter",
    "Lecce",
    "Bari",
    "Milan",
    "Fiorentina",
    "Genoa",
    "Juventus",
    "Sassuolo",
    "Torino",
    "Atalanta",
    "Lazio",
]
"""Twenty of the clubs in the data, for a page that is about no season in particular."""

PENALTIES = (
    ("Bookmakers", 0.1882, False),
    ("This model", 0.1895, True),
    ("Only knowing how often home sides win", 0.2316, False),
)
"""The figures of docs/evaluation.md."""

METHOD = """
<ol class="steps">
<li><h2>Collect the matches</h2><p>Every Serie A match since 1993, with shots, expected goals and
odds where they exist, checked for mistakes before use.</p></li>
<li><h2>Measure the teams</h2><p>Each team gets a number for its attack and one for its defence.
Recent matches count more. The model also learns from the bookmakers' odds, but only from those
of matches already played.</p></li>
<li><h2>Forecast the match</h2><p>The two strengths and the home advantage give the goals each side
can expect, and from those the chance of every score. A last correction puts the draws right and
counts the regulars who are missing.</p></li>
<li><h2>Play the season</h2><p>The matches left are played ten thousand times, and the final tables
are counted.</p></li>
</ol>
"""

TRUST = f"""
<div class="prose">
<p class="small-print">The bars start at 0.17, not at zero, to make the differences visible.</p>
<p>The bookmakers are still a little better. That is no surprise: they know the injuries, the
line-ups and what thousands of people think of a match.</p>
<p>You will not find here how the forecasts of this season are doing. The matches from January 2027
are kept for one last check at the end of the project, and looking at the score along the way would
spoil it.</p>
<h2>Read more</h2>
<p>The four <a href="{REPOSITORY}/tree/master/notebooks">notebooks</a> tell the whole story with
charts. The <a href="{REPOSITORY}/tree/master/docs">documents</a> give every detail, failures
included, and the <a href="{REPOSITORY}/blob/master/docs/sources.md">list of sources</a> also has
those tried and not used.</p>
<p>The method builds on the Poisson model of
<a href="https://doi.org/10.1111/j.1467-9574.1982.tb00782.x">Maher (1982)</a>, the correction of
<a href="https://doi.org/10.1111/1467-9876.00065">Dixon and Coles (1997)</a> and the ratings that
Arpad Elo invented for chess. The software is Python, with NumPy, pandas, SciPy and Streamlit. The
typeface is Archivo, by Omnibus-Type, under the SIL Open Font License.</p>
<h2>The emblems</h2>
<p>The emblems of the clubs were drawn for this site, from their colours and from the old symbols
of the clubs and their cities. They are not the official crests, which belong to the clubs, and
this site has no link with any of them. {badges.CREDITS}
(<a href="https://game-icons.net/">game-icons.net</a>,
<a href="https://creativecommons.org/licenses/by/3.0/">CC BY 3.0</a>).</p>
</div>
"""
