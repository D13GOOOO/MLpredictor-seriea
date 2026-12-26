"""The pieces the pages are made of, as HTML.

Streamlit's own tables and texts look like a tool for analysts. These functions
draw what a reader of football expects: a fixture list, a league table, a map
of the teams. Each one takes numbers and gives back a piece of HTML, dressed by
``style.css``; none knows about Streamlit, so tests can read what they write.

Two rules hold for all of them. Every text goes through :func:`html.escape`,
whatever it contains. And colour never speaks alone: there is always a number
or a word that says the same thing.
"""

from __future__ import annotations

from collections.abc import Sequence
from html import escape

import numpy as np
import pandas as pd

from seriea.forecasts import PROBABILITY_COLUMNS
from seriea.labels import choose_sides
from seriea.models.poisson import TeamStrengths
from seriea.tables import ITALY, chance
from seriea.web.badges import badge

RESULT_CLASSES = ("home", "draw", "away")
"""The style of each result: blue, grey and amber, everywhere in the app."""


def team(name: str, *, badge_first: bool = True) -> str:
    """A team: its emblem and its name."""
    parts = [badge(name), f'<span class="team-name">{escape(name)}</span>']
    return f'<span class="team">{"".join(parts if badge_first else parts[::-1])}</span>'


def hero(title: str, summary: str, note: str = "", clubs: Sequence[str] = ()) -> str:
    """The top of a page: its title, what it shows and up to when the data go.

    Args:
        title: The title of the page.
        summary: What the page shows, in a sentence or two.
        note: Up to when the data go.
        clubs: The teams whose emblems are shown beside the title.
    """
    stamp = f'<p class="hero-note">{escape(note)}</p>' if note else ""
    wall = f'<div class="wall">{"".join(badge(club) for club in clubs)}</div>' if clubs else ""
    return (
        f'<div class="hero"><div><h1>{escape(title)}</h1><p>{escape(summary)}</p>{stamp}</div>'
        f"{wall}</div>"
    )


def heading(title: str, text: str = "") -> str:
    """The start of a section, with a line on how to read what follows."""
    lead = f"<p>{escape(text)}</p>" if text else ""
    return f'<div class="heading"><h2>{escape(title)}</h2>{lead}</div>'


def notice(text: str) -> str:
    """Something the reader should know, or do, before trusting the page."""
    return f'<p class="notice" role="status">{escape(text)}</p>'


def small_print(sentences: Sequence[str]) -> str:
    """How to read a table, under it."""
    return f'<p class="small-print">{escape(" ".join(sentences))}</p>'


def _wide(content: str) -> str:
    """Something wider than a phone: it scrolls sideways, and there the page says so."""
    return (
        '<div class="wide"><p class="swipe">Swipe sideways to see it all.</p>'
        f'<div class="scroll">{content}</div></div>'
    )


def day_title(kickoff: pd.Timestamp) -> str:
    """The day that opens a group of matches."""
    day = kickoff.tz_convert(ITALY)
    return f'<h2 class="day">{day:%A} {day.day} {day:%B}</h2>'


def bar(chances: Sequence[float]) -> str:
    """A match split among its three results: the widths are the chances."""
    parts = "".join(
        f'<i class="{name}" style="width:{value:.1%}"></i>'
        for name, value in zip(RESULT_CLASSES, chances, strict=True)
    )
    return f'<span class="bar" aria-hidden="true">{parts}</span>'


def _chances(match: pd.Series) -> list[float]:
    return [float(match[column]) for column in PROBABILITY_COLUMNS]


def _time(match: pd.Series) -> str:
    """The Italian hour, if the league has settled it."""
    if not match["confirmed"]:
        return "time to be set"
    return f"{match['kickoff'].tz_convert(ITALY):%H:%M}"


def fixture_row(match: pd.Series, *, chosen: bool) -> str:
    """A match of the list: hour, teams and the chances of the three results.

    Args:
        match: A row of :func:`seriea.upcoming.forecast_round`.
        chosen: Whether its details are the ones shown beside the list.
    """
    chances = _chances(match)
    best = int(np.argmax(chances))
    names = ("home win", "draw", "away win")
    numbers = "".join(
        f'<span class="{"best" if number == best else ""}">{value:.0%}'
        f'<span class="unseen"> {names[number]}</span></span>'
        for number, value in enumerate(chances)
    )
    return (
        f'<div class="fixture{" chosen" if chosen else ""}">'
        f'<span class="time">{_time(match)}</span>'
        f'<span class="side at-home">{team(str(match["home_team"]), badge_first=False)}</span>'
        f'<span class="odds"><span class="numbers">{numbers}</span>{bar(chances)}</span>'
        f'<span class="side">{team(str(match["away_team"]))}</span></div>'
    )


def match_card(match: pd.Series, scores: np.ndarray) -> str:
    """Everything about one match: chances, goals expected and every score.

    Args:
        match: A row of :func:`seriea.upcoming.forecast_round`.
        scores: The chance of each score, from
            :func:`seriea.models.dixon_coles.score_tables`.
    """
    home, away = str(match["home_team"]), str(match["away_team"])
    results = "".join(
        f'<div class="{name}"><dt>{escape(label)}</dt><dd>{value:.0%}</dd></div>'
        for name, label, value in zip(
            RESULT_CLASSES, (home, "Draw", away), _chances(match), strict=True
        )
    )
    most = np.unravel_index(scores.argmax(), scores.shape)
    facts = {
        "Goals expected": f"{match['home_goals_expected']:.1f} to "
        f"{match['away_goals_expected']:.1f}",
        "Likeliest score": f"{most[0]}-{most[1]}, {scores.max():.0%}",
    }
    odds = [match[f"bookmakers_{name}"] for name in RESULT_CLASSES]
    if not any(pd.isna(value) for value in odds):
        facts["Bookmakers"] = " / ".join(f"{value:.0%}" for value in odds)
    missing = [match["home_missing"], match["away_missing"]]
    if not any(pd.isna(value) for value in missing):
        facts["Regulars missing"] = " and ".join(f"{value:.0%}" for value in missing)
    lines = "".join(f"<div><dt>{name}</dt><dd>{text}</dd></div>" for name, text in facts.items())
    return (
        f'<article class="card"><h2>{team(home)}<span class="unseen"> against </span>'
        f"{team(away)}</h2>"
        f'<dl class="results">{results}</dl>{bar(_chances(match))}'
        f'<dl class="facts">{lines}</dl>{score_grid(scores, home, away)}</article>'
    )


def score_grid(scores: np.ndarray, home: str, away: str, most_goals: int = 5) -> str:
    """The chance of every score, in the colour of the result it belongs to.

    Chances under half a point in a hundred are left blank: "0%" would be
    wrong, since no score is impossible.

    Args:
        scores: ``scores[h, a]`` is the chance of ``h`` goals to ``a``.
        home: The home team, whose goals go down.
        away: The away team, whose goals go across.
        most_goals: The last row and column shown.
    """
    shown = scores[: most_goals + 1, : most_goals + 1]
    strongest = float(shown.max())
    head = "".join(f'<th scope="col">{goals}</th>' for goals in range(shown.shape[1]))
    rows = []
    for home_goals, line in enumerate(shown):
        cells = []
        for away_goals, value in enumerate(line):
            result = RESULT_CLASSES[1 - int(np.sign(home_goals - away_goals))]
            depth = float(value) / strongest
            text = f"{value:.0%}" if value >= 0.005 else ""
            cells.append(f'<td class="{result}" style="--depth:{depth:.0%}">{text}</td>')
        rows.append(f'<tr><th scope="row">{home_goals}</th>{"".join(cells)}</tr>')
    return (
        f'<table class="scores"><caption>Every score: goals of {escape(home)} down, of '
        f"{escape(away)} across</caption>"
        f"<thead><tr><td></td>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"
    )


def season_table(summary: pd.DataFrame) -> str:
    """The league table as it may end.

    Args:
        summary: The table of
            :meth:`seriea.simulation.season.SimulatedSeason.summary`.
    """
    low, high = float(summary["points"].min()), float(summary["high"].max())

    def along(points: float) -> str:
        return f"{(points - low) / max(high - low, 1):.1%}"

    rows = []
    for place, (name, line) in enumerate(summary.iterrows(), start=1):
        reach = (
            f'<span class="reach" aria-hidden="true" style="--now:{along(line["points"])};'
            f"--low:{along(line['low'])};--high:{along(line['high'])};"
            f'--mean:{along(line["expected_points"])}"><i></i><b></b><s></s></span>'
        )
        cells = "".join(
            f'<td class="chance {style}" style="--depth:{line[column]:.0%}">'
            f"{escape(chance(line[column]))}</td>"
            for column, style in (
                ("title", "good"),
                ("top_4", "good"),
                ("top_6", "good"),
                ("relegation", "bad"),
            )
        )
        rows.append(
            f'<tr><td class="place">{place}</td><th scope="row">{team(str(name))}</th>'
            f'<td class="number">{line["points"]:.0f}</td>'
            f'<td class="number strong">{line["expected_points"]:.0f}</td>'
            f'<td class="range">{reach}<span class="between">{line["low"]:.0f} to '
            f"{line['high']:.0f}</span></td>{cells}</tr>"
        )
    return _wide(
        '<table class="season"><thead><tr><td></td><th scope="col">Team</th>'
        '<th scope="col" class="number">Points now</th>'
        '<th scope="col" class="number">Points at the end</th>'
        '<th scope="col">Likely range</th><th scope="col">Title</th>'
        '<th scope="col">Top four</th><th scope="col">Top six</th>'
        f'<th scope="col">Relegation</th></tr></thead><tbody>{"".join(rows)}</tbody></table>'
    )


def places_grid(teams: Sequence[str], shares: np.ndarray) -> str:
    """How often each team ends in each place.

    Args:
        teams: The teams, best first.
        shares: ``shares[t, p]``, how often team ``t`` ends in place ``p + 1``.
    """
    strongest = float(shares.max())
    head = "".join(f'<th scope="col">{place}</th>' for place in range(1, shares.shape[1] + 1))
    rows = "".join(
        f'<tr><th scope="row">{team(name)}</th>'
        + "".join(
            f'<td class="home" style="--depth:{value / strongest:.0%}">'
            f"{f'{value:.0%}' if value >= 0.045 else ''}</td>"
            for value in line
        )
        + "</tr>"
        for name, line in zip(teams, shares, strict=True)
    )
    return _wide(
        '<table class="scores places"><thead><tr><td></td>'
        f"{head}</tr></thead><tbody>{rows}</tbody></table>"
    )


def strength_map(strengths: TeamStrengths, teams: Sequence[str]) -> str:
    """The teams on a map: attack from left to right, defence from bottom to top."""
    width, height, edge = 1176.0, 560.0, 64.0  # in pixels, on a wide window
    attack = np.array([strengths.attack[name] for name in teams])
    defence = np.array([strengths.defence[name] for name in teams])

    def scaled(values: np.ndarray, size: float) -> tuple[np.ndarray, float]:
        """The values from ``edge`` to ``size - edge``, and where the average team falls."""
        low, high = min(values.min(), 0.0), max(values.max(), 0.0)
        room = (size - 2 * edge) / max(high - low, 1e-9)
        return edge + (values - low) * room, float(edge - low * room)

    across, middle = scaled(attack, width)
    up, level = scaled(defence, height)
    sides = choose_sides(
        list(zip(across.tolist(), up.tolist(), strict=True)),
        [8.6 * len(name) for name in teams],
        height=18,
        mark=15,
    )
    marks = "".join(
        f'<li class="{side}" style="left:{x / width:.2%};bottom:{y / height:.2%}">'
        f"{badge(name)}<span>{escape(name)}</span></li>"
        for name, x, y, side in zip(teams, across, up, sides, strict=True)
    )
    return _wide(
        '<div class="map">'
        f'<i class="upright" style="left:{middle / width:.2%}"></i>'
        f'<i class="level" style="bottom:{level / height:.2%}"></i>'
        '<span class="corner top left">Scores little, concedes little</span>'
        '<span class="corner top right">Scores a lot, concedes little</span>'
        '<span class="corner bottom left">Scores little, concedes a lot</span>'
        '<span class="corner bottom right">Scores a lot, concedes a lot</span>'
        f"<ul>{marks}</ul></div>"
    )


def ranking(ratings: pd.Series) -> str:
    """The teams by Elo rating, given best first."""
    low, high = float(ratings.min()), float(ratings.max())
    rows = "".join(
        f'<tr><td class="place">{place}</td><th scope="row">{team(str(name))}</th>'
        f'<td class="range"><span class="length" aria-hidden="true" '
        f'style="width:{0.06 + 0.94 * (value - low) / max(high - low, 1):.1%}"></span></td>'
        f'<td class="number strong">{value:.0f}</td></tr>'
        for place, (name, value) in enumerate(ratings.items(), start=1)
    )
    return (
        '<table class="season ranking"><thead><tr><td></td><th scope="col">Team</th><td></td>'
        f'<th scope="col" class="number">Rating</th></tr></thead><tbody>{rows}</tbody></table>'
    )


def penalties(rows: Sequence[tuple[str, float, bool]], perfect: float, worst: float) -> str:
    """Forecasters side by side by their average penalty, shorter is better.

    Args:
        rows: Name, penalty and whether to highlight it.
        perfect: The penalty at the left end of the bars.
        worst: The one at the right end.
    """
    lines = "".join(
        f'<tr{" class=mine" if mine else ""}><th scope="row">{escape(name)}</th>'
        f'<td class="range"><span class="length" aria-hidden="true" '
        f'style="width:{(value - perfect) / (worst - perfect):.1%}"></span></td>'
        f'<td class="number strong">{value:.4f}</td></tr>'
        for name, value, mine in rows
    )
    return f'<table class="season penalties"><tbody>{lines}</tbody></table>'
