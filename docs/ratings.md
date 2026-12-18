# Ratings

## Why we compute our own Elo

The original plan was to download Elo ratings from
[ClubElo](http://clubelo.com/), but its free API closed in September 2026.
Computing the ratings ourselves turns out to be better for this project
anyway:

- **Transparent.** The whole method fits in one short module
  (`src/seriea/ratings/elo.py`) and can be read, tested and changed.
- **No look-ahead by construction.** Matches are processed in date order and
  every match gets the ratings from *before* kick-off, so a rating never
  contains information from the match it is used to predict.
- **No external dependency.** It only needs the match results we already have.

The trade-off: ClubElo also used matches from European cups and other
leagues, which compare Serie A clubs with the rest of Europe. Ours only sees
Serie A, which is all we predict.

## How it works

Every team has a rating. Before a match, the rating difference (plus a home
advantage bonus) gives the home team's *expected score*, a number between 0
and 1 where a win counts 1 and a draw 0.5:

```
E = 1 / (1 + 10 ^ (-(R_home + H - R_away) / 400))
```

After the match, the home team gains `K × G × (S − E)` points and the away team
loses the same amount, where `S` is the actual result (1, 0.5 or 0).

| Setting | Default | Meaning |
|---|---|---|
| `k_factor` (K) | 15 | How much one match can move a rating |
| `home_advantage` (H) | 60 | Value of playing at home, in rating points |
| `initial_rating` | 1500 | Rating of every team in 1993-94, the first season |
| `carry_over` | 0.8 | Share of a team's distance from the average kept over the summer |

These values were chosen by testing on past seasons: see
[how the settings were chosen](#how-the-settings-were-chosen) below.

`G` gives wider wins more weight: 1 for a draw or a one-goal win, 1.5 for two
goals, `(11 + N) / 8` for `N` goals or more (the World Football Elo scale).

Between seasons:

- every rating is pulled towards the league average, keeping 80% of its
  distance from it, because squads change over the summer;
- promoted teams start from the average rating of the teams they replace.

## Usage

```python
from seriea.data import load_matches
from seriea.ratings.elo import compute_elo, final_ratings

matches = load_matches()
matches = matches.join(compute_elo(matches))  # home_elo, away_elo, home_elo_expected
final_ratings(matches)  # current table, also shown by `seriea ratings`
```

## From ratings to probabilities

A rating gap is not yet a forecast. Elo's expected score counts a draw as
half a win, so it cannot say how likely a draw is. The Elo *model*
(`src/seriea/models/elo.py`) adds that step: an ordered logistic regression,
fitted on the previous fifteen seasons, turns the pre-match gap into home,
draw and away probabilities. In that fit recent matches count more than old
ones (see [How old matches fade](#how-old-matches-fade)). How well it does
against the other models and the bookmakers is in
[evaluation.md](evaluation.md).

## How the settings were chosen

`seriea tune-elo` backtests the Elo model with every combination of these
values, 180 in all:

| Setting | Values tried |
|---|---|
| `k_factor` | 10, 15, 20, 25, 30, 40 |
| `home_advantage` | 20, 40, 60, 80, 100 |
| `carry_over` | 0.5, 0.6, 0.7, 0.8, 0.9, 1.0 |

Each combination is scored by the average RPS of its forecasts for the
seasons **2005-06 to 2014-15** only. The later seasons are kept for the final
evaluation, so that the choice of settings cannot flatter the results (see
[evaluation.md](evaluation.md#tuning-without-cheating)).

What the search found:

- **The landscape is flat at the top.** The best combination scored an RPS of
  0.19834, the old defaults (K 20, H 60, carry-over 0.8) 0.19848, ranked 37th.
  A difference of 0.00014 is tiny next to the gap between Elo and the
  bookmakers (about 0.006). Any reasonable setting works; what matters is to avoid the extremes. A fast
  K of 40 with a carry-over of 0.5 was the worst at 0.2007.
- **K 15 with carry-over 0.8** (or K 10 with 0.7) form the best group. We use
  K 15 and 0.8.
- **The home advantage barely matters.** Values from 20 to 100 score the same
  to the fourth decimal. Every team plays as many home matches as away ones,
  so the effect on ratings evens out, and the model learns the home advantage
  on its own when turning gaps into probabilities. The default stays at 60,
  close to the real home advantage of Serie A in the tuning seasons (about
  72 points, from the average score of home sides with a win counting 1 and
  a draw 0.5; it has since fallen to about 35).

With these settings the defaults ranked 4th of 180, level with the first
(0.19834). After phase 4 changed how the model is fitted (next section), the
search was run again: the defaults rank 3rd of 180, level with the first at
0.19831, so they were kept.

## How old matches fade

Football changes, and the clearest change in our data is the home advantage:
about 72 Elo points in 2005-15, about 35 in 2015-26. The ratings themselves
are not much affected by it (see above), but the *model* is: the ordered
logistic regression is where it learns how much playing at home is worth. If
every training match counts the same, the older seasons keep pulling that
estimate back towards the old, larger value.

So the regression is fitted with **time-decay weights**
(`src/seriea/recency.py`): each training match counts

```
weight = 0.5 ** (age_in_days / half_life_days)
```

where the age is counted back from the latest training match. With a
half-life of three years, a match from three years before counts half as
much, one from six years before a quarter. Nothing is thrown away; old
matches just count less and less. It is the same decay Dixon and Coles used
in their classic model of football scores (1997).

### How the half-life was chosen

`seriea tune-recency` backtests the model with every combination of a
training window and a half-life, keeping the rating settings above fixed:

| Option | Values tried |
|---|---|
| `seasons` (window) | 5, 10, 15, 20 |
| `half_life_days` | 90, 180, 365, 730, 1095, 1460, 2190, and `inf` (no decay) |

As for the settings, each combination is scored on **2005-06 to 2014-15**
only, and the rule was fixed before the search: the best RPS wins. A first
search stopped at a 15-season window, which won; since a winner at the edge
of a grid suggests that the grid is too narrow, the window was extended to
20 seasons and the search repeated. The winner did not change.

What the search found:

| Window | Half-life | RPS | Log loss |
|---|---|---|---|
| **15 seasons** | **1095 days (3 years)** | **0.19831** | **0.99423** |
| 15 seasons | 730 days | 0.19831 | 0.99423 |
| 10 seasons | 1095 days | 0.19832 | 0.99424 |
| 10 seasons (old default) | no decay | 0.19834 | 0.99445 |
| 15 seasons | 180 days | 0.19847 | 0.99511 |
| any | 90 days | 0.19872 | 0.99665 |

- **On the tuning seasons the gain is tiny**, as expected: in 2005-15 the
  home advantage was stable, so there was little drift to follow.
- **Half-lives from two to six years are all about equally good** (RPS 0.19831
  to 0.19834), one year is slightly worse (0.19835). Shorter ones are clearly
  worse: with a half-life of three or six months, only the last season or two
  really count, and the fitted numbers get noisy.
- The winner, **15 seasons with a half-life of 1095 days**, became the default
  of `EloModel`.

On the test seasons, where the home advantage did fall, the change helps a
little but consistently: see
[evaluation.md](evaluation.md#phase-4-letting-old-matches-fade).
