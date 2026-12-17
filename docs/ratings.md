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
fitted on the previous ten seasons, turns the pre-match gap into home, draw
and away probabilities. How well it does against the other models and the
bookmakers is in [evaluation.md](evaluation.md).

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

With these settings the defaults rank 4th of 180, level with the first
(0.19834).
