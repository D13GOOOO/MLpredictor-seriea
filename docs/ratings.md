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
| `k_factor` (K) | 20 | How much one match can move a rating |
| `home_advantage` (H) | 60 | Value of playing at home, in rating points |
| `initial_rating` | 1500 | Rating of every team in 1993-94, the first season |
| `carry_over` | 0.8 | Share of a team's distance from the average kept over the summer |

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

## First check, and what comes next

On the full history (11,876 matches) the expected scores already track the
real ones well. Among the matches where Elo gave the home side about 0.15, the
home side scored 0.17 on average; at about 0.92, it scored 0.92. In the middle
range it slightly underrates the home team (0.55 expected against 0.585
actual).

The settings above are standard values from the literature, **not yet tuned**.
Tuning them properly, and measuring how good the ratings really are as
predictions, needs the evaluation framework of phase 3: predictions are tested
only on matches the model has not seen, and compared with bookmaker odds.
