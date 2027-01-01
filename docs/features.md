# The feature table (phase 9)

Each model before this phase looked at one kind of information: past scores, past odds,
who is missing. The machine learning models of phase 10 were given all of
it at once, to work out what matters. This phase prepared what they read:
**one row per match, 52 numbers known before kick-off**.

```bash
seriea features           # build data/processed/features.parquet (about a minute)
seriea features --check   # and verify that no feature looks ahead (a few minutes)
```

No forecast has changed, and nothing here says that a feature is *useful*:
that was the question of phase 10, whose answer is in
[learning.md](learning.md): almost none, once the past-odds model is known.

## What is in it

`src/seriea/features/table.py` lists the groups, `seriea features` prints them
with the share of values known.

| Group | Columns (for each side) | What they are | From |
|---|---|---|---|
| `elo` | `elo` | Elo rating ([ratings.md](ratings.md)) | 1993-94 |
| `form` | `played`, `points`, `scored`, `conceded` | Matches played this season; points and goals a match in the last 5 | 1993-94 |
| `chances` | `shots_for`, `shots_against`, `xg_for`, `xg_against` | Shots on target and xG a match in the last 10 | 2005-06, xG 2015-16 |
| `surprise` | `surprise`, `surprise_last` | Goal difference beyond the one the odds expected: average of the last 5, and the last match | 2005-06 |
| `venue` | `venue` | The same surprise over two years, only at home for the home side and only away for the away side | 2005-06 |
| `rest`, `cups`, `standings`, `travel`, `squad` | | The circumstances of phase 7 ([context.md](context.md), [cups.md](cups.md), [squads.md](squads.md)) | 1993-94, with neutral values where unknown |
| `missing` | `missing` | Regulars missing from the last squad ([players.md](players.md)) | 2013-14 |
| `missing_today` | `missing_today` | Regulars missing from today's squad | 2013-14 |
| `weather` | `rain`, `heat`, `wind` (one column each) | The weather at the stadium | 1993-94 |
| `two_speed`, `past_odds` | `..._goals`, and one `..._rho` | The goals our two best models expect, and the `rho` that turns them into probabilities ([review.md](review.md)) | 1993-94 |

**Why surprise and venue.** The model review said where something may be
left to find: *results the market has not priced yet, stakes and venue*. The
standings cover the stakes; these two groups cover the rest. Form counts
three wins against weak sides as three wins. Surprise does not, because the
odds knew who the opponents were.

**The lengths** (5 matches, 10, two years) and the least number of matches
that make an average are the usual ones, fixed before looking at any result.
They were not tuned.

## When each number is known

"Before kick-off" is not precise enough, so each group states its moment:

- **days before**: everything but the two below;
- **an hour before**: `missing_today`. The squads are published then, and a
  forecast made on Friday cannot use them;
- **match day**: `weather`. It was observed, while before the match there is
  only a forecast. For a match still to be played it is empty in the source
  and gets mild, neutral values.

The odds of the match itself are not in the table at all: they are the
benchmark. Nor is the result, so the saved file cannot leak it by accident.

## No feature looks ahead

The older tests cut the history short and check that nothing changes. That
finds a feature that reads *later* matches, but not one that reads the result
of the match *itself*, which is there in both tables. So there is now one
check, stricter, for every column (`columns_looking_ahead`):

1. take a day in the middle of a season;
2. from that day on, make every home side win 9-0 with absurd shots, xG and
   odds, and remove the line-ups (for `missing_today`, only the minutes);
3. build the table again: up to that day, that day included, no value may
   differ.

The tests run it on a made-up league, and also check that it catches features
that cheat on purpose. On the real table, on 25 December 2026:

| Nonsense from | Columns that changed |
|---|---|
| 16 January 2011 | none of 52 |
| 19 January 2020 | none of 52 |
| 25 October 2026 | none of 52 |

What it does not cover: the dates of cup matches, the summer transfers and
the weather are left as they are. When those are known is explained, and
tested, in their own modules.

**Checked again.** The groups `form`, `chances`, `surprise` and `venue` were
recomputed for 1,500 random matches with separate code that filters the table
match by match: 33,000 values, no difference.

## The same for past and coming matches

A model learns from the features of past matches and is used on those of the
next round, so the two must be computed by the same code. Matches without a
result can now stand at the end of the table: they get their features and
teach nothing (the Elo ratings and the standings used to stop there). A test
checks that a match has the same features before and after being played.

One difference is left. The forecasts of a round give all of its matches the
date of the first (see [fixtures.md](fixtures.md)), so a side that plays on
Monday looks a day or two less rested than it will be.

## For phase 10

- **Empty means unknown** in `form`, `chances`, `surprise`, `venue` and
  `missing`: the first matches of a season, or years without the data. The
  model must decide what to do. The circumstances of phase 7 have neutral
  values instead, because the goals models refuse empty ones: their full
  coverage before 1995-96 (cups) or 2005-06 (squads) is not knowledge.
- **The tuning seasons have no xG**, and only two of them have line-ups: a
  model tuned there cannot learn what those are worth.
- **Surprises on the ground are not centred on zero.** The average `venue` is
  −0.05 for home sides and +0.07 for away sides: over the years the odds
  expected slightly more from the home side than it got.
- `load_features(matches)` puts the features beside the matches, and refuses
  a table older than the data it comes from: after `seriea update`, run
  `seriea features` again.
