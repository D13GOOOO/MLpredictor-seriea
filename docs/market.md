# Market information (phase 7.4)

The bookmakers are the benchmark every model here is measured against, and
they are 0.0055 of RPS ahead of the best of them (Dixon–Coles, see
`docs/goals.md`). This phase uses the market itself as information, in a
track of its own, *model + market*, always reported apart from the models
built on football data alone. It asks three questions:

1. Can the market's view be put in the form of our goals models, expected
   goals and a probability for every score, as the season simulation will
   need?
2. Does our model know anything the market does not?
3. How much is the news of the last days before a match worth (line-ups,
   injuries)? This sets the ceiling for sub-phase 7.5.

All three were fixed before looking at any result, with the selection rule
of phase 7.2 (`docs/context.md`).

## What the market offers, and when

From football-data.co.uk's files, already downloaded:

| Odds | Seasons | When they are taken |
|---|---|---|
| Average of many bookmakers: result (1X2) and over/under 2.5 goals | from 2005-06 | Friday afternoon for weekend matches, Tuesday for midweek ones: two or three days before kick-off |
| The same, at kick-off (*closing*) | from 2019-20 | kick-off |
| Pinnacle, early and closing | 2012-13 to mid 2025-26 | as above |

Only the early odds are known when a forecast is made days ahead, so the
track uses them; the closing odds serve to measure the late news.

## 1. The market's expected goals

`src/seriea/models/market.py`. With the margin removed, the four prices on
result and over/under give three independent probabilities: home win, away
win, more than 2.5 goals. The Dixon–Coles model turns two numbers, the
expected goals of the two sides, into exactly those probabilities. So for
each match the module finds the two expected goals whose probabilities come
closest to the market's (three equations, two unknowns: least squares,
solved for all matches at once by Gauss–Newton), with the match's `rho` as
the Dixon–Coles model estimated it from earlier weeks. The Asian handicap
was not used: it prices the goal difference again, which the result odds
already pin down.

The cost of the translation, against the market's own probabilities (on this
page the margin is always removed in proportion; the benchmark of `seriea
evaluate` has since moved to a better method, see [review.md](review.md)):

| Seasons | Market's probabilities | Market's expected goals | Difference |
|---|---|---|---|
| Tuning, 2005-06 to 2014-15 | 0.19249 | 0.19274 | +0.00025 ± 0.00011 |
| Test, 2015-16 onwards | 0.18853 | 0.18863 | +0.00011 ± 0.00004 |

Small (a twentieth of the gap between our model and the market): the
difference comes from the draw, whose share follows from the `rho` learned
from the scores rather than from the market. In exchange the market's view
now has a probability for every score, the form the season simulation
needs.

## 2. Does the model add anything to the market?

`MarketModel` combines the two views on the scale goals models work on, the
logarithm of the expected goals:

```
log(goals) = (1 − weight) × log(market's goals) + weight × log(model's goals)
```

`weight` is the model's share: 0 is the market alone, 1 the Dixon–Coles
model alone. The rule, fixed in advance (`src/seriea/evaluation/selection.py`):
the shares 0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75 and 1 are tried on the
tuning seasons, and the best is used only if it beats the market alone by at
least one standard error. `seriea tune-market` runs it:

| Model's share | RPS | Gain over the market alone | Standard error |
|---|---|---|---|
| 0 (market) | 0.19272 | – | – |
| 0.05 | 0.19280 | −0.00008 | 0.00004 |
| 0.10 | 0.19290 | −0.00019 | 0.00008 |
| 0.20 | 0.19317 | −0.00045 | 0.00015 |
| 0.30 | 0.19351 | −0.00080 | 0.00023 |
| 0.50 | 0.19444 | −0.00172 | 0.00039 |
| 1 (model) | 0.19809 | −0.00538 | 0.00079 |

**Every share of the model makes the market worse**, steadily, from the
smallest: the model knows nothing the market has not already priced. This
is the expected answer for a model built on results alone, now measured;
it says that the next gains, if any, must come from information the market
may weigh differently, not from a better treatment of the same results. The
track's default share is therefore 0 (`DEFAULT_WEIGHT`), and `seriea
evaluate` reports it apart, on the test seasons, as the market's expected
goals (table above).

### The same question for the two newest models

*Added on 23 December 2026.* Dixon–Coles was the best model when the table
above was made. The model review ([review.md](review.md)) added two better
ones, so the question was asked again, on the review's 34,426 development
matches (four other leagues, and Serie A up to 2014-15). Here the
probabilities are mixed directly, on a logarithmic scale, with the margin
removed by a power. The early odds alone score 0.19699:

| Model's share | two-speed | past-odds |
|---|---|---|
| 0.05 | −0.00003 ± 0.00001 | 0.00000 ± 0.00001 |
| 0.10 | −0.00006 ± 0.00002 | −0.00001 ± 0.00002 |
| 0.20 | −0.00018 ± 0.00004 | −0.00005 ± 0.00003 |
| 0.30 | −0.00036 ± 0.00007 | −0.00011 ± 0.00005 |

**The answer is still no.** Nor did any of these help:

- learning the best shares, season by season, from the earlier seasons;
- the closing odds in place of the early ones (every share is worse);
- looking apart at the first and last rounds, midweek matches, promoted
  teams, clear favourites, balanced matches, or each league: no share is
  clearly different from zero.

The best share for past-odds is 0.04 ± 0.06, for two-speed −0.05 ± 0.04: both
are nothing, within the error. No share passed on the development matches, so
the test seasons were not used. What could still beat the odds is information
that is in none of these models, not another way of reading past results.

## 3. What the late news is worth

The closing odds contain everything known at kick-off: line-ups, injuries,
the last moves of money. Against the odds of two or three days before, on
the same matches:

| Odds | Matches | Early | Closing | Gain of the closing odds |
|---|---|---|---|---|
| Average | 2,809 (2019-20 to 2026-27) | 0.19126 | 0.19075 | 0.00051 ± 0.00038 |
| Pinnacle | 5,127 (2012-13 to 2025-26) | 0.18918 | 0.18834 | 0.00084 ± 0.00030 |

(Matches from 2027 stay sealed, as everywhere.) The late news is worth
between 0.0005 and 0.0008 of RPS: about a seventh of the gap between our
model and the market. Two conclusions:

- **The market's edge is there days before the line-ups.** It comes from a
  better reading of the teams' strengths, not from late news.
- **A ceiling for sub-phase 7.5.** Even perfect knowledge of line-ups and
  injuries could close at most about 0.0008 of the gap, and only with
  information the free sources do not have with history.
