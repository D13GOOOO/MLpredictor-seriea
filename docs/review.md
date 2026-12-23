# Model review

After phase 8 the whole project was reviewed: the code read again from the
data layer to the evaluation, every score recomputed, and new ways of lowering
the RPS searched for. This page records what was checked, what was tried and
how the choices were made.

## Are the published scores right?

Yes. A second implementation was written from scratch, sharing no code with
the package: it reads the raw files again, fits the strengths with another
algorithm (exact Newton steps instead of L-BFGS) and has its own Elo ratings,
score tables and scores. On the same 4,329 test matches:

| Model | RPS, package | RPS, second implementation |
|---|---|---|
| bookmakers (avg) | 0.188527 | 0.188527 |
| expected-goals | 0.193722 | 0.193723 |
| dixon-coles | 0.194017 | 0.194017 |
| elo | 0.194410 | 0.194410 |
| poisson | 0.195640 | 0.195639 |

No look-ahead was found. One thing was not as good as it could be: the
**bookmakers' margin**, removed in proportion, left the benchmark slightly too
easy (below).

## Where the new ideas were tried

The tuning seasons hold 3,800 matches, too few to see a gain of 0.0002, and
the test seasons have been looked at by eight phases. So the ideas were tried
on matches that are neither:

- the **Premier League, La Liga, the Bundesliga and Ligue 1** from 2005-06 to
  December 2026, from football-data.co.uk, with Understat's xG from archived
  copies where they exist (2014-15 on; Ligue 1 lacks three seasons);
- **Serie A's tuning seasons**, 2005-06 to 2014-15.

Together 34,426 matches with odds. **Serie A from 2015-16 played no part.**
These leagues are used only to choose; the package does not download them.

## What was found there

RPS on the development matches:

| Model | RPS | Gain over the current model |
|---|---|---|
| expected-goals, as in phase 8 | 0.20114 | – |
| the same with shares 0.7 for xG, 0.3 for shots | 0.20077 | 0.00037 ± 0.00008 |
| **two-speed**: those shares and two memories | 0.20041 | 0.00073 ± 0.00009 |
| **past-odds**: strengths from the odds of past matches | 0.19836 | 0.00278 ± 0.00022 |
| bookmakers (avg), margin removed in proportion | 0.19717 | |
| bookmakers (avg), margin removed by a power | 0.19699 | |

**A share for each source.** The hypothesis left open in `docs/xg.md` holds in
the other leagues: xG deserves most of the mix (0.6 to 0.8 are level), shots
on target 0.2 to 0.4.

**Two memories.** One half-life has to serve both a team's long-run level and
its form. The two-speed model fits the strengths twice: slowly (half-life of
1095 days, ridge 20), then quickly (180 days, ridge 10) with the slow
strengths as the prior, instead of an average team. A team is its long-run
self until recent matches say otherwise.

**The odds of past matches.** Before a match the odds of all the *earlier*
matches are public, and they hold what the bookmakers think of each team, with
far less noise than a score. The past-odds model turns the closing odds of
every past match into expected goals (`docs/market.md`) and fits the strengths
on them with a half-life of 12 days, next to the goals (one match's odds weigh
as 300 scores). It never sees the odds of the match it forecasts, so it also
works for matches that have none yet, such as those of a season simulation. It
is not a model of football data alone: it learns from the bookmakers, and is
reported as such.

**The margin.** Dividing the inverse odds by their sum takes the same share
from favourites and long shots, while bookmakers load more on the long shots.
Raising the three inverse odds to a common power that makes them add up to 1
gives better probabilities: 0.00018 ± 0.00005 of RPS.

**Tried and left out**, with the gain over the model they were added to:

| Idea | Gain |
|---|---|
| Refitting every day instead of every week (past-odds) | 0.00008 ± 0.00003, for several times the computing |
| A separate, slower home advantage | 0.00003 ± 0.00006 |
| Extra ageing of the evidence over the summer | none |
| Promoted teams keep their prior for a second season | 0.00007 |
| Mixing in 20% of Elo (two-speed) | 0.00010 ± 0.00004: for phase 11 |
| Mixing the two new models | none |
| A regression on results not priced yet, stakes and venue (past-odds) | 0.00020 ± 0.00008: for phases 9 and 10 |
| Gradient boosting on top of that regression | 0.00006 ± 0.00002 more |

## The rule for the test seasons

Written before either model was run on Serie A from 2015-16.

1. The settings are frozen as above. The two models are run **once** on the
   test seasons, whatever comes out.
2. Two-speed replaces expected-goals as the best model on football data alone
   if it beats it by at least one standard error.
3. Past-odds becomes the best model without the match's own odds by the same
   rule, against the better of the two others.
4. The bookmakers' benchmark uses the power method from now on, because it
   was better on the development matches, whatever it does on the test ones.

Many ideas were tried here, so the gains above are flattered; the test
seasons say what they are worth in Serie A.

## What the test seasons said

Run once, after the rule above was committed. The same 4,329 matches as
always, 2015-16 to 14 December 2026:

| Model | Log loss | RPS | Gap from the bookmakers |
|---|---|---|---|
| bookmakers (avg), margin removed by a power | 0.9479 | **0.1881** | – |
| bookmakers (avg), margin removed in proportion | 0.9493 | 0.1885 | +0.0004 ± 0.0001 |
| **past-odds** | 0.9536 | 0.1897 | +0.0016 ± 0.0005 |
| **two-speed** | 0.9655 | 0.1933 | +0.0052 ± 0.0006 |
| expected-goals | 0.9668 | 0.1937 | +0.0056 ± 0.0007 |
| dixon-coles | 0.9676 | 0.1940 | +0.0059 ± 0.0007 |
| elo | 0.9683 | 0.1944 | +0.0063 ± 0.0008 |

| Comparison | Gain in RPS | Rule |
|---|---|---|
| two-speed against expected-goals | 0.00043 ± 0.00032 | passed |
| past-odds against two-speed | 0.00355 ± 0.00050 | passed |

- **Past-odds is a real step forward.** Seven standard errors, better than
  two-speed in all twelve seasons, and about 70% of the gap to the
  bookmakers closed. In 2021-22 it was level with them.
- **Two-speed is a small one, and not a certain one.** It passes the rule,
  which asks for one standard error, with 1.3. It is better than
  expected-goals in only six seasons of twelve. What supports it is the gain
  of eight standard errors in the development matches; Serie A alone would
  not be enough to claim it.
- **The fairer benchmark is harder to beat**, by 0.0004. Gaps from the
  bookmakers published before this review were measured against the easier
  one, and are that much too small.
- **On goals** (more than 2.5), the log loss goes from 0.6877
  (expected-goals) to 0.6848 (two-speed) and 0.6823 (past-odds); the
  over/under odds have 0.6789.
- **Still wrong:** strong away sides are underrated. Away wins forecast at
  40-70% happen 4 to 9 points more often with two-speed, 4 to 7 with
  past-odds. Past-odds also gives draws a little too little: 24.4%, against
  25.3% observed.

**Checked again.** The second implementation gives 0.18976 for past-odds
(0.18975 in the package) and 0.19330 for two-speed (the same). Its
expected goals are not identical to the package's, because it reads the
prices with another formula and also uses the single-bookmaker odds of the
years before 2005. As a test for look-ahead, all the odds, scores, shots and
xG from a match onwards were replaced with nonsense, at three points of the
real table: no forecast up to the end of that week changed.

## What changed in the code

- `models/two_speed.py` and `models/past_odds.py` are new, and `seriea
  evaluate` compares them with the others.
- `models/poisson.py` finds the strengths with **Newton's method** instead of
  L-BFGS, which stopped a little early: single probabilities were off by up
  to 0.0009, with no effect on the average scores.
- `BookmakerModel` removes the margin with a power. The *model + market*
  track keeps the proportional method, with which its share was chosen.

## What to take into the next phases

- **Two best models, for two questions.** Two-speed answers "how far do
  football data alone go?". Past-odds answers "what is the best forecast
  before a match has odds?", and is the natural engine of the season
  simulation (phase 13). (*Later:* both gained a correction for the missing
  regulars, see [players.md](players.md).)
- **Phases 9 and 10** should aim at what past-odds does not know yet: results
  the market has not priced, stakes and venue. The development matches
  promise 0.0002, and next to nothing more from gradient boosting.
- **Phase 11** has little to gain from mixing with Elo (0.0001).
- **How much is left.** Past-odds is 0.0016 from the early odds. Part of that
  must be the news of the week, which no earlier match can hold.
