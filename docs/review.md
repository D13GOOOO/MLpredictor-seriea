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
