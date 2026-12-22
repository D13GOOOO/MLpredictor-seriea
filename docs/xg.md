# Expected goals (phase 8)

Goals are rare, so a result says little about how well a side played: a team
can create five clear chances and lose 0-1. *Expected goals* (xG) add up the
probability that each shot had of becoming a goal, and so measure the chances
created instead of the few that went in. A strength fitted on them should be
steadier. This phase fits the Dixon–Coles strengths on a mix of the two.

## The problem: no xG in the tuning seasons

Match xG exists from 2015-16 (see `docs/data.md`), and the project chooses
its settings on 2005-06 to 2014-15 only. Choosing the mix on the seasons that
have xG would mean choosing it on the test seasons, which the rules forbid.

What the tuning seasons do have, from 2005-06, is the number of **shots on
target**, a cruder measure of the same thing. So the settings are chosen with
shots on target in the place of xG, and then applied unchanged to the real
xG. The likely price is a share that is too cautious: xG measures chances
better than shots on target do, so it would probably deserve more weight than
they earn.

## The method

Written down before any model was tried on any season.

**1. The chances of a side in a match** come from the best source that has
both sides of that match, in this order:

| Order | Source | Seasons |
|---|---|---|
| 1 | Understat's xG | 2015-16 to 2024-25, 130 matches of 2025-26 |
| 2 | football-data.co.uk's xG | 2026-27 |
| 3 | Shots on target | from 2005-06, where there is no xG |
| 4 | None: the goals alone are used | before 2005-06, and a few matches |

The roadmap planned to fall back on goals where xG is missing; shots on
target are a better substitute, and cover the rest of 2025-26.

**2. Every source is put on the scale of goals.** A shot on target is worth
about 0.29 goals, and the providers do not agree with each other or, over
the years, with themselves (in 2018-19 to 2020-21 football-data.co.uk counts
three shots fewer per side and almost one more on target). So each week, for
each source and season, the chances are multiplied by

```
(goals scored + 100 × usual rate) / (chances + 100)      [shots on target: usual rate 0.29]
(goals scored + 100) / (xG + 100)                        [xG: usual rate 1]
```

over the matches of that season already played. The 100 stands for a few
matchdays of evidence, and keeps the factor sensible in August. Only the
overall level moves: who created more than whom does not change.

**3. The strengths are fitted on the mix**

```
(1 − share) × goals + share × chances
```

instead of the goals. The rest is the Dixon–Coles model as it is: weekly
refits, ridge prior, promoted teams, time decay. ρ describes real scores, so
it is still estimated on the goals. A share of 0 is exactly the Dixon–Coles
model of phase 6.

**Only shots on target, not all shots.** On the tuning seasons, given the
shots on target, each other shot goes with 0.011 ± 0.002 *fewer* goals: they
add nothing useful, and their definition changes over the years.

## The rule

1. On 2005-06 to 2014-15, search the share (0, 0.2, 0.4, 0.6, 0.8, 1), the
   half-life (180, 270, 365, 540 days) and the ridge (1, 3, 10) together: a
   steadier signal may deserve a shorter memory. The best RPS wins. A winner
   at the edge of the half-lives or ridges widens the grid.
2. The winner is kept only if it beats the Dixon–Coles model on those seasons
   by at least one standard error, the rule of `docs/context.md`.
3. Then, once, the test seasons: the model with the real xG, against
   Dixon–Coles, Elo and the bookmakers. The same model on shots on target
   alone is shown beside it, to tell what the real xG adds. Neither result
   changes the settings.

## The search

`seriea tune-xg`, 72 combinations on the 3,800 matches of 2005-06 to
2014-15, with shots on target as the chances. The best of each share:

| Share | Half-life (days) | Ridge | RPS | Log loss |
|---|---|---|---|---|
| 0 (goals only) | 365 | 3 | 0.19809 | 0.99413 |
| **0.2** | **270** | **3** | **0.19786** | **0.99336** |
| 0.4 | 270 | 3 | 0.19796 | 0.99365 |
| 0.6 | 270 | 1 | 0.19838 | 0.99494 |
| 0.8 | 270 | 1 | 0.19927 | 0.99768 |
| 1 (shots only) | 540 | 1 | 0.20047 | 1.00138 |

- **The winner is inside the grid** on all three settings, so one search was
  enough.
- **A small share is best.** Shots on target alone are clearly worse than
  goals alone. A likely reason is that they treat every shot alike, while
  good sides also create better ones.
- **The memory gets shorter**, as expected: 270 days instead of a year. With
  goals alone, 270 days are slightly worse than 365.
- **The rule keeps it, narrowly:** a gain over Dixon–Coles of
  0.00024 ± 0.00020, or 1.2 standard errors. The winner of 72 attempts is
  always somewhat flattered, so the test seasons matter here more than usual.

## Results on the test seasons

Evaluated once, after the settings were committed, on the 4,329 matches from
2015-16 to 14 December 2026:

| Model | Log loss | RPS | Brier |
|---|---|---|---|
| bookmakers (avg) | 0.9493 | **0.1885** | 0.5623 |
| **expected-goals** | 0.9668 | 0.1937 | 0.5741 |
| the same on shots on target only | 0.9671 | 0.1938 | 0.5742 |
| dixon-coles | 0.9676 | 0.1940 | 0.5746 |
| elo | 0.9683 | 0.1944 | 0.5753 |

- **The best model so far, by a little.** Match by match it beats
  Dixon–Coles by 0.00029 ± 0.00015 in RPS, about two standard errors: the
  gain seen on the tuning seasons, confirmed on matches that played no part
  in the choice. It is better in nine of the twelve seasons, level in two
  and worse in one (2025-26, by 0.0006). In log loss the gain is
  0.0008 ± 0.0005.
- **Still not clearly better than Elo:** 0.0007 ± 0.0005, though better in
  ten seasons of twelve.
- **A small step towards the bookmakers.** The gap goes from 0.0055 to
  0.0052, about 5% of it.
- **The real xG adds nothing measurable to shots on target** at this share:
  0.00007 ± 0.00011. With a weight of 0.2, a better measure of the chances
  cannot change much.
- **Over/under 2.5 goals improves too:** log loss 0.6877 against 0.6892 for
  Dixon–Coles (0.0015 ± 0.0004), and 0.6789 for the bookmakers.
- **Draws do not change:** 24.8% predicted, 25.3% observed. Strong away
  sides are still underrated: away wins forecast at 40-70% happen 3 to 7
  points more often.

## What this does not say

The share was chosen for shots on target, and the real xG may well deserve
more. The second search, below, looks into it. Phase 9 gives xG another
chance: as a column of the feature table, next to goals and shots.

The *model + market* track (`docs/market.md`) still uses the Dixon–Coles
model, with which its share was chosen.

## The second search: every share, on the real xG

Asked for by the project's owner after the results above: a share chosen on
shots on target may be wrong for the real xG, so every share is now tried on
the seasons that have it. This section was written before running it, but not
in ignorance: the test results of one setting (share 0.2) are already known.

**Choosing and judging on the same seasons, honestly.** The settings are
chosen again before each season, using only the seasons before it:

1. Every combination of share (0 to 1 in steps of 0.1), half-life (120, 180,
   270, 365, 540, 730 days) and ridge (1, 3, 10) is backtested from 2015-16
   onwards: 198 combinations.
2. For each season from 2018-19, the combination with the best RPS over all
   the seasons from 2015-16 to the one before is used. The first three
   seasons with xG are only used to choose.
3. The forecasts put together this way are compared, on the same matches,
   with the settings in use (0.2, 270 days, 3). No season is ever forecast
   with settings chosen on it.

**The rule.** If the season-by-season choice beats the settings in use by at
least one standard error, the combination with the best RPS over all these
seasons becomes the default; otherwise nothing changes. Either way the score
reported for the new choice is the season-by-season one: the best score of
the whole table, picked with hindsight, is flattered and is shown only as a
description. The matches from January 2027 stay sealed and will be the final
judge.

### The verdict

`seriea tune-xg-forward`, 3,190 matches from 2018-19 to 14 December 2026:

| Model | RPS |
|---|---|
| settings chosen season by season on the real xG | 0.19487 |
| settings in use (share 0.2, 270 days, ridge 3) | 0.19502 |
| dixon-coles | 0.19535 |

The gain is 0.00015 ± 0.00025, or 0.6 standard errors: **the rule does not
select it, and the settings stay as they are.** The choices themselves were
stable: 0.4, 270 days, ridge 1 for the first two seasons, then 0.5, 180 days,
ridge 1 for the other seven.

### Every share, with hindsight

The best half-life and ridge for each share, on all 4,330 matches from
2015-16. These numbers describe the past; being picked after the fact, they
are flattered and do not measure how good a setting is.

| Share | Half-life | Ridge | RPS | Gain over the settings in use |
|---|---|---|---|---|
| 0 | 365 | 3 | 0.19404 | −0.00029 ± 0.00015 |
| 0.1 | 270 | 3 | 0.19387 | −0.00013 ± 0.00006 |
| 0.2 | 270 | 1 | 0.19370 | +0.00004 ± 0.00009 |
| 0.3 | 270 | 1 | 0.19359 | +0.00016 ± 0.00009 |
| 0.4 | 270 | 1 | 0.19354 | +0.00021 ± 0.00013 |
| 0.5 | 180 | 1 | 0.19352 | +0.00022 ± 0.00025 |
| 0.6 | 180 | 1 | 0.19358 | +0.00016 ± 0.00030 |
| 0.7 | 180 | 1 | 0.19373 | +0.00001 ± 0.00036 |
| 0.8 | 180 | 1 | 0.19398 | −0.00023 ± 0.00043 |
| 0.9 | 270 | 1 | 0.19431 | −0.00056 ± 0.00045 |
| 1 | 270 | 1 | 0.19467 | −0.00092 ± 0.00052 |

- **The real xG does seem to deserve more than shots on target**, about half
  of the mix instead of a fifth. But the curve is nearly flat from 0.3 to
  0.6: the most there was to gain, even with hindsight, is 0.0002, a
  twenty-fifth of the gap to the bookmakers.
- **Neither the goals nor the chances are enough alone.** Both ends of the
  table are worse than the middle.
- **The season that decided it is 2025-26**, where the larger share did worse
  (0.2025 against 0.2012). In that season 250 of the 380 matches have no xG
  and use shots on target, for which the first search found a small share
  best.

That last point suggests a different share for each source: larger for xG,
smaller for shots on target. It is an idea born from looking at these
results, so these seasons can no longer test it fairly; it is written here
as a hypothesis, not tried.

*Later:* the model review tried it on four other leagues, where it holds, and
the two-speed model uses it: 0.7 for xG, 0.3 for shots on target
([review.md](review.md)).
