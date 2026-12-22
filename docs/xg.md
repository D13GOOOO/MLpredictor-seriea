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
