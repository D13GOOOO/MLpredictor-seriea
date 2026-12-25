# Ensembles and calibration (phase 11)

Two ways of getting more out of the models we already have, without any new
information:

- **calibration**: if a model says 26% and it happens 28% of the time, correct
  what it says;
- **ensembles**: two models that are wrong in different ways can be better
  together than either alone.

## The plan, fixed in advance

Written on 25 December 2026, before any of the numbers below was computed.

### What is already known, and why it matters

Phase 10 found, after the fact, that the past-odds model gives **draws** too
little in balanced matches ([learning.md](learning.md)). It is a lead found by
looking at ten leagues, so those ten can no longer prove it. The model review
had also shown it on Serie A itself (24.4% forecast from 2015-16, 25.3%
observed): the last test below is therefore less blind than those of the
other phases, and cannot carry the decision alone. The proof has to come from
leagues nobody here has looked at.

### The two questions

| Track | Starts from | May mix in |
|---|---|---|
| **Best forecast** | past-odds | two-speed, Elo |
| **Football data alone** | two-speed | Elo |

Each track is judged on its own.

### The matches

| Use | Leagues | Seasons |
|---|---|---|
| **Development** | the ten first divisions of phase 10 (England, Spain, Germany, France, the Netherlands, Belgium, Portugal, Turkey, Greece, Scotland) | to December 2026 |
| | Serie A, tuning seasons | to 2014-15 |
| **Confirmation**, run once | **second divisions** of England, Spain, Germany, France and Italy | 2006-07 to December 2026 |
| **Test**, run once, if confirmed | Serie A | 2015-16 to December 2026 |

The second divisions have never been used in this project. They are not first
divisions: they are more balanced and have more draws. A correction that holds
there too is one about the model, not about a league. Their new teams come
from above as well as from below, while the models take every new team for a
promoted one: the forecasts of the first weeks will be a little worse, and
nothing is changed for it.

### The candidates

The same form as in phase 10. `s` moves the forecast between the two sides,
`d` towards or away from the draw:

```
log p(home)  =  base  +  s/2
log p(draw)  =  base  +  d
log p(away)  =  base  −  s/2         (then rescaled to add up to 1)
```

From the simplest to the richest, each containing the one before:

1. **More draws**: `d` is a constant.
2. **More draws in balanced matches**: `d` is a constant plus a multiple of the
   distance between the sides, `|log(p(home) / p(away))|`.
3. **Full recalibration**: also a constant and a multiple of
   `log(p(home) / p(away))` in `s`, and a multiple of the model's own draw in
   `d`.
4. **Ensemble**: also the disagreement with the other models of the track, on
   the sides in `s` and on the draw in `d`. This is a weighted geometric mean
   of the forecasts, recalibrated.

At most nine numbers, so no penalty is needed. They are learned by maximum
likelihood, season by season, from the earlier seasons of all the development
leagues together. The first season forecast is 2009-10.

### The score

**Log loss decides**, not the RPS as in the other phases. The RPS hardly sees
how much goes to the draw, which is the very thing being corrected. This is
chosen knowing that the log loss gave the better answer in phase 10; that is
why the ten leagues of phase 10 only serve for development here. The RPS keeps
a **veto**: nothing passes if it makes the RPS worse by more than one standard
error.

### The rules

**Development.** Start from the unchanged model and go through the candidates
in order: one replaces the current choice only if its log loss is better by at
least one standard error. If the final choice does not beat the unchanged
model by at least **two standard errors**, the track ends there. Otherwise its
numbers are learned once from all the development matches, frozen, written
down here and committed.

**Confirmation.** The frozen numbers must improve the log loss on all the
second divisions together by at least **two standard errors**. If they do not,
the track ends and Serie A is not touched.

**Serie A from 2015-16**, against the unchanged model:

| Gain in log loss | Decision |
|---|---|
| at least one standard error | The correction enters the forecasts |
| between minus one and one | **Uncertain**: it stays out, and is judged again with the sealed matches of 2027 |
| minus one or less | Dropped |

If it enters, it is applied to the model first, and the correction for the
missing regulars ([players.md](players.md)) on top of it, as it is.

At the end, whatever happened, every model in use is compared with the
bookmakers one last time.

### What can be expected

In phase 10 the third candidate gained 0.00045 ± 0.00011 of log loss on six
leagues, and next to nothing (0.00008 ± 0.00015) on the other five. On the
4,329 test matches of Serie A the standard error should be about 0.0003: a
real gain of that size passes the last test two times out of three. In RPS
nothing visible is expected, so this phase will not close the gap to the
bookmakers, which is measured in RPS. What it can give is draws one can
believe.
