# Ensembles and calibration (phase 11)

Two ways of getting more out of the models we already have, without any new
information:

- **calibration**: if a model says 26% and it happens 28% of the time, correct
  what it says;
- **ensembles**: two models that are wrong in different ways can be better
  together than either alone.

**Outcome: both work.** Past-odds, calibrated, and two-speed mixed with Elo
passed every step: chosen on ten leagues and Serie A's old seasons, confirmed
on five second divisions never used before, and better on Serie A too. The
plan below is as it was written before starting; the results follow it.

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

## What the development leagues said

55,886 matches forecast, 2009-10 to December 2026. Gains are in log loss
unless said otherwise; "over the choice" is the step the rule looks at.

**Best forecast.** Past-odds: log loss 0.96685, RPS 0.19519; draws 24.4%
forecast, 25.0% observed.

| Candidate | Log loss | Gain over past-odds | Gain over the choice so far | Gain in RPS |
|---|---|---|---|---|
| 1. more draws | 0.96677 | 0.00008 ± 0.00004 | 0.00008 ± 0.00004: taken | 0.00000 ± 0.00001 |
| 2. more draws in balanced matches | 0.96657 | 0.00028 ± 0.00008 | 0.00020 ± 0.00007: taken | 0.00003 ± 0.00001 |
| **3. full recalibration** | **0.96640** | **0.00045 ± 0.00015** | 0.00017 ± 0.00012: taken | 0.00005 ± 0.00003 |
| 4. ensemble with two-speed and Elo | 0.96657 | 0.00028 ± 0.00017 | −0.00017 ± 0.00008: no | 0.00002 ± 0.00003 |

**Football data alone.** Two-speed: log loss 0.97699, RPS 0.19821; its draws
are right on average (25.0%).

| Candidate | Log loss | Gain over two-speed | Gain over the choice so far | Gain in RPS |
|---|---|---|---|---|
| 1. more draws | 0.97700 | −0.00002 ± 0.00002 | −0.00002 ± 0.00002: no | 0.00001 ± 0.00000 |
| 2. more draws in balanced matches | 0.97664 | 0.00034 ± 0.00008 | 0.00034 ± 0.00008: taken | 0.00009 ± 0.00001 |
| 3. full recalibration | 0.97554 | 0.00144 ± 0.00022 | 0.00110 ± 0.00020: taken | 0.00026 ± 0.00005 |
| **4. ensemble with Elo** | **0.97529** | **0.00170 ± 0.00028** | 0.00025 ± 0.00016: taken | 0.00032 ± 0.00007 |

Both choices beat their model by more than two standard errors, so both go on.
**Mixing models helps only where the odds are not used**: past-odds already
knows what two-speed and Elo know.

The gain of past-odds is not the same everywhere: it is negative in Germany,
France and Scotland. For Serie A's tuning seasons it is 0.00037.

### The frozen numbers

Learned once from all the 66,242 development matches from 2006-07. A
general-purpose optimiser finds the same ones.

| | | past-odds, recalibrated | two-speed with Elo |
|---|---|---|---|
| `s` | constant | +0.0191 ± 0.0108 | −0.0009 ± 0.0112 |
| `s` | tilt | +0.0308 ± 0.0115 | +0.0833 ± 0.0126 |
| `s` | tilt of Elo minus tilt | – | +0.2508 ± 0.0374 |
| `d` | constant | +0.0082 ± 0.0223 | −0.0185 ± 0.0208 |
| `d` | distance | −0.0854 ± 0.0161 | −0.0637 ± 0.0214 |
| `d` | draw | −0.3757 ± 0.0843 | −0.3083 ± 0.0951 |
| `d` | draw of Elo minus draw | – | +0.3345 ± 0.0977 |

For a forecast, `tilt` is log(p(home) / p(away)), `distance` its absolute value
and `draw` is log(p(draw)) minus the average of the other two logarithms.

In words: both models are a little too shy about the favourite (`tilt`
positive), give balanced matches too few draws and one-sided ones too many
(`distance` negative), and move their draws too much from match to match
(`draw` negative).

## What the confirmation said

Run once, after the numbers above were committed, on the 43,228 matches of the
five second divisions from 2006-07. Gains in log loss:

| | Matches | Past-odds, recalibrated | Two-speed with Elo |
|---|---|---|---|
| **All five** | 43,228 | **0.00044 ± 0.00015** (3.0 standard errors) | **0.00146 ± 0.00025** (5.8) |
| England | 11,304 | 0.00020 ± 0.00034 | 0.00088 ± 0.00046 |
| Spain | 9,449 | 0.00093 ± 0.00028 | 0.00192 ± 0.00054 |
| Germany | 6,264 | 0.00029 ± 0.00044 | 0.00073 ± 0.00067 |
| France | 7,485 | 0.00054 ± 0.00032 | 0.00166 ± 0.00062 |
| Italy | 8,726 | 0.00024 ± 0.00028 | 0.00208 ± 0.00061 |
| *RPS, all five* | | *0.00006 ± 0.00003* | *0.00029 ± 0.00006* |

**Both confirmed**, with gains of the size development had promised, positive
in every league, and a better RPS too. The draws move in the right direction
but not all the way: 29.1% observed, past-odds goes from 27.7% to 28.2%,
two-speed from 28.0% to 28.4%.

## What Serie A said

Run once, on the 4,340 matches from 2015-16 to 20 December 2026:

| | Log loss | Gain | RPS | Gain in RPS | Verdict |
|---|---|---|---|---|---|
| past-odds | 0.95374 | | 0.18985 | | |
| **past-odds + calibration** | **0.95251** | **0.00123 ± 0.00047** (2.6 standard errors) | **0.18969** | 0.00016 ± 0.00008 | **enters the forecasts** |
| two-speed | 0.96553 | | 0.19336 | | |
| **two-speed + elo** | **0.96212** | **0.00340 ± 0.00101** (3.4) | **0.19263** | 0.00074 ± 0.00024 | **enters the forecasts** |

The calibration is better in ten seasons of twelve, the mix with Elo in all
twelve. The gains are more than twice those of the other leagues. Part of that is
probably luck, and the shortage of draws in Serie A was known beforehand. The
size to expect in the future is that of the 43,228 matches of the
confirmation: 0.0004 and 0.0015.

An earlier start of the script had stopped on a mistake in joining two
tables, before any score was computed; the numbers above are the only ones
seen.

### The draws, before and after

Share of draws on the 4,339 matches that also have the bookmakers' odds, by
how far apart past-odds puts the two sides:

| Distance between the sides | Matches | Observed | past-odds | calibrated | two-speed | with Elo | bookmakers |
|---|---|---|---|---|---|---|---|
| 0 to 0.5 (balanced) | 1,336 | 30.6% | 28.1% | 29.6% | 27.6% | 29.3% | 28.7% |
| 0.5 to 1 | 1,150 | 29.0% | 26.5% | 27.2% | 26.4% | 27.2% | 26.7% |
| 1 to 1.5 | 823 | 22.8% | 23.7% | 23.7% | 24.4% | 24.2% | 23.7% |
| 1.5 to 2 | 553 | 19.0% | 20.2% | 19.7% | 21.6% | 20.5% | 19.6% |
| over 2 (clear favourite) | 477 | 12.8% | 15.0% | 14.1% | 17.6% | 15.6% | 14.6% |
| **All** | 4,339 | **25.2%** | 24.4% | 24.9% | 24.8% | 25.1% | 24.5% |

Better in every row but one, where past-odds does not move, and still not
all the way. The bookmakers' early odds show the same flaw. In a group of a
thousand matches the observed share is uncertain by more than a point, so
this is a hint and nothing more.

## What changed in the code

- `models/calibration.py` is new: a model corrected by five numbers and, with
  a partner, mixed with a second one by two more. In the package it gives the
  same probabilities as the study's own script, to the last digit.
- `seriea predict` uses past-odds + calibration, with the correction for the
  missing regulars on top. The package's version goes from 0.1.0 to **0.2.0**,
  and the record of the forecasts writes it on every line, so those of the
  old model can be told apart.
- `seriea evaluate` compares both new models with the others.
- **The season simulation does not change.** It draws scores, and this
  calibration only corrects the probabilities of the three results.

## What to take further

- **Mixing is worth it only without the odds.** Elo adds to two-speed; neither
  adds anything to past-odds.
- **A lead, not a finding:** if the bookmakers' early odds also give balanced
  matches too few draws, they could be calibrated in the same way. It would
  need a rule written first and leagues that have not been looked at; the
  English third and fourth divisions were left out here and are still unseen.
