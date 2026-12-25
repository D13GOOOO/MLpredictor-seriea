# Machine learning (phase 10)

Every model so far was given its form by hand: strengths, a half-life, a
correction for the missing regulars. This phase gives a learning method the
[feature table](features.md) and lets it find what matters by itself.

**Outcome: a negative result.** The correction chosen on the development
leagues was not confirmed on new ones, so it is not used, and the test seasons
were left alone. The plan below is as it was written before starting; the
results follow it.

## The plan, fixed in advance

Written on 25 December 2026, before the value of any feature was computed on
any match.

### The question

Our best forecast made days before a match is the **past-odds** model. Is there
anything in the feature table that it does not know? So the learning methods
do not start from nothing: they start from the past-odds forecast and learn a
**correction** to it. If the features are worth nothing, the correction is
zero and nothing gets worse.

```
log p(home)  =  past-odds'  +  s/2
log p(draw)  =  past-odds'  +  d
log p(away)  =  past-odds'  −  s/2         (then rescaled to add up to 1)
```

`s` moves the forecast between the two sides, `d` towards or away from the
draw.

### The matches

| Use | Leagues | Seasons |
|---|---|---|
| **Development**: everything is chosen here | Premier League, La Liga, Bundesliga, Ligue 1 | to December 2026 |
| | Serie A, tuning seasons | 2005-06 to 2014-15 |
| **Confirmation**: run once | first divisions of the Netherlands, Belgium, Portugal, Turkey, Greece and Scotland | 2005-06 to December 2026 |
| **Test**: run once, if confirmed | Serie A | 2015-16 to December 2026 |

The development leagues are not fresh: the model review already tried a
regression on similar features there, and found 0.0002. The six confirmation
leagues were used once, for the missing regulars, and never with any of these
features.

All files come from football-data.co.uk, from 2000-01 on so that ratings and
strengths have a past. The package does not download them.

### The features

Those that can be computed in every league: `elo`, `form`, `chances` (shots on
target), `surprise`, `venue`, `rest`, `standings`, `two_speed`, with the
definitions of phase 9, unchanged. Left out: `cups`, `travel`, `squad`,
`weather`, which exist for Serie A alone (phase 7 found no use for them, and
3,800 matches cannot say more), xG, which the confirmation leagues lack, and
the missing regulars, which already have a correction of their own.

For `s` each pair of columns enters as home minus away; for `d` as home plus
away. For the outputs of two-speed, both are taken against past-odds': what
one model says and the other does not. An unknown value counts as the average,
that is, as no information.

### The methods

1. **Recalibration.** No feature: only a constant and past-odds' own forecast,
   for `s` and for `d`. It shows how much of a gain is features and how much is
   past-odds being a little off.
2. **Regularised logistic regression**: recalibration plus features, each
   standardised, with a ridge penalty of 30, 100, 300, 1000 or 3000 (the
   constant is not penalised).
3. **Gradient boosting**: small trees added to the regression's forecast, with
   few settings, listed in the results.

Forecasts are made season by season: to forecast a season of any league, a
method learns from the earlier seasons of all the development leagues
together. The first season forecast is 2009-10.

### The rules

**On the development leagues.**

- Each group is tried alone on top of recalibration. A group is *useful* if it
  gains at least one standard error of RPS, the rule of every phase.
- The candidates are recalibration, the regression on all groups and the
  regression on the useful groups. The lowest RPS wins.
- Boosting replaces the winner only if it gains at least **0.0001** more, and at
  least two standard errors. It would bring a new dependency and thousands of
  numbers nobody can read: a smaller gain does not pay for them.
- The winner is trained once on all the development matches, and its weights
  are frozen and written down here.

**On the confirmation leagues.** The frozen weights must improve past-odds'
RPS by at least **two standard errors**. If they do not, the phase ends there,
with a negative result, and the test seasons are not touched.

**On Serie A from 2015-16**, against past-odds:

| Gain in RPS | Decision |
|---|---|
| at least one standard error | The correction enters the forecasts |
| between minus one and one | **Uncertain**: it stays out, and is judged again with the sealed matches of 2027 |
| minus one or less | Dropped |

### What can be expected

Little. In the review the same idea gained 0.00020 ± 0.00008 on 34,426
matches. On the 4,329 of Serie A the standard error would be about 0.0002, as
large as the gain: **even if the effect is real, the last test passes it only
about half of the time.** That is why the confirmation comes first and asks
for more.

## What the development leagues said

27,123 matches forecast, 2009-10 to December 2026. Past-odds has an RPS of
0.19795 there.

| Added to past-odds | Best ridge | RPS | Gain over past-odds | Gain over recalibration |
|---|---|---|---|---|
| recalibration alone | 3000 | 0.19795 | 0.00000 ± 0.00004 | – |
| `chances` | 300 | 0.19783 | 0.00012 ± 0.00007 | **0.00012 ± 0.00006** |
| `surprise` | 1000 | 0.19786 | 0.00008 ± 0.00006 | **0.00008 ± 0.00004** |
| `form` | 3000 | 0.19792 | 0.00002 ± 0.00005 | **0.00002 ± 0.00002** |
| `standings` | 3000 | 0.19794 | 0.00001 ± 0.00004 | 0.00001 ± 0.00001 |
| `elo` | 3000 | 0.19795 | 0.00000 ± 0.00004 | 0.00000 ± 0.00000 |
| `venue` | 3000 | 0.19795 | 0.00000 ± 0.00004 | 0.00000 ± 0.00000 |
| `two_speed` | 3000 | 0.19795 | 0.00000 ± 0.00004 | −0.00001 ± 0.00000 |
| `rest` | 3000 | 0.19796 | −0.00001 ± 0.00004 | −0.00002 ± 0.00001 |
| all groups | 1000 | 0.19781 | 0.00014 ± 0.00008 | 0.00014 ± 0.00006 |
| **the useful ones** (in bold above) | 1000 | **0.19779** | **0.00016 ± 0.00007** | 0.00016 ± 0.00006 |

The useful groups together win. The gain is positive in each of the five
leagues, from 0.00008 (La Liga) to 0.00035 (Serie A to 2014-15). Stakes,
venue and rest are worth nothing.

**Boosting is out.** Trees of 3 or 8 leaves, 50, 100 or 200 of them, learning
rate 0.02, at least 300 matches a leaf: the best of the six gains 0.00003 ±
0.00003 over the regression, and the rule asked for 0.0001. With more or
larger trees it gets worse.

### The frozen weights

Trained once on the 32,601 development matches from 2006-07. Each input is
taken minus its mean, divided by its spread, and multiplied by its weight; an
unknown one counts zero.

| | Input | Mean | Spread | Weight | Standard errors from zero |
|---|---|---|---|---|---|
| s | constant | 0.00000 | 1.00000 | +0.03431 | +2.4 |
| s | tilt | 0.49597 | 1.08574 | −0.03173 | −1.6 |
| s | played | −0.00061 | 0.35220 | −0.00699 | −0.5 |
| s | points | −0.05675 | 0.94033 | −0.02111 | −1.0 |
| s | scored | −0.04147 | 0.91461 | +0.01029 | +0.5 |
| s | conceded | 0.04030 | 0.82532 | −0.00402 | −0.2 |
| s | shots_for | −0.05624 | 1.71777 | +0.03931 | +2.2 |
| s | shots_against | 0.05632 | 1.49584 | −0.05608 | −3.5 |
| s | surprise | 0.00487 | 1.00018 | +0.01538 | +0.8 |
| s | surprise_last | 0.03987 | 2.23441 | +0.03964 | +2.8 |
| d | constant | 0.00000 | 1.00000 | +0.03050 | +2.3 |
| d | tilt_size | 0.92947 | 0.74894 | −0.02700 | −1.8 |
| d | draw | −0.27694 | 0.13871 | −0.02753 | −1.8 |
| d | played | 35.64688 | 21.51003 | −0.03225 | −2.7 |
| d | points | 2.74306 | 0.96626 | +0.01246 | +0.6 |
| d | scored | 2.70455 | 0.94558 | −0.01710 | −0.9 |
| d | conceded | 2.70396 | 0.87246 | +0.00521 | +0.3 |
| d | shots_for | 9.22266 | 2.27608 | −0.00625 | −0.4 |
| d | shots_against | 9.21894 | 2.12932 | +0.00731 | +0.5 |
| d | surprise | −0.00007 | 0.99667 | +0.01692 | +1.0 |
| d | surprise_last | 0.00002 | 2.24166 | +0.02822 | +2.2 |

`tilt` is past-odds' own log(p(home) / p(away)), `tilt_size` its absolute
value, `draw` its log(p(draw)) minus the average of the other two. The others
are the columns of the feature table, home minus away for `s`, home plus away
for `d`.

They make sense: past-odds slightly underrates a side that allows few shots,
or that has just done better than its odds.

**Known before the confirmation is run:** five of its six leagues have shots
only from 2017-18 (Scotland has them all). Before that the shots count as
unknown, so the confirmation is harder than the development was. The rule
stays as it is, on all the matches.

## What the confirmation said

Run once, after the weights above were committed, on the 33,641 matches of the
six leagues from 2006-07:

| | Matches | Past-odds | Corrected | Gain | Standard errors |
|---|---|---|---|---|---|
| **All six leagues** | 33,641 | 0.19309 | 0.19299 | **0.00009 ± 0.00005** | **1.8** |
| Netherlands | 6,197 | 0.19103 | 0.19101 | 0.00002 ± 0.00013 | 0.1 |
| Belgium | 5,508 | 0.20112 | 0.20110 | 0.00002 ± 0.00014 | 0.2 |
| Portugal | 5,726 | 0.18409 | 0.18403 | 0.00005 ± 0.00012 | 0.4 |
| Turkey | 6,564 | 0.20150 | 0.20116 | 0.00034 ± 0.00012 | 2.8 |
| Greece | 5,024 | 0.18303 | 0.18289 | 0.00014 ± 0.00012 | 1.1 |
| Scotland | 4,622 | 0.19643 | 0.19648 | −0.00006 ± 0.00017 | −0.3 |

**Not confirmed.** The rule asked for two standard errors and got 1.8. The
correction does not enter the forecasts, and **Serie A from 2015-16 was not
looked at**: the test seasons are not spent. No code was added to the package.

The gain is probably not zero, but it is half of what development promised,
and most of it comes from one league. Even taken at face value it is 6% of the
distance between past-odds and the bookmakers.

The shots are not to blame for their missing years: the gain is the same where
they are known (0.00010 ± 0.00008) and where they are not (0.00009 ± 0.00007).

**Checked again.** Separate code, match by match, gives the same corrected
probabilities on 3,000 random matches, and a general-purpose optimiser finds
the same weights. The first is no proof that the inputs are right: those come
from the package, whose features have their own check.

## What was learned

Everything below was looked at **after** the result, on the same ten leagues.
It is a list of leads, not of findings.

- **The feature table holds almost nothing that past-odds does not know.**
  The odds of a team's last matches already contain its form, its shots, its
  place in the standings. More complex learning does not help: there is
  nothing there for it to learn.
- **Only one side effect came back in the new leagues with the same weight**:
  the surprise of the last match (0.040 in development, 0.042 in the
  confirmation, both nearly three standard errors). The weights of the shots,
  the largest in development, came back at about a third or less.
- **Draws are the best lead, and it belongs to phase 11.** Past-odds gives
  them too little: 25.0% against 25.5% observed in development, 24.2% against
  24.8% in the confirmation. The shortage is all in balanced matches (27.8%
  against 29.4%), while clear favourites draw less than forecast. The RPS
  hardly sees this, the log loss does:

| On the six confirmation leagues | Gain in log loss | Gain in RPS |
|---|---|---|
| the frozen correction | 0.00086 ± 0.00022 | 0.00009 ± 0.00005 |
| recalibration alone, no features | 0.00045 ± 0.00011 | 0.00004 ± 0.00002 |

The log loss was not the score of the rule, and choosing it now because it
gives a better answer would be cheating. In development, recalibration alone
gained nothing in log loss either (0.00008 ± 0.00015). Phase 11 is about
calibration, and can ask this question properly: with a rule of its own
written first, and with **leagues not used yet** (the second divisions, for
example), since these ten have now all been seen. *Later: it did, and the
correction of the draws passed ([ensembles.md](ensembles.md)).*
