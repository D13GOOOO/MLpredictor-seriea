# Machine learning (phase 10)

Every model so far was given its form by hand: strengths, a half-life, a
correction for the missing regulars. This phase gives a learning method the
[feature table](features.md) and lets it find what matters by itself.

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
