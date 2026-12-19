# Goals models

Models that forecast **goals**, not only results: how many each side is
expected to score, and from there the probability of every score, of each
result and of more than 2.5 goals. Phase 5 built the first of them, the
Poisson model; Dixon–Coles (phase 6) and the season simulation (phase 12)
will build on the same pieces.

## From expected goals to scores

If goals arrive at random moments at a steady average rate, the number a
side scores follows a **Poisson distribution**. With an average of `mean`
goals, the probability of exactly `k` is

```
P(k) = mean^k · e^(-mean) / k!
```

Taking the two sides as independent, the probability of a 2-1 is
P(home scores 2) × P(away scores 1). Doing this for every score from 0-0 to
10-10 gives a table; the home wins are the cells below its diagonal, the
draws the diagonal, the away wins the cells above it, and "over 2.5" every
cell with three goals or more (`src/seriea/models/scores.py`).

## The Poisson model

Each team has an **attack** and a **defence** strength
(`src/seriea/models/poisson.py`):

```
log(home goals expected) = intercept + home advantage + attack[home] − defence[away]
log(away goals expected) = intercept                  + attack[away] − defence[home]
```

This is the model of Maher (1982), a Poisson *generalised linear model* with
a log link. An attack of +0.2 means about 22% more goals than an average
team, a defence of +0.2 about 18% fewer conceded.

**Fitting: maximum likelihood with a ridge prior.** The strengths are those
that make the goals actually scored most likely, with a penalty pulling each
strength towards a *prior* value: 0 (an average team) for most teams, the
strength of the relegated teams for promoted ones. In Bayesian terms this is
the most probable value under a normal prior (a *MAP estimate*). The penalty
makes the strengths well defined, keeps teams with few matches from extreme
values, and gives newcomers a sensible start. The optimiser (L-BFGS) gets
the exact gradient of the objective, which a test checks against a numerical
one.

**Refitted every week.** Strengths change during a season, so the model
refits them every Monday on the matches of the previous two years played
before that day, and uses them for that week's matches: about 1,700 fits for
the whole history. Starting each search from the previous week's strengths
(a *warm start*) and preparing the data with numpy keeps a full pass under
ten seconds. As for every model, a test cuts the history short at several
points and checks that no expected goals change: nothing a match is given
depends on a later match.

**Promoted teams** start from the average strength of the teams they
replace, the rule the Elo ratings use too. A test checks that a newcomer
replacing the weakest team is expected to score less than one replacing the
strongest.

## How the settings were chosen

`seriea tune-poisson` backtests the model with every combination of

| Setting | Values tried |
|---|---|
| `window_days` | 365, 548, 730, 1095 |
| `ridge` | 1, 3, 10, 30 |

on the tuning seasons **2005-06 to 2014-15** only, with the rule fixed in
advance: the best RPS wins.

| Window | Ridge | RPS | Log loss |
|---|---|---|---|
| **730 days** | **10** | **0.19921** | **0.99952** |
| 548 days | 10 | 0.19926 | 0.99947 |
| 1095 days | 10 | 0.19938 | 0.99982 |
| 730 days | 3 | 0.19962 | 1.00104 |
| 365 days | 1 | 0.20136 | 1.00708 (worst) |

The winner sits inside the grid on both settings, so the grid was wide
enough. A ridge of 10 clearly beats both a lighter pull (teams overreact to a
few results) and a heavier one (teams all look alike). On the same seasons
the Elo model scores 0.19831: better already.

## Results on the test seasons

Evaluated once, after the choice, on the 4,329 matches from 2015-16 onwards
(`seriea evaluate`):

| Model | Log loss | RPS | Brier |
|---|---|---|---|
| bookmakers (avg) | 0.9493 | **0.1885** | 0.5623 |
| elo | 0.9683 | 0.1944 | 0.5753 |
| **poisson** | 0.9735 | 0.1956 | 0.5782 |

- **Poisson does not beat Elo.** Match by match its RPS is higher by
  0.0012 ± 0.0006, about two standard errors. It wins only three of the
  twelve seasons (2017-18, 2018-19 and, by a hair, 2021-22).
- **It underestimates draws.** It gives draws 23.6% on average, against
  25.3% observed; in the 20-30% band, where most matches fall, it predicts
  24.8% and sees 27.0%. This is the classic flaw of independent Poisson
  goals: low scores, and above all 0-0 and 1-1, are more common than the
  model allows. Correcting it is precisely what Dixon–Coles adds in phase 6.
- **It underrates strong away sides less than Elo.** Away wins forecast at
  40-60% happen 3-4 points more often than predicted, against 6 points for
  Elo: separate attack and defence strengths capture part of what a single
  rating misses.

### More than 2.5 goals

Because it forecasts goals, the model also answers *"will there be three
goals or more?"*, for which the bookmakers publish over/under odds:

| Forecast | Log loss | Brier |
|---|---|---|
| bookmakers (avg over/under odds) | **0.6789** | **0.2430** |
| Poisson model | 0.6912 | 0.2489 |
| share of "over" in all earlier seasons | 0.6948 | 0.2508 |

- **The scoring level is right:** 2.74 goals expected per match on average,
  2.74 scored.
- **The match-by-match signal is weak.** The Poisson model beats the
  historical share by 0.0037 ± 0.0031, which could be luck, while the
  bookmakers beat the Poisson model by 0.0123 ± 0.0021. Its probabilities of
  "over" vary too much from match to match (standard deviation 0.096,
  against 0.076 for the bookmakers): the team-by-team scoring estimates
  carry more noise than signal. Time-decay weights and the Dixon–Coles
  correction (phase 6), then xG (phase 7), are the natural next steps.
