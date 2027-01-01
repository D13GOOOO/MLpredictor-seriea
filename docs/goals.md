# Goals models

Models that forecast **goals**, not only results: how many each side is
expected to score, and from there the probability of every score, of each
result and of more than 2.5 goals. Phase 5 built the first of them, the
Poisson model; Dixon–Coles (phase 6) and the season simulation (phase 13)
will build on the same pieces. The expected goals model (phase 8), which
learns from the chances created too, has [a page of its own](xg.md).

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
values, and gives newcomers a sensible start. The search uses Newton's
method, with the exact slope and curvature of the objective, and finds the
only solution in a few steps; a test checks that every derivative is zero
there.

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
  correction (phase 6), then xG (phase 8), were the natural next steps.

## The Dixon–Coles model

Phase 6 addresses the Poisson model's shortage of draws
(`src/seriea/models/dixon_coles.py`).

**The correction.** Real scores are not quite independent: 0-0 and 1-1 come
up more often, and 1-0 and 0-1 less often, than two independent Poisson
counts allow. Dixon and Coles (1997) captured this with one number, ρ, that
multiplies the four lowest scores, with λ and μ the expected goals of the
home and away side:

| Score | Factor |
|---|---|
| 0-0 | 1 − λμρ |
| 0-1 | 1 + λρ |
| 1-0 | 1 + μρ |
| 1-1 | 1 − ρ |

The four changes cancel out exactly, so the table still adds up to 1, and
every other score is untouched. A negative ρ moves probability from 1-0 and
0-1 to 0-0 and 1-1: more draws, the same expected number of goals.

**Learning ρ.** Every week, right after the attack and defence strengths
are refitted, ρ is set to the value that makes the window's scores most
likely given the expected goals those strengths imply. Each factor is a
straight line in ρ, so the log-likelihood is concave and its maximum unique:
a one-dimensional search finds it. Dixon and Coles estimated ρ together with
the strengths; estimating it afterwards is a common simplification, and a
mild one, since ρ only reshuffles probability among four scores. A test
simulates matches with ρ = −0.15 and checks that the estimate comes back
within 0.03 of it.

On Serie A the weekly ρ is negative in every season since 2015-16, between
−0.02 and −0.11 on average: the dependence Dixon and Coles described, of a
size in line with what is usually reported for European leagues.

**Time decay.** Phase 6 also gives the strengths the time-decay weights of
phase 4 (`src/seriea/recency.py`): within the window, a match counts half as
much every half-life. Because the strengths have a prior, the weights keep
their absolute size: a faded match is weaker evidence, and the prior counts
relatively more.

**Design.** `DixonColesModel` is the Poisson model with two methods
redefined: one computes ρ for each week, the other corrects each match's
score table. The weekly walk through the matches, the promoted teams and the
seal are shared (the *template method* pattern), so the two models cannot
drift apart.

### How the settings were chosen

`seriea tune-dixon-coles` searches the window, the ridge and the half-life
together, on the tuning seasons 2005-06 to 2014-15 only, with the usual rule:
the best RPS wins, and a winner at the edge of the grid means the grid moves
past that edge. It took three searches:

| Search | Windows (days) | Ridges | Half-lives (days) | Winner | RPS |
|---|---|---|---|---|---|
| 1 | 730 · 1095 · 1460 | 3 · 10 · 30 | 180 · 365 · 730 · none | 1460, 3, 365 | 0.19821 |
| 2 | 1095 · 1460 · 2190 · 2920 | 1 · 3 · 10 | 270 · 365 · 540 · none | 2920, 3, 365 | 0.19811 |
| 3 | 2920 · 4380 · 5840 | 3 | 365 | **5840, 3, 365** | **0.19809** |

- **Time decay matters most.** In the first search, the eighteen best
  combinations all have a half-life; the best without one ranks nineteenth.
  A half-life of one year wins every search.
- **The window stops mattering.** 4380 and 5840 days score the same to the
  fifth decimal: with a one-year half-life, a match twelve years old counts
  less than 0.03%. The decay decides how much the past counts.
- **A lighter ridge than the Poisson model's** (3 instead of 10): with decay,
  old evidence fades, so the prior needs to pull less.
- On these seasons the Dixon–Coles model (0.19809) is the first goals model
  to score better than Elo (0.19831).

### Results on the test seasons

Evaluated once, after the choice, on the 4,329 matches from 2015-16 onwards:

| Model | Log loss | RPS | Brier |
|---|---|---|---|
| bookmakers (avg) | 0.9493 | **0.1885** | 0.5623 |
| **dixon-coles** | 0.9676 | 0.1940 | 0.5746 |
| elo | 0.9683 | 0.1944 | 0.5753 |
| poisson | 0.9735 | 0.1956 | 0.5782 |

- **The best model up to phase 6, but level with Elo.** Match by match, Dixon–Coles
  beats Elo by 0.0004 ± 0.0005 in RPS: less than one standard error, a tie.
  It does better in six of the twelve seasons, four of them among the last
  six.
- **Clearly better than the Poisson model:** 0.0016 ± 0.0003 in RPS and
  0.0059 ± 0.0012 in log loss, five standard errors.
- **Where the gain comes from.** Taking the two changes one at a time:
  the Poisson model with the Dixon–Coles settings (decay, long window,
  lighter ridge) but no ρ scores 0.1941, almost all of the gain; ρ with the
  Poisson model's old settings scores 0.1956, no gain at all. In RPS, the
  improvement is the time decay.
- **What ρ does is fix the draws.** The average probability of a draw goes
  from 23.6% (Poisson) to 24.8%, against 25.3% observed; in the 20-30% band,
  where most matches fall, the model now predicts 25.6% and sees 26.7%.
  Better calibrated draws barely move the RPS, but they matter for scores and
  for the season simulation.
- **Over/under 2.5 goals:** log loss 0.6892, against 0.6912 for the Poisson
  model and 0.6789 for the bookmakers. It now beats the historical share of
  "over" by 0.0057 ± 0.0029, about two standard errors: a signal, if a weak
  one.
