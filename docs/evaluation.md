# Evaluation

How we measure whether a forecast is any good, and what the measurements say
so far.

## The question

Every model in this project answers the same question about a match: *how
likely is a home win, a draw and an away win?* The answer is three
probabilities that add up to 1, the **forecast** (format defined in
`src/seriea/forecasts.py`).

A forecast cannot be judged by a single match: a 70% favourite that loses
was not necessarily wrong, since 70% means losing three times out of ten.
What can be judged is a model's forecasts over *many* matches, and to do that
honestly two things are needed: a fair test, and the right scores.

## A fair test: walk-forward backtesting

A model must never be tested on matches it has learned from. The original
notebook this project replaced did exactly that, and its results meant
nothing. Here every model is tested with a **walk-forward backtest**
(`src/seriea/evaluation/backtest.py`):

1. To forecast season 2020-21, the model is trained on the seasons up to
   2019-20 only.
2. It then receives the matches of 2020-21 **with their outcomes removed**:
   no score, no result, no statistic recorded during the match (shots, xG,
   cards...). It sees what was known before kick-off: the teams, the date and
   the bookmakers' odds.
3. Its forecasts are checked (three probabilities per match, adding up to 1)
   and stored. Then the backtest moves on to 2021-22, now training on 2020-21
   too.

Some information changes *during* a season. Elo ratings, for instance, move
after every match. Models compute that kind of information for the whole
table at once, under a strict rule: the value attached to a match may only
depend on matches played before it. The tests check this for each model by
recomputing the values on a history cut short at several points and making
sure nothing changes.

## The right scores

All three scores are *proper scoring rules*: a model gets the best score by
reporting the probabilities it really believes, never by exaggerating or
hedging. Lower is better for all of them.

| Score | What it measures | Knowing nothing (1/3 each) |
|---|---|---|
| **RPS** (ranked probability score) | The standard in football research. Knows that the outcomes are ordered: leaning towards a draw when the home side wins is less wrong than leaning towards an away win. | 0.2357 |
| **Log loss** | Minus the log of the probability given to what happened. Punishes confident mistakes hardest. | 1.0986 |
| **Brier score** | Sum of the squared differences between probabilities and outcome. | 0.6667 |

We do not use **accuracy** (how often the favourite won). It cannot tell a
60% forecast from a 90% one, so it rewards confidence rather than
correctness.

Beyond scores, **calibration tables** check whether probabilities mean what
they say: of all the matches given "about 30%" for an away win, did about 30%
end in one?

Finally, to tell a real difference between two models from luck, we compare
them **match by match**: the average of the per-match differences, and its
standard error. A gap smaller than about two standard errors could be chance.

## The models so far

| Model | What it knows | Code |
|---|---|---|
| `uniform` | Nothing: 1/3 each. Any model must beat it. | `models/baselines.py` |
| `frequencies` | How often each result happened in the last 5 seasons: that home sides win more, but not who is playing. | `models/baselines.py` |
| `elo` | Each team's Elo rating before the match. The rating gap is turned into three probabilities by an ordered logistic regression fitted on the previous 15 seasons, where a match counts half as much every three years it ages. | `models/elo.py`, `models/ordered_logit.py` |
| `poisson` | Each team's attack and defence strength, refitted every week on the previous two years with a ridge prior; goals as Poisson counts, so it forecasts scores too. | `models/poisson.py`, `models/scores.py` |
| `dixon-coles` | The Poisson model with time-decay weights (half-life of one year) and the Dixon–Coles correction for low scores, its ρ re-estimated every week. | `models/dixon_coles.py`, `models/scores.py` |
| `expected-goals` | The Dixon–Coles model with its strengths fitted on 80% goals and 20% chances created: xG, or shots on target where there is none (half-life of 270 days). | `models/expected_goals.py` |
| `two-speed` | The expected goals model with two memories: long-run strengths (half-life of three years) as the starting point of the recent ones (six months). xG weighs 70% of the mix, shots on target 30%. | `models/two_speed.py` |
| `past-odds` | The bookmakers' odds of matches **already played**, next to goals and chances. Never the odds of the match it forecasts, but its knowledge comes from the bookmakers: it is not a model of football data alone. | `models/past_odds.py` |
| `past-odds + absences`, `two-speed + absences` | The two models above, corrected for the regulars missing from each side's last squad ([players.md](players.md)). They need the table of line-ups. | `models/absences.py` |
| `past-odds + calibration` | Past-odds with its probabilities put right, the draws above all ([ensembles.md](ensembles.md)). The model behind `seriea predict`, with the correction for the absences on top. | `models/calibration.py` |
| `two-speed + elo` | Two-speed mixed with Elo, and calibrated: the best on football data alone. | `models/calibration.py` |
| `bookmakers` | The betting odds, with the bookmaker's margin removed by a power (see [review.md](review.md)). The benchmark to beat. | `models/bookmakers.py` |

## Results

Run them yourself with `seriea evaluate`.

### 2015-16 to 2026-27 (test seasons)

The 4,339 matches with average pre-match odds (all of them except one in
2021-22), up to 20 December 2026:

| Model | Log loss | RPS | Brier | RPS gap from bookmakers |
|---|---|---|---|---|
| bookmakers (avg) | 0.9481 | **0.1882** | 0.5616 | — |
| past-odds + calibration + absences | 0.9520 | 0.1895 | 0.5645 | +0.0013 ± 0.0005 |
| past-odds + calibration | 0.9525 | 0.1897 | 0.5648 | +0.0014 ± 0.0005 |
| past-odds + absences | 0.9532 | 0.1897 | 0.5651 | +0.0014 ± 0.0005 |
| past-odds | 0.9537 | 0.1898 | 0.5655 | +0.0016 ± 0.0005 |
| two-speed + elo + absences | 0.9612 | 0.1923 | 0.5706 | +0.0041 ± 0.0006 |
| two-speed + elo | 0.9621 | 0.1926 | 0.5712 | +0.0044 ± 0.0006 |
| two-speed + absences | 0.9645 | 0.1930 | 0.5725 | +0.0048 ± 0.0006 |
| two-speed | 0.9655 | 0.1933 | 0.5732 | +0.0051 ± 0.0006 |
| expected-goals | 0.9668 | 0.1938 | 0.5741 | +0.0055 ± 0.0007 |
| dixon-coles | 0.9676 | 0.1941 | 0.5747 | +0.0058 ± 0.0007 |
| elo | 0.9683 | 0.1944 | 0.5753 | +0.0062 ± 0.0008 |
| poisson | 0.9736 | 0.1957 | 0.5783 | +0.0075 ± 0.0008 |
| frequencies | 1.0775 | 0.2316 | 0.6524 | +0.0434 ± 0.0021 |
| uniform | 1.0986 | 0.2357 | 0.6667 | +0.0475 ± 0.0022 |

Up to phase 8 the margin was removed in proportion, which made the
bookmakers look slightly worse (0.1885). The pages of the single phases, and
the sections below, keep the numbers of their time, on up to ten matches fewer.

What this says:

- **Elo captures most of what there is to know.** It closes about 86% of the
  gap between the historical frequencies and the bookmakers (0.0434 → 0.0062
  in RPS).
- **The bookmakers are still clearly better than any model of football data
  alone.** The gap of the best one, two-speed + elo, is seven standard errors,
  so it is not luck, and the bookmakers beat Elo in *every one* of the twelve
  seasons (`seriea evaluate` shows the season-by-season table). This is
  expected: they know about injuries, suspensions, rotation and
  transfers, while Elo only knows past results.
- **Most of what they know about the teams can be learned from their past
  odds.** Past-odds closes about 70% of the gap without seeing the price of
  the match itself.
- **Closing odds are only slightly better than pre-match ones.** On the 2,477
  matches that have all of them (2019-20 to mid 2025-26), Pinnacle's closing
  odds and the average closing odds both score 0.1897, the average pre-match
  odds 0.1902 and Elo 0.1959. Most of what the market knows is already in the
  price days before the match.

### Calibration of the Elo model, and the vanishing home advantage

Up to phase 3, the calibration table of `seriea evaluate` showed a consistent
pattern: Elo gave the **home side a few points too much**. When it said 75%,
the home side won about 69% of the time. It also gave the **away side a few
points too little**: at 45-60% the away side won 5-6 points more often than
predicted.

The cause of the first problem is in the data. Measured in Elo points, the
home advantage in Serie A was about **72 points** in 2005-15, but only **35
points** in 2015-26 (27 since 2020-21). The model learned the home advantage
from the previous 10 seasons, all counting the same, so it kept expecting more
than there was. In the tuning seasons, where the home advantage was stable, a
shorter training window made no difference, so the window was not changed
after looking at the test seasons: doing so would have tuned the model on the
very matches used to judge it.

### Phase 4: letting old matches fade

Phase 4 addressed this the principled way: the model now fits its
probabilities with **time-decay weights**, so that a training match counts
half as much for every three years of age (the method, and how the half-life
was chosen on the tuning seasons only, are in
[ratings.md](ratings.md#how-old-matches-fade)). After the choice was made,
the new model was compared with the old one on the test seasons, once:

| Elo model | Log loss | RPS | Brier |
|---|---|---|---|
| before: 10 seasons, all counting the same | 0.9691 | 0.1947 | 0.5759 |
| after: 15 seasons, half-life of 3 years | **0.9683** | **0.1944** | **0.5753** |

- **A small but real gain.** Match by match, the new model's RPS is lower by
  0.0003 ± 0.0001: three standard errors, so not luck. It does better in 8
  of the 12 seasons, and is worse by more than 0.0001 only in 2026-27, a
  season still in progress (150 matches). It closes only about 5% of the
  remaining gap to the bookmakers, though.
- **The home edge moves the right way, but not all the way.** Between two
  equally rated teams, the old model gave the home side an edge (P(home win)
  minus P(away win)) of 0.17 on average over the test seasons, the new one
  0.15. The edge actually observed (share of home wins minus share of away
  wins) was 0.11 on average, with large swings from one season to the next
  (0.04 to 0.18). In the calibration table, the home wins forecast at 20-50%
  are now 1-2 points from what happened instead of 2-3.
- **Why not more?** The probabilities are refitted once per season, before it
  starts, so they cannot follow a change during the season. And the half-life
  was chosen on seasons with no drift to follow, so it is a cautious one.
  Choosing a shorter one by looking at the test seasons would have been
  cheating.
- **The away side is still underrated.** At 40-60% the away side still wins
  about 6 points more often than predicted, with or without decay. This is
  not about the home advantage, then: the model seems to underrate strong
  teams playing away. A question for the next models (phase 5 onwards), which
  rate attack and defence separately.

### Phase 5: the Poisson goals model

The Poisson model ranks just behind Elo (+0.0012 ± 0.0006 in RPS, match by
match). Its calibration table shows why: it gives draws too little (23.6% on
average against 25.3% observed), the classic flaw of independent Poisson
goals that Dixon–Coles corrects in phase 6. It also forecasts goals: on
"more than 2.5 goals" the bookmakers' over/under odds remain far better. The
whole analysis is in [goals.md](goals.md).

### Phase 6: Dixon–Coles and time decay

The Dixon–Coles model was the best up to then, but only level with Elo
(−0.0004 ± 0.0005 in RPS). It is clearly better than the Poisson model
(−0.0016 ± 0.0003), and taking the changes one at a time shows why: almost
all of the gain comes from the time-decay weights, while the correction for
low scores fixes the draws (24.8% predicted on average, 25.3% observed,
against 23.6% for Poisson) without moving the RPS. Details in
[goals.md](goals.md#the-dixoncoles-model).

### Phase 8: expected goals

Fitting the strengths on 80% goals and 20% chances created makes the best
model so far: 0.00029 ± 0.00015 of RPS better than Dixon–Coles, in nine seasons
of twelve. The tuning seasons have no xG, so the share was chosen there with
shots on target in its place. A second search on the real xG, choosing the
settings again before every season on the seasons before it, did not clearly
improve on them (0.00015 ± 0.00025). Details in [xg.md](xg.md).

### The model review

After phase 8 every score was recomputed with a second, independent
implementation (they agree), and new ideas were tried on 34,426 matches of
other leagues and of the tuning seasons. Two became models: **two-speed**
(0.00043 ± 0.00032 better than expected-goals: small, and not certain on
Serie A alone) and **past-odds** (0.00355 ± 0.00050 better than two-speed, in
all twelve seasons). The whole story is in [review.md](review.md).

### Who is missing

The first information that adds to the bookmakers' own early odds: the share
of its regulars that a side was missing in its last match. Fixed in advance
and confirmed on six leagues never used before, it then passed on Serie A for
both of the best models, narrowly (0.00019 ± 0.00016 for past-odds, 0.00037 ±
0.00021 for two-speed, on the 3,735 matches where it is known). The whole
story, cautions included, is in [players.md](players.md).

**In the last hour**, once the squads are published, the same idea is worth
much more. These forecasts are reported apart, because the early odds do not
know the squads:

| Model | RPS | With today's squads | Gain |
|---|---|---|---|
| bookmakers (avg), early | 0.1881 | 0.1876 | 0.0005 ± 0.0002 |
| past-odds | 0.1897 | 0.1887 | 0.0010 ± 0.0003 |
| two-speed | 0.1933 | 0.1920 | 0.0013 ± 0.0003 |
| bookmakers (avg_close), from 2019-20 | 0.1905 | 0.1902 | 0.0003 ± 0.0001 |

The last row is the first improvement of this project on the **closing** odds.
It was confirmed on six leagues never used before, and holds against
Pinnacle's too.

### Phase 10: machine learning

A regression on the feature table and gradient boosting were tried as
corrections of past-odds, on other leagues only. The regression gained
0.00016 ± 0.00007 where it was chosen and 0.00009 ± 0.00005 on six new leagues,
short of the two standard errors asked. It was therefore never run on the test
seasons, which are not spent. The whole story is in
[learning.md](learning.md).

### Phase 11: ensembles and calibration

Correcting past-odds, whose draws were too few in balanced matches, and mixing
two-speed with Elo both passed three tests: ten leagues where they were chosen,
five second divisions never used before, and Serie A (log loss better by
0.00123 ± 0.00047 and 0.00340 ± 0.00101, RPS by 0.00016 ± 0.00008 and 0.00074 ±
0.00024). With the squads of the last hour on top, past-odds reaches 0.1887,
0.0004 ± 0.0005 behind the early odds, which do not know those squads, and
two-speed with Elo 0.1914. Here the log loss decided, because the RPS hardly sees the draws;
the choice was made before the tests. The whole story is in
[ensembles.md](ensembles.md).

### The sealed final check

Since phase 6, every evaluation and tuning command leaves out the matches
played from 1 January 2027 onwards, and says so when there are any
(`src/seriea/evaluation/holdout.py`). As more models are compared on the
same test seasons, the best of them is slightly flattered by luck; matches
that no choice was based on give the final model a clean judge. They will be
opened once, at the end of the 2026-27 season, by `seriea final-check`
(`src/seriea/evaluation/final_check.py`), which until then refuses to run. The
models judged, the questions and what will be done with the answers were written
down before the first of those matches: [final-check.md](final-check.md).

## Tuning without cheating

Choosing a model's settings is also a form of learning, so it must not use
the test seasons. The seasons are split in two:

- **2005-06 to 2014-15: tuning.** Settings are chosen here (`seriea tune-elo`,
  `seriea tune-recency`, `seriea tune-poisson`, `seriea tune-dixon-coles`,
  `seriea tune-xg`).
- **Other leagues: development.** The settings of two-speed and past-odds were
  chosen on the Premier League, La Liga, the Bundesliga and Ligue 1 together
  with the tuning seasons ([review.md](review.md)).
- **2015-16 onwards: testing.** The chosen settings are evaluated here, once.
- **From January 2027: sealed.** Left out of everything until the final check.

How the Elo settings and the half-life were chosen is described in
[ratings.md](ratings.md).

## Adding a model

A model is a small class following `seriea.evaluation.backtest.Model`:

```python
class MyModel(Model):
    name = "mine"

    def add_features(self, matches):  # optional: pre-match information, no look-ahead
        return matches

    def fit(self, train):  # learn from earlier seasons
        ...

    def predict(self, test):  # outcomes hidden; return a forecast
        return make_forecast(test.index, probabilities)
```

Then:

```python
from seriea.data import load_matches
from seriea.evaluation.backtest import walk_forward
from seriea.evaluation.report import compare_models
from seriea.models.bookmakers import BookmakerModel
from seriea.seasons import Season

matches = load_matches()
seasons = Season.span(Season(2015), Season(2025))
forecasts = {m.name: walk_forward(matches, m, seasons) for m in [MyModel(), BookmakerModel()]}
compare_models(forecasts, matches, reference="bookmakers (avg)")
```
