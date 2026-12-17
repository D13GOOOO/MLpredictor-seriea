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
| `elo` | Each team's Elo rating before the match. The rating gap is turned into three probabilities by an ordered logistic regression fitted on the previous 10 seasons. | `models/elo.py`, `models/ordered_logit.py` |
| `bookmakers` | The betting odds, with the bookmaker's margin removed by proportional normalisation. The benchmark to beat. | `models/bookmakers.py` |

## Results

Run them yourself with `seriea evaluate`.

### 2015-16 to 2026-27 (test seasons)

The 4,329 matches with average pre-match odds (all of them except one in
2021-22), up to 14 December 2026:

| Model | Log loss | RPS | Brier | RPS gap from bookmakers |
|---|---|---|---|---|
| bookmakers (avg) | 0.9493 | **0.1885** | 0.5623 | — |
| elo | 0.9691 | 0.1947 | 0.5759 | +0.0061 ± 0.0008 |
| frequencies | 1.0774 | 0.2315 | 0.6523 | +0.0430 ± 0.0020 |
| uniform | 1.0986 | 0.2357 | 0.6667 | +0.0471 ± 0.0021 |

What this says:

- **Elo captures most of what there is to know.** It closes about 86% of the
  gap between the historical frequencies and the bookmakers (0.0430 → 0.0061
  in RPS).
- **The bookmakers are still clearly better.** The remaining gap is more than
  seven standard errors, so it is not luck. The bookmakers win in *every one*
  of the twelve seasons (`seriea evaluate` shows the season-by-season table).
  This is expected: they know about injuries, suspensions, rotation and
  transfers, while Elo only knows past results.
- **Closing odds are only slightly better than pre-match ones.** On the 2,477
  matches that have all of them (2019-20 to mid 2025-26), Pinnacle's closing
  odds score 0.1898, the average closing odds 0.1900, the average pre-match
  odds 0.1905 and Elo 0.1962. Most of what the market knows is already in the
  price days before the match.

### Calibration of the Elo model, and the vanishing home advantage

The calibration table of `seriea evaluate` shows a consistent pattern: Elo
gives the **home side a few points too much**. When it says 75%, the home side
wins about 69% of the time. It also gives the **away side a few points too
little**: at 45-60% the away side wins 5-6 points more often than predicted.

The cause is in the data. Measured in Elo points, the home advantage in Serie
A was about **72 points** in 2005-15, but only **35 points** in 2015-26
(27 since 2020-21). The model learns the home advantage from the previous 10
seasons, so it keeps expecting more than there is. In the tuning seasons,
where the home advantage was stable, a shorter training window made no
difference, so the window was not changed after looking at the test seasons:
doing so would have tuned the model on the very matches used to judge it.
Handling this properly is a task for phase 4: models that give recent matches
more weight than old ones.

## Tuning without cheating

Choosing a model's settings is also a form of learning, so it must not use
the test seasons. The seasons are split in two:

- **2005-06 to 2014-15: tuning.** Settings are chosen here (`seriea tune-elo`).
- **2015-16 onwards: testing.** The chosen settings are evaluated here, once.

How the Elo settings were chosen is described in [ratings.md](ratings.md).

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
