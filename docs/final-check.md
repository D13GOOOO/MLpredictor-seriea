# The sealed final check

Every model of this project was chosen on past matches, and every new idea was
tried on them. However careful the rules, whoever tries many things on the same
matches ends up a little flattered. So since December 2026 the matches from **1
January 2027** are *sealed*: no evaluation and no search looks at them
([evaluation.md](evaluation.md)). At the end of the season they will judge the
final models, once.

**Status: closed.** This plan was written on 1 January 2027, the day before the
first sealed match. Nothing below can have been adapted to the results.

## The plan, fixed in advance

### When

Once, with `seriea final-check`, when all the 380 matches of 2026-27 are in the
match table: at the end of May 2027. Before that the command refuses to run,
and says how many matches are missing. There is no option to force it.

The matches judged are those of Serie A from 1 January 2027 to the end of the
season: rounds 17 to 38, **220 matches**.

### The models, frozen today

| | Model | Used by |
|---|---|---|
| **Best forecast** | `past-odds + calibration + absences` | `seriea predict`, days before a match |
| **Football data alone** | `two-speed + elo + absences` | the comparison without any odds |

Frozen means: same settings, same code, same forecasts. Two tests
(`tests/test_final_check.py`) compare the settings with those of today, and the
forecasts on a made-up league with today's, to the fifth decimal. If a rewrite or
a new version of a library moves them, the checks fail.

The data go on: as in every backtest, each week the strengths are fitted again on
the matches already played.

### The questions

The same three for each model. The *gain* and the *gap* are differences in RPS on
the same matches, each with its standard error.

1. **Does it know football?** Its gain over the historical frequencies must be at
   least **two standard errors**.
2. **Does it keep its promise?** Its gap from the bookmakers' early odds must
   not exceed the promised one by more than **two standard errors**. The
   promise is the gap from January to May in the eleven seasons from 2015-16 to
   2025-26: **0.0018** for the first model, **0.0043** for the second.
3. **Are its probabilities honest?** A probability also says how wrong it
   expects to be. The log loss must not exceed the one the model itself expects
   by more than **two standard errors**, nor be below it by more than that: the
   first means too sure of itself, the second too shy.

The first model decides: **the check is passed if it passes all three**. The
second is judged and reported in the same way.

### What is only described

No verdict here, because 220 matches, or a single season, cannot give one:

- the forecasts of the last hour, with the squads just published, next to the
  closing odds;
- the forecasts really written down by `seriea predict` before the matches
  (`data/forecasts.csv`), next to those computed again by the check. They should
  score almost the same: this is the proof that nothing was touched afterwards;
- the simulation of the season as it stood at the beginning of January: the error
  on the final points, next to that of a simulation that takes all teams as equal.

### Whatever comes out

- The result is written here and in the README, good or bad, with the date.
- **No model is changed because of it.** If a question is failed the reason is
  looked for and written down, but any remedy has to be judged on matches still
  to be played.
- After the check those matches are matches like the others, and can be used to
  build new models. Whoever does so needs a new seal, on a new date.

## What 220 matches can and cannot say

Measured on the same months of the eleven seasons from 2015-16 to 2025-26 (190 to
242 matches each), before any sealed match was played:

| | Average, January to May | Worst and best season | Standard error on 220 matches |
|---|---|---|---|
| Best forecast: gain over the frequencies | 0.0398 | 0.0210 to 0.0547 | 0.0096 |
| Football data alone: gain over the frequencies | 0.0374 | 0.0183 to 0.0526 | 0.0095 |
| Best forecast: gap from the bookmakers | 0.0018 | 0.0055 to −0.0015 | 0.0024 |
| Football data alone: gap from the bookmakers | 0.0043 | 0.0109 to 0.0011 | 0.0030 |
| Gain from the squads of the last hour | 0.0017 | 0.0005 to 0.0030 | 0.0013 |

So the check **can** say whether the models know football, and would notice one
that is broken: with a gap above about 0.0066 the first would fail its second
question. It **cannot** say whether the first model is better or worse than the
bookmakers. With a true gap of 0.0018, telling it from zero takes about 1,500
matches, seven springs like this one. About one time in five the model would
look better than the market by luck alone (it did in 2022-23, and in none of the
other ten): if it happens this time, it proves nothing.

The same questions, asked of each of those eleven seasons, would have passed the
first model every time. The second would have failed two of them in 2022-23: too
small a gain over the frequencies, and too sure of itself.

Honest models can fail too: each question goes wrong by chance about once in
twenty to forty times.

## Until then

- Run `seriea update` regularly with the key of Highlightly: the free plan gives
  100 requests a day, and a line-up never downloaded is a match without the
  correction for the missing regulars. The command says how many have it.
- Run `seriea predict` before every round: the record is the only part that
  cannot be rebuilt afterwards.
