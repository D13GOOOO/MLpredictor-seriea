# Simulating the season

`seriea simulate` answers questions such as *how likely is Napoli to win the
title?* It plays the matches left thousands of times, drawing each score from
the past-odds model, and counts how the seasons end.

## From scores to the final table

Teams level on points are separated by the matches among them, then by the
goals; since 2022-23 a tie for the title or for the last safe place is
settled by one more match. The rules are in `src/seriea/simulation/rules.py`.

They were checked against the final tables published by Wikipedia for the 21
seasons from 2005-06 to 2025-26. In 14 the order is identical, dozens of teams
level on points included. The other seven differ only because of points
taken away by the sports judges (six teams in 2006, Juventus in 2006 and
2023, Parma, Siena, Atalanta, Bologna and others), which no result shows.

## Strengths that change

The model knows the strengths of today. How much do they change by May? The
answer was looked for on the tuning seasons, 2005-06 to 2014-15, each
simulated from six moments: at the start and after about 5, 10, 19, 28 and 33
rounds. In every simulated season each attack and each defence takes a random
step a week, and this is what each size of step gives (`seriea tune-drift`):

| Weekly step | Error on the final points (CRPS) | Final points inside the 80% range |
|---|---|---|
| 0 (strengths fixed) | 3.655 | 76% |
| 0.01 | 3.650 | 77% |
| 0.02 | 3.636 | 78% |
| 0.03 | 3.626 | 80% |
| **0.04** | **3.621** | 82% |
| 0.05 | 3.625 | 84% |
| 0.06 | 3.636 | 86% |
| 0.08 | 3.691 | 88% |

With fixed strengths the simulation is too sure of itself, most of all early
in the season. A step of 0.04, about 4% of the goals a week, has the smallest
error: 0.034 ± 0.008 points less than no step, better in nine seasons of ten.

## The test, fixed in advance

Written before simulating any season from 2015-16. The simulation, with a step
of 0.04, runs once on the eleven seasons from 2015-16 to 2025-26, from the same
six moments. It is accepted if:

1. its error on the final points is smaller than that of *points only*, which
   knows the table but takes all teams as equally strong;
2. between 75% and 85% of the final points fall inside the 80% range.

Whatever the result, the calibration of the title, top four and relegation
probabilities is reported.

## What the test said

Run once, on 23 December 2026 (`seriea evaluate-simulation`): **accepted**.

| | Past-odds simulation | Points only |
|---|---|---|
| Error on the final points (CRPS) | **3.42** | 6.77 |
| Final points inside the 80% range | 83% | 55% |
| Log loss: title | **0.069** | 0.097 |
| Log loss: top four | **0.173** | 0.256 |
| Log loss: relegation | **0.190** | 0.241 |

Knowing the teams matters most early on, as it should:

| Share of the season played | Error, simulation | Error, points only |
|---|---|---|
| 0% | 5.3 | 12.1 |
| 13% | 4.6 | 10.1 |
| 26% | 3.9 | 8.2 |
| 50% | 3.1 | 5.6 |
| 74% | 2.2 | 2.9 |
| 87% | 1.5 | 1.7 |

And the probabilities mean what they say. Title, top four and relegation
together:

| Probability given | Cases | Average forecast | Happened |
|---|---|---|---|
| 0 to 20% | 3,162 | 1.6% | 1.5% |
| 20 to 40% | 254 | 29% | 30% |
| 40 to 60% | 173 | 50% | 54% |
| 60 to 80% | 127 | 69% | 66% |
| 80 to 100% | 244 | 94% | 92% |

The cases are not independent: the six moments of a season share its ending,
and there are only eleven titles. The table shows no visible flaw; it does
not prove there is none.

## Limits

- **Places, not cups.** The number of Champions League places changes with
  Italy's European ranking, and the Coppa Italia moves the others.
- **No points deductions**, past or future. On 23 December 2026 no team had
  one: our points were those of the official table.
- **Injuries and transfers** enter only through the odds of past matches, as
  they appear in them, and through the random steps.
- **The reference is easy to beat.** No free source keeps the bookmakers'
  season-long odds of past years, so the simulation could not be compared
  with them, as the forecasts of single matches are.
- **Draws a little too few.** The simulation draws scores from past-odds as it
  is: the calibration of phase 11 ([ensembles.md](ensembles.md)) corrects the
  probabilities of the three results, not the scores.
