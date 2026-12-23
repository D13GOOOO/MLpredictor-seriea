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
