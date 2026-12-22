# Context features (phase 7.2)

The models so far know how strong each team is. Context features describe
the circumstances of a match: how rested each side is, what it still has to
play for, how far the away side travelled, the weather. This page describes
each feature, how the model uses them, the rule that decides which ones it
keeps, and what the rule decided.

## How the model uses them

Each feature is a pair of columns in the match table, one per side
(`home_rest` and `away_rest`, say), on a scale of a few units. The goals
models take them as **covariates**: the logarithm of the goals a side is
expected to score gains two terms per feature,

```
log(goals expected) = ... + own_effect × the side's own value + opponent_effect × the opponent's value
```

so that a tired side can both score less (its own effect) and concede more
(the effect of its value on the opponent's goals). The effects are learned
every week together with the attack and defence strengths
(`src/seriea/models/poisson.py`): this is a Poisson regression with
covariates, the textbook way to add explanatory variables to a count model.

## The rule

Written down before any feature was tried (`src/seriea/evaluation/selection.py`):

> A group of features is kept only if, on the tuning seasons 2005-06 to
> 2014-15, adding it to the Dixon–Coles model lowers the ranked probability
> score by **at least one standard error** of the match-by-match difference.

One standard error is a permissive bar (about two is the usual one), chosen
because the owner of the project wants every piece of information that
helps; it still keeps out gains that are plain noise, which would make the
forecasts of new matches worse. The test seasons play no part in the choice.
`seriea select-context` runs the comparison.

## The features

| Group | Covariates | What they measure | Source |
|---|---|---|---|
| `rest` | `rest` | Days since the side's previous Serie A match, in weeks, capped at two | Our match table |
| `standings` | `europe_gap`, `relegation_margin` | Points behind the fourth place and above the relegation zone, divided by the points still to play for | Our match table |
| `travel` | `travel` | Straight-line distance between the stadiums, in units of 500 km (0 for the home side, and in derbies) | Stadium coordinates from Wikidata (CC0) |
| `weather` | `rain`, `heat`, `wind` | The day's rain (10 mm), highest temperature above 20 °C (10 °C) and strongest wind (30 km/h) at the home stadium | Open-Meteo archive (CC BY 4.0) |

Each feature has a test that cuts the match history short at several points
and checks that nothing already computed changes: no feature looks ahead.
Two approximations are worth stating. The standings take the top four as
the European places in every season, since the number of Serie A's
European places has changed several times. The weather is the weather
observed on the day, while before kick-off only a forecast existed; for the
next day or two the difference is small.

## Coaches: measured, and left out

The survey of phase 7.1 planned a coach-change feature from Wikidata's
head-coach statements (property P286, with start and end dates). Before
building it, their coverage was measured on the match table: for each
team's match, does Wikidata know who the coach was on that day?

| Matches | Coach known |
|---|---|
| All since 1993-94 | 55% |
| Seasons 2005 to 2014 (the tuning seasons) | 35 to 38% |
| Seasons since 2020 | 97 to 100% |
| Juventus / Milan / Inter | 100% / 88% / 69% |
| Nine smaller clubs (Ancona, Carpi, Livorno, Modena...) | 0% |

A feature missing for two thirds of the tuning seasons, and mostly for small
clubs, would teach the model where Wikidata is complete rather than what a
new coach changes. A hand-made list would mean checking about 400 coaching
changes. Coaches are therefore left out; they can return if a complete free
source appears.

## Results

`seriea select-context` on the tuning seasons, 2005-06 to 2014-15, against
the Dixon–Coles model without covariates (RPS 0.19810):

| Group | RPS with it | Gain | Standard error | Gain in standard errors | Kept |
|---|---|---|---|---|---|
| `rest` | 0.19810 | 0.00000 | 0.00009 | 0.0 | no |
| `standings` | 0.19834 | −0.00025 | 0.00015 | −1.7 | no |
| `travel` | 0.19804 | +0.00005 | 0.00015 | +0.3 | no |
| `weather` | 0.19815 | −0.00006 | 0.00004 | −1.5 | no |

**No group passes the rule**, so the model stays as it was. As the rule
requires, the groups that were left out were not evaluated on the test
seasons.

- **Rest** changes nothing. Between Serie A matches alone, rest hardly
  varies: almost every team plays every three or seven days. It should
  matter more once European and cup matches are counted (sub-phase 7.3),
  which is where the real differences in fatigue are. *Sub-phase 7.3
  counted them: still not enough to help (see `docs/cups.md`).*
- **The standings** make the forecasts slightly worse: two more effects to
  learn, and no information the strengths did not already carry. Teams
  "with nothing to play for" do not seem to play differently enough to show.
- **Travel** helps by a fraction of a standard error: Italian distances
  are moderate, and the home advantage already absorbs most of what
  playing away costs.
- **The weather** makes the result forecasts slightly worse. It may still
  change the number of goals rather than who wins; a test on the over/under
  forecasts is left for later.

A negative result, and a useful one: it rules out cheap explanations of the
bookmakers' edge. The covariate machinery built here (effects learned with
the strengths, a fixed selection rule) is what the next sub-phases use for
European fatigue (7.3), market information (7.4) and the summer squad
changes (7.5, the group `squad`: not kept either, see `docs/squads.md`).
