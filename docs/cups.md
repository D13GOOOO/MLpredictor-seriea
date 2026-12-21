# European and cup matches (phase 7.3)

A Serie A club also plays in Europe, in the Coppa Italia, sometimes in the
Supercoppa or a world club cup. Those matches tire its players and make its
coach rotate them. Phase 7.2 found that rest counted between Serie A matches
alone changes nothing (`docs/context.md`); this phase adds the other
competitions and asks the question again. This page describes where the
matches come from, how complete they are, the two features built on them
and what the selection rule decided.

## Where the matches come from

The survey of phase 7.1 planned openfootball for the European cups and the
free tier of football-data.org for the current season. Measured file by
file, both fall short:

| Source | Champions League | Europa League | Conference League | Coppa Italia | Current season |
|---|---|---|---|---|---|
| openfootball (CC0) | 2011-12 to 2025-26 | 2020-21 to 2024-25 | 2021-22 to 2024-25 | 2020-21 to 2024-25 | no |
| football-data.org, free tier | current season and the two before | no (paid) | no (paid) | no (paid) | Champions League only |
| **Wikipedia** (CC BY-SA 4.0) | **every season** | **every season** (UEFA Cup before 2009) | **every season** | **from 1995-96** (one gap) | **yes, fixtures included** |

(football-data.org was tested with a free key: the Champions League of
2023-24, 2024-25 and 2026-27 answer, 2020-21 and earlier are refused, and
the Europa League, the Coppa Italia and past Serie A seasons are refused
outright.)

A rest feature built on openfootball would see a club that played a Europa
League match on Thursday as fully rested in every season before 2020, and
the tuning seasons would have the Champions League only from 2011-12.
**Wikipedia** is the only free source that covers every competition and
every season, the current one included, with the date of every match:
its articles describe each match in a *football box* template (date,
teams, score). Its text is published under the Creative Commons
Attribution-ShareAlike 4.0 licence; the project takes only facts from it
(who played whom, when, and the score) and credits it in the README.
openfootball and football-data.org served to check it (below).

`src/seriea/data/wikipedia.py` downloads the raw wikitext of an article
(cached like every other download) and reads its football boxes, in every
way editors have written them over twenty years. `src/seriea/data/cups.py`
decides which articles to read for each season:

- every English article on the season's European cups (Champions League,
  UEFA Cup and Europa League, Conference League, Cup Winners' Cup), taken
  from Wikipedia's own list of titles, since the titles changed over the
  years ("knockout stage" became "knockout phase", the qualifying rounds
  were split over several articles); women's, futsal and youth
  competitions are left out;
- the articles titled by year: Supercoppa Italiana, UEFA Super Cup,
  Intertoto Cup, Intercontinental Cup and FIFA Club World Cup;
- the English article on the Coppa Italia, or the Italian one when the
  English one gives no dates.

In European articles every club carries a flag. A club flagged as Italian
must be a club the project knows, or the build stops and asks for the name
to be added (`src/seriea/teams.py`): two aliases were needed, "Inter Milan"
and "Internazionale". Domestic articles have no flags: a match is kept if
at least one of its clubs is known. To catch a club missed all the same,
the build checks that every Serie A club of every finished season played in
its season's Coppa Italia, which all of them enter.

## Coverage

`seriea update` builds the table, `data/processed/cup_matches.parquet`:
4,245 matches of Serie A clubs from 1995-96 to the fixtures already
scheduled in 2027.

| Competition | Matches | First | Last |
|---|---|---|---|
| Champions League | 990 | 1995-96 | 2026-27 (fixtures to January 2027) |
| UEFA Cup | 390 | 1995-96 | 2008-09 |
| Europa League | 556 | 2009-10 | 2026-27 |
| Conference League | 88 | 2021-22 | 2026-27 |
| Cup Winners' Cup | 31 | 1995-96 | 1998-99 |
| Intertoto Cup | 64 | 1998 | 2008 |
| Coppa Italia | 2,067 | 1995-96 | 2026-27 |
| Supercoppa Italiana | 38 | 1996 | 2026 |
| UEFA Super Cup, Club World Cup | 21 | 1996 | 2025 |

**Gaps.** Before 1995-96 neither edition of Wikipedia dates the Coppa
Italia's matches, so the table starts there; for the 1993-94 and 1994-95
matches of the match table the features take the values of a club without
cup matches. With the one-year half-life of the Dixon–Coles model, those
seasons weigh about a thousandth of the most recent one when the first
tuning season is forecast. Two more gaps: the 2002-03 Coppa Italia (both
editions give only the final with a date) and Messina's match in the
2005-06 one (neither describes it). Matches whose day is not fixed yet
(the Champions League knockout rounds of 2027, as this is written) appear
once Wikipedia gives their date.

**Checks.**

- *Every Serie A club plays the Coppa Italia.* The check found the
  aliases "Hellas Verona" and "SPAL" missing on its first run, and passes
  on every finished season but the two gaps above.
- *Two independent sources agree with Wikipedia's dates.* For the
  Champions League matches of Italian clubs, openfootball (2011-12 to
  2025-26) agrees on 430 of its 431 days and clubs; the one difference is
  Galatasaray–Juventus of December 2013, suspended for snow on the 10th
  and finished on the 11th (Wikipedia gives the first day). Wikipedia has
  15 more, the August qualifying rounds that openfootball's files leave
  out. football-data.org (2023-24, 2024-25 and 2026-27) agrees on all 115.
- The cross-check also caught a bug: the 2019-20 Champions League and
  Europa League ended in August 2020, after the season's calendar, and
  those matches were being lost. A season's own articles now keep their
  matches whatever their date.

**How much it changes.** In the tuning seasons, 15% of the sides arrive at
a league match with a cup match played since their previous league match,
and a quarter of the league matches has at least one such side. Rest of
four days or less goes from 21% of the sides (Serie A only) to 33%; a cup
match is due within four days for 13% of them. Unlike the rest of phase
7.2, the new features vary.

## The features

Fixed before looking at any result, in `src/seriea/context/fixtures.py`:

| Group | Covariate | What it measures |
|---|---|---|
| `rest_all` | `rest_all` | Days since the side's previous match in any competition, in weeks, capped at two: the `rest` of phase 7.2 with the cup matches counted |
| `next_cup` | `next_cup` | Days until the side's next cup match, in weeks, capped at two: a coach with a Champions League night three days later may rest his best players |

Both are known before kick-off. The previous match is in the past. Cup
fixtures are scheduled weeks in advance, and the draw for a round always
comes before the league matches that precede it, so the date of the next
cup match is known too; its result is not, and is not used (a test checks
that removing the results changes nothing). Clubs without cup matches get
the values they would have without this phase: `rest_all` equal to
`rest`, `next_cup` at its cap.

## Results

`seriea select-context` on the tuning seasons, 2005-06 to 2014-15, against
the Dixon–Coles model without covariates (RPS 0.19810), with the same rule
as phase 7.2 (a group is kept only if it lowers the RPS by at least one
standard error):

| Group | RPS with it | Gain | Standard error | Gain in standard errors | Kept |
|---|---|---|---|---|---|
| `rest_all` | 0.19816 | −0.00007 | 0.00012 | −0.6 | no |
| `next_cup` | 0.19814 | −0.00005 | 0.00012 | −0.4 | no |

(The groups of phase 7.2, run again in the same command, give exactly the
numbers of `docs/context.md`.)

**Neither group passes the rule**, so the model stays as it was; as the
rule requires, they were not evaluated on the test seasons.

Why, when the features vary this much? Fitting the Poisson model with each
feature on all the tuning seasons at once shows effects in the expected
direction, and small:

| Feature | A side with 3 days instead of two weeks | |
|---|---|---|
| `rest_all` | scores about 5% fewer goals | concedes about 2% fewer |
| `next_cup` (3 days to the cup match) | scores about 5% fewer goals | concedes the same |

A tired side, or one whose coach is saving players for Europe, does score
a little less. But 5% of a side's goals, for the 15% of sides concerned,
moves the probability of a win by about two percentage points for the
sides concerned (from 46% to 44% for a typical home side), which is less
than the uncertainty of learning the effect anew every week; and the clubs that play in Europe are the strong ones, whose
strengths already account for much of how they do after a European night.
Fatigue, in short, is real and too small to forecast with: the bookmakers'
edge does not come from schedules either.

**Not tried, and why.** *Form in Europe* (the results of the cup matches as
evidence of strength) was on the roadmap: it would need the strength of
every foreign opponent on the same scale as Serie A's, a European rating
system of its own, for at most a handful of matches per club per season.
The cup table keeps the scores, so it can be tried later at no data cost.
The fatigue features stay available to any later model, through
`add_context(..., cups=...)`.
