# Squad changes (phase 7.5)

The models judge a team by its results, so at the start of a season they
still see last season's team. When a club sells its best scorers, or buys
someone else's, the results show it only weeks later. This sub-phase adds
what the summer transfer market changed, from the only free source of player
information that covers every season (see `docs/sources.md`): Italian
Wikipedia's article on each club's season.

## The source

Italian Wikipedia has an article on the season of every Serie A club
("Juventus Football Club 2010-2011"), listed in the navigation box
`Template:Calcio in Italia 2010-2011`. Each article holds:

- **every match**, in an `{{Incontro di club}}` box with the date, the
  round, the teams, the score and the scorers of each side, linked to their
  own articles, with the minute of each goal and a note for penalties and
  own goals;
- **the transfer market**, in a "Calciomercato" section with a table of
  arrivals (*Acquisti*) and one of departures (*Cessioni*) for the summer
  window (*Sessione estiva*), whose heading gives the window's dates, and
  the same for the winter.

Coverage, checked in December 2026:

| | Seasons |
|---|---|
| An article for each of the 20 clubs | every season from 2004-05 to 2026-27 |
| League scorers in the match boxes | every season; their goals add up to the goals in our match table for almost every club and season (see *Checks*) |
| Summer transfer tables | 8 of 20 clubs in 2005-06, 11 in 2006-07, 16 in 2007-08, 17 to 20 from 2008-09 |
| Line-ups, minutes played | nowhere free (see `docs/sources.md`) |

The text of Wikipedia is published under CC BY-SA; the project takes facts
from it (who scored, who moved), and credits it in the README.

## The features

Written down before they were tried on any season.

For a club in a season, with last season's league goals of each player
(from the boxes of every Serie A club, own goals left out):

| Covariate | What it measures |
|---|---|
| `squad_lost` | The league goals scored last season *for this club* by the players it let go in the summer, per match (divided by 38) |
| `squad_new` | The league goals scored last season *in Serie A, for other clubs* by the players it signed in the summer and kept, per match |

Goals count by where they were scored. A club that buys out a player it
already had (Napoli and Cavani in 2011) gains nothing; one that buys him out
and sells him on in the same summer (Torino and Immobile in 2014) loses his
goals; a player signed and loaned out at once brings nothing. Renewals of a
co-ownership (*rinnovo*) are not moves and are left out.

*A correction made before any result was seen:* the first version of this
page said that a player both signed and let go counts in neither list, and
that a signing brings all his goals. Checking the built table on well-known
summers showed the two cases above going wrong (Immobile's 22 goals were
missing from Torino's losses, Cavani's 26 counted as new for Napoli), so the
definition was fixed as written here, with a test for each case.

Both are known once the summer window closes, and are then used, unchanged,
until the end of the season. To keep to the project's first rule (no
information from after kick-off), **matches played before the window
closes get the neutral value**: the window's last day is read from the
articles' headings (the most common one across the season's clubs), or
taken as 1 September when none gives it.

The values are **centred on the season's median club**, so that 0 means "a
typical summer" in every season. A value that cannot be known is 0 too:

- `squad_lost` of a club promoted from Serie B (its scorers played in
  Serie B, which the feature does not count), or whose last season's
  scorers do not add up (see *Checks*);
- both, for a club whose article has no summer transfer tables, and in
  every season before 2005-06.

They form one group, `squad`, judged by the usual rule (`docs/context.md`):
kept only if, on the tuning seasons 2005-06 to 2014-15, it lowers the
Dixon–Coles model's RPS by at least one standard error.

## Checks

- **Scorers add up.** For every finished season, the goals of each club's
  scorers plus the own goals in its favour are compared with the goals in
  our match table. A club-season more than 10% off is marked incomplete (its
  `squad_lost` next season is unknown); more than three in one season means
  the articles are no longer read correctly, and the build stops.
- **Names.** Teams in the boxes are matched to the project's canonical names
  (`src/seriea/teams.py`); a box between two clubs that are not both in that
  season's Serie A is not a league match and is skipped.

## The table built

440 club-seasons, 2005-06 to 2026-27. `squad_new` is known for 402 of them,
`squad_lost` for 343 (promoted clubs, clubs without transfer tables and a
few whose scorers do not add up have it missing). The window's last day is
read for every season, including the early close of 2018 (17 August) and the
late one of 2020 (5 October). A club lets go 12 league goals in a typical
summer (a quarter of the clubs more than 19) and signs 6.5 scored for other
clubs. Well-known summers come out as expected:

| Club and season | Goals let go | Goals signed |
|---|---|---|
| Milan 2012-13 (Ibrahimović, Cassano, Thiago Silva, Seedorf… out) | 40 | 18 |
| Torino 2014-15 (Immobile, Cerci out) | 45 | 13 |
| Juventus 2016-17 (Higuaín, Pjanić in; Pogba, Morata, Zaza out) | 25 | 46 |
| Napoli 2016-17 (Higuaín out) | 37 | 14 |

## Results

`seriea select-context`, Dixon–Coles on the tuning seasons 2005-06 to
2014-15 (baseline RPS 0.19810):

| Group | RPS gain | Standard error | Selected |
|---|---|---|---|
| `squad` | −0.00004 | 0.00017 | no |

**The squad changes do not improve the forecasts**, and the group is left
out. Two descriptions of the result, which change nothing in the decision:

- **Not even at the start of the season.** Restricted to August to October,
  where a new squad should matter most before the results catch up, the gain
  is +0.00011 ± 0.00039: within noise.
- **No consistent effect.** Fitted on the ten tuning seasons at once, a side
  that let one standard deviation more goals go (0.2 goals per match) is
  expected to *score* 1.7% more, not less, and to concede a little more; a
  standard deviation more goals signed adds 0.6%. Small and contradictory
  effects, as noise gives.

Why the market's edge does not come from here: a club's summer is public
news weeks before the season starts, and the bookmakers price it, but goals
scored last season are a crude measure of what a player is worth (they miss
defenders, midfielders, age and form), and a single number per club per
summer gives the model only 200 values to learn from in the tuning seasons.
The free sources give nothing finer (`docs/sources.md`): line-ups, minutes
played and market values are behind paid services or terms that forbid
their use.
