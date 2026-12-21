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

## Results

*To be filled in by the run of `seriea select-context`.*
