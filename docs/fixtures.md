# The fixture list and the forecasts of the next round

Until this phase the project only knew matches that were over. `seriea predict`
needs those still to be played, and so does the season simulation
([simulation.md](simulation.md)).

## Choosing the source

Four free lists of the 2026-27 season were compared, on 23 December 2026, with
the 150 matches then in our table (16 rounds had been played, 15 were in the
table):

| Source | Matches | Same kick-off as ours | Same score | Verdict |
|---|---|---|---|---|
| **football-data.org**, free tier | 380 | **150 of 150** | 150 of 150 | **Used.** It needs a free key |
| fixturedownload.com | 380 | 150 of 150 | 150 of 150 | Not used: its terms forbid storing the data in another system |
| openfootball (CC0) | 380 | no: only provisional dates from round 13 on | all those compared | Not used: last updated on 22 September |
| Highlightly | up to round 33 when it was tested | not compared | 150 of 150 | Used for line-ups only |

football-data.org also says which kick-offs are settled (rounds 17 to 21, on
that day) and which are only the Sunday of the round. Its terms ask for a
credit wherever the data is shown: *Football data provided by the
Football-Data.org API*. `seriea predict` prints it.

The **odds** of the coming matches are in a file of football-data.co.uk, our
main source, published a few days before each round for all its leagues. On
the day of the survey it held no Serie A match, because of the winter break.

## What is saved

`seriea update` writes `data/processed/fixtures.parquet` if the
`FOOTBALL_DATA_ORG_KEY` environment variable holds a key. The whole list is
downloaded every time, one request, because dates change all season long. It
is refused unless every team hosts every other exactly once.

## `seriea predict`

It forecasts the next round: the one of the first match still to start.
Matches postponed to another time are left out, and matches of older rounds
recovered in the same days are included.

The forecast is that of **past-odds + calibration + absences**, the best of our
models that does not need the match's own odds ([ensembles.md](ensembles.md)). Beside it stand the bookmakers'
probabilities, once their odds are out, and the share of regulars missing on
each side ([players.md](players.md)), once the season's line-ups have been
downloaded.

**An hour before kick-off**, `seriea predict --squads` asks Highlightly for the
squads just announced and uses them for our forecast and for the bookmakers'
early odds: on past seasons that was worth 0.0010 and 0.0005 of RPS. It
costs one request, plus one for each match that starts within two hours.

## The record

Every time it runs, `seriea predict` adds its forecasts to `data/forecasts.csv`,
one line per match, with the moment they were made, the bookmakers'
probabilities and what was known of the squads. A match already started is
never written, and older lines are never changed: a second forecast of the
same match is one more line. To record both the early forecast and that of the
last hour, run the command at both moments.

The file is the only one in the `data` folder that cannot be rebuilt: keep a
copy of it. Nothing scores it for now, because its matches are part of the
sealed final check.

## Are they the forecasts we evaluated?

Yes, and a test makes sure of it: a match still to be played gets the same
probabilities the backtest gives it. The check was repeated on real data by
pretending round 16 had not been played: over its ten matches the largest
difference from the backtest was 0.000000000000006.

There is one exception. A round may end on Monday, and the backtest forecasts
Monday's match after seeing Sunday's results. Here the whole round is
forecast at once, so that match is judged on slightly older information;
running the command again on Monday, after an update, closes the gap.

## Limits

- The announced squads could not be tried on a real match: the league was
  on its winter break. Highlightly was seen to answer with empty squads for a
  match ten days away, which the code reads as "not announced yet"; how
  early it publishes them is to be seen from 2 January 2027.
- Only the next round is forecast. For matches months away the past-odds
  model would forget the odds it knows, whose weight halves every 12 days:
  the season simulation starts from the strengths of today instead
  ([simulation.md](simulation.md)).
- The forecasts of the sealed matches, from 1 January 2027, are made but not
  scored: the final check, which will read them from the record, stays closed
  until the end of the season ([final-check.md](final-check.md)).
- They are forecasts, not betting advice: the bookmakers remain slightly
  better.
