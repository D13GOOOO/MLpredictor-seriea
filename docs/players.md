# Player information: is there anything the odds miss?

The model review ([review.md](review.md)) and the mix with the odds
([market.md](market.md)) say the same thing: nothing our models read in past
results is missing from the bookmakers' prices. Beating them takes
information of another kind. This page measures what information on **who
plays** is worth, and finds a source that can supply it every week.

In short: the share of a side's regulars who are missing improves every
forecast tried, the bookmakers' included. A little when it is read in the
last squad, days before; much more when it is read in today's, an hour
before kick-off, where it adds something even to the closing odds.

## The data, for research only

[transfermarkt-datasets](https://github.com/dcaribou/transfermarkt-datasets),
as its maintainer published it under CC0: line-ups and benches from 2013-14,
minutes from 2012-13, dated market values. It stopped in July 2026, so no
model of this project can depend on it (`docs/sources.md`, decision 6); it can
tell whether such information would help. Nothing was collected from
Transfermarkt's site.

## What was tried

On the development leagues (Premier League, La Liga, Bundesliga, Ligue 1, and
Serie A's tuning seasons), 19,235 matches from 2013-14 with odds. Every value
is a difference between the home and the away side, added to a forecast by a
logistic tilt whose size is learned from earlier seasons.

**Known days before the match:** the squad's market value; a new coach (fewer
than 5 matches); the regulars missing from the squad of the previous league
match; the suspended; the minutes played in the last 4 and 15 days; a
previous line-up weaker than usual.

**Known an hour before:** the market value of the starting eleven against the
usual one; how many regulars start; the regulars missing from the squad; a
second-choice goalkeeper.

| Gain in RPS over | Past-odds model | Early odds | Closing odds |
|---|---|---|---|
| all that is known days before | 0.00011 ± 0.00013 | 0.00000 ± 0.00011 | −0.00004 ± 0.00011 |
| the line-ups | 0.00086 ± 0.00015 | 0.00033 ± 0.00009 | 0.00007 ± 0.00006 |

The line-ups are worth a lot to our model, something against the early odds,
which cannot know them, and nothing certain against the closing odds, which
do.

One value known days before stood out: the **regulars missing from the
previous match**. Its weight is 3.5 standard errors from zero against the
early odds and 3.1 against the closing ones, with the same sign in all five
leagues and in all three periods tried. But it was the best of eleven values
against three benchmarks, so some of that is luck.

## The confirmation, fixed in advance

Written before any match of these leagues was downloaded or looked at.

- **Matches:** the Netherlands, Portugal, Belgium, Turkey, Scotland and
  Greece, first division, 2013-14 to 2025-26: leagues this project has never
  used.
- **The value.** For each side, over its last 10 league matches of the season
  (at least 4): each player weighs his share of the minutes times his market
  value on the eve of the match. The value is the share of that total held by
  the players who were not in the squad, bench included, of the side's
  **last** league match. Home side minus away side.
- **The weight** is not learned again: −0.53 on the logarithm of the
  probabilities (half up for the home win, half down for the away win), the
  one found against the early odds of the development leagues.
- **Confirmed** if, against the early odds with the margin removed by a power,
  the frozen weight improves the RPS by at least one standard error **and** a
  weight fitted on these leagues is negative by at least two.
- If it is not confirmed, the idea is dropped.

## What the confirmation said

Run once, on 18,033 matches with odds and with the value known for both sides:

| Against | RPS | Gain with the frozen weight | Weight fitted here |
|---|---|---|---|
| early odds | 0.19048 | **0.00012 ± 0.00007** | −0.49 ± 0.14 |
| closing odds | 0.18964 | 0.00007 ± 0.00007 | −0.39 ± 0.14 |

**Confirmed:** the gain is 1.8 standard errors (one was asked), the fitted
weight 3.5 (two were asked), almost equal to the frozen one, and negative in
each of the six leagues. It is the first thing in this project that adds to
the bookmakers' early odds. The market seems to discount too little the
absence of regulars that everybody already knows about.

Three cautions:

- **It is tiny.** 0.00012 is less than a tenth of the gap between past-odds
  and the odds, and far below the bookmakers' margin: no way to win money.
- **Against the closing odds it is not proven**: the fitted weight is clear,
  the gain in RPS is only one standard error.
- **It needs data we do not have for the current season**: who was in the
  squad of the last match, and how much each player had played.

## Can it be done without market values?

Dated market values are the hardest part to find for the current season. So
the same value was computed again with the minutes alone, every player
counting the same (tried **after** the confirmation, so it is a lead, not a
proof):

| Weight against the early odds | Development leagues | Six new leagues | All |
|---|---|---|---|
| minutes × market value | −0.53 (t −3.5) | −0.49 (t −3.5) | −0.51 (t −5.0) |
| minutes alone | −0.60 (t −3.0) | −0.36 (t −2.0) | −0.47 (t −3.5) |

The minutes alone carry a good part of it, less surely. They need only the
line-up, the bench and the substitutions of each match already played.

## A source for the current season

Checked on 23 December 2026:

- **[Highlightly](https://highlightly.net/football-api/)**, free plan: 100
  requests a day, line-ups with the bench, and match events with
  substitutions. Its [terms](https://highlightly.net/terms) allow storing the
  data and using it in one's own applications; they forbid passing the data
  on and using it for any betting operation. The data would therefore stay
  out of the repository. *Tested with a free key the same day:* it lists all
  160 matches of Serie A 2026-27 played so far, and the 150 scores we already
  have are the same. In ten matches spread over the season every side has its
  eleven starters and a bench of 8 to 15, and 97 substitutions of 98 name two
  players of the line-up. In an event, `player` is the one who goes off and
  `substituted` the one who comes on, the opposite of what the names suggest.
  Older seasons are incomplete (2019-20 has 124 matches, the one tried
  without line-ups), so the past still comes from the research dataset.
  Fixtures are listed up to round 33. A match costs two requests: ten rounds,
  what the value needs, take two days of the free quota, then twenty requests
  a week.
- **API-Football**, free plan: past seasons only, according to a
  [third-party page](https://sportdex.net/providers/api-sports/) (its own
  pages refused automated requests). Not usable for the current season.

Before the value enters a model, its definition and weight are frozen again
in the form the source allows, and tried once on Serie A's test seasons.

## The test on Serie A, fixed in advance

Written before the value was computed for any Serie A match from 2015-16.

- **The value**, in the form the current season allows (minutes alone). For
  each side, over its last 10 league matches of the season (at least 4): the
  share of the minutes played by the players who were not in the squad, bench
  included, of its last league match. Home side minus away side. Where it is
  unknown, as in the first four rounds, the forecast stays as it is.
- **The weights**, on the logarithm of the probabilities (half up for the
  home win, half down for the away win), learned on the development leagues
  for each forecast: past-odds −0.80, two-speed −1.04, closing odds −0.52.
  For the early odds −0.47, learned on all eleven leagues.
- **The matches:** Serie A 2015-16 to 2025-26, where the research dataset has
  line-ups and the value is known; about 3,600.
- **What it can say.** On that many matches the standard error is about
  0.00017 for past-odds and 0.00023 for two-speed, against expected gains of
  0.00016 and 0.00029. Even if the effect is real, the usual rule would pass
  it only a little more than half of the time.

The rule, for past-odds and for two-speed separately:

| Gain in RPS on Serie A | Decision |
|---|---|
| at least one standard error | It enters the model |
| between minus one and one | **Uncertain.** It stays out of the forecasts; the line-ups are collected from now on, and it is judged again with the sealed matches of 2027 |
| minus one standard error or less | Dropped |

The early and closing odds are reported but decide nothing.

### What it said

Run once, on the 3,735 matches where the value is known (the 4,180 of Serie A
2015-16 to 2025-26 were all found in the dataset):

| Forecast | RPS before | RPS after | Gain | Standard errors | Decision |
|---|---|---|---|---|---|
| past-odds | 0.19003 | 0.18984 | 0.00019 ± 0.00016 | 1.2 | **enters the model** |
| two-speed | 0.19347 | 0.19310 | 0.00037 ± 0.00021 | 1.8 | **enters the model** |
| early odds | 0.18844 | 0.18835 | 0.00009 ± 0.00009 | 1.0 | reported only |
| closing odds | 0.18741 | 0.18734 | 0.00007 ± 0.00010 | 0.7 | reported only |

Both models pass, narrowly: Serie A alone could not prove an effect this
small. What makes it believable is that every gain is close to the one
expected, with the same sign, and that the weights fitted on Serie A (−0.89,
−1.30, −0.65 and −0.56) agree, within their errors, with the frozen ones.

## In the project

- `src/seriea/data/highlightly.py` reads the line-ups of the current season and
  works out the minutes; `src/seriea/data/lineups.py` keeps the table.
- `src/seriea/context/absences.py` computes the value, and
  `src/seriea/models/absences.py` corrects a model's forecast with it, with the
  weights fixed above.
- `seriea update` downloads the line-ups if the `HIGHLIGHTLY_KEY` environment
  variable holds a key, as many as a day's free quota allows, the latest
  first. Without a key it says so and goes on.
- `seriea evaluate` shows the corrected models, `past-odds + absences` and
  `two-speed + absences`, when there are line-ups. For the past seasons,
  download `games.csv.gz`, `appearances.csv.gz` and `game_lineups.csv.gz` of
  transfermarkt-datasets into a folder and run `seriea import-lineups FOLDER`.

The package gives the same result as the separate script that ran the test
(0.00019 for past-odds, 0.00037 for two-speed). On **all** the 4,329 test
matches, counting those where the value is unknown and nothing changes, the
gains are 0.00016 ± 0.00014 and 0.00032 ± 0.00018: past-odds goes from 0.18975
to 0.1896 and two-speed from 0.1933 to 0.1930. The matches of 2026-27 are not
part of them: their line-ups were downloaded after this test, and are left
to the check with the sealed matches.

# The official squads, an hour before

The line-ups are published about an hour before kick-off. They cannot serve a
forecast made days before, but they can serve a second one, made at the last
moment.

## What was tried

On the development leagues, 17,085 matches, with weights learned from earlier
seasons only. Every value is home minus away, over the last 10 league matches
as before:

| Value | Gain over past-odds | over two-speed | over the early odds | over the closing odds |
|---|---|---|---|---|
| regulars missing from the last squad (in use) | 0.00016 ± 0.00008 | 0.00030 ± 0.00011 | 0.00009 ± 0.00006 | 0.00006 ± 0.00006 |
| **regulars missing from today's squad** | **0.00076 ± 0.00014** | **0.00082 ± 0.00015** | **0.00034 ± 0.00009** | **0.00012 ± 0.00004** |
| minutes of today's eleven starters | 0.00046 ± 0.00011 | 0.00044 ± 0.00010 | 0.00015 ± 0.00006 | 0.00001 ± 0.00002 |
| both of the last two | 0.00077 ± 0.00014 | 0.00080 ± 0.00015 | 0.00032 ± 0.00009 | 0.00009 ± 0.00005 |
| the same with market values | 0.00089 ± 0.00016 | 0.00097 ± 0.00016 | 0.00040 ± 0.00010 | 0.00014 ± 0.00005 |

One number does all the work: who is not even on the bench. Who starts adds
nothing to it, nor do a second-choice goalkeeper or the usual rotation of a
side. Market values add a little, not clearly, and we do not have them for
the current season.

## The test, fixed in advance

Written before this value was compared with any result of the six
confirmation leagues, or of Serie A from 2015-16.

- **The value:** the share of the minutes of a side's last 10 league matches
  of the season (at least 4) played by those who are not in **today's**
  squad, bench included. Unknown if today's squad or the last one has fewer
  than 14 players.
- **The weights:** past-odds −1.42, two-speed −1.45, early odds −0.94, closing
  odds −0.56. This correction replaces the one with the last squad, it is
  not added to it.
- **Step 1, the six leagues** (the Netherlands, Portugal, Belgium, Turkey,
  Scotland, Greece): against the early odds, the closing odds and a past-odds
  model fitted there with the same settings. Confirmed, for each of the
  three, if the frozen weight improves the RPS by at least one standard error
  and the weight fitted there is negative by at least two.
- **Step 2, Serie A** 2015-16 to 2025-26, once, only if past-odds is confirmed
  in step 1. The rule for past-odds and two-speed is the table above: enters,
  uncertain, dropped. Expected gains: 0.0008 with a standard error of about
  0.0003.
- **The closing odds** already know the line-ups. We will say that this value
  adds to them only if both steps give a gain of at least one standard error.

## What the two steps said

Run once, with the weights fixed above:

| Forecast | Six leagues: gain | fitted weight | Serie A: RPS before → after | gain | fitted weight |
|---|---|---|---|---|---|
| past-odds | 0.00067 ± 0.00016 | −1.41 ± 0.16 | 0.19005 → 0.18887 | **0.00118 ± 0.00031** | −2.02 ± 0.38 |
| two-speed | not run | – | 0.19350 → 0.19203 | **0.00148 ± 0.00033** | −2.32 ± 0.38 |
| early odds | 0.00043 ± 0.00011 | −1.14 ± 0.16 | 0.18847 → 0.18786 | **0.00061 ± 0.00020** | −1.50 ± 0.39 |
| closing odds | 0.00014 ± 0.00006 | −0.67 ± 0.16 | 0.18743 → 0.18713 | **0.00030 ± 0.00012** | −1.13 ± 0.39 |

About 18,000 matches in the six leagues, 3,734 in Serie A. **Everything
passes**, past-odds and two-speed by four standard errors, and the value adds
to the closing odds in both steps, by more than two. On Serie A the gains are
larger than expected; the weights stay the ones fixed in advance.

## Looking for a mistake

A result against the closing odds deserves suspicion. After the test, these
checks were made:

- **Could the squads hold news from the match itself**, such as a bench
  listing only those who came on? No: benches are complete (18 to 23
  players, by the rules of each league and year), and practically nobody
  played without being listed.
- **Does another source agree?** For four matches of 2025-26 Highlightly lists
  the same squads: seven sides of eight are identical, the other differs by
  one player.
- **Is it one season, or one kind of match?** On the other eleven leagues the
  weight is negative in every period, at every stage of the season, and with
  short benches as with long ones.
- **Would any numbers do?** With the values shuffled within each league and
  season, 200 times, the effect disappears.
- **Is the average closing price just slow?** Pinnacle, often taken as the
  sharpest bookmaker, gives the same answer: 0.00015 ± 0.00004 on 36,977
  matches of all the leagues, Serie A included.

## What it means, and what it does not

The market knows the line-ups, and still seems to count the absences a little
too little. It is the first time this project improves on the closing odds.

- **It improves the bookmakers' forecast; it does not replace it.** Our own
  best model, past-odds with today's squads, comes close to the early odds
  (0.18887 against 0.18847 on the same matches) and stays behind the closing
  ones (0.18743).
- **It is not a way to win money.** The gain is far smaller than the margin
  in the prices, and nothing here is betting advice.
- **It exists only in the last hour.** For a forecast made days before, the
  correction with the last squad remains.

## All the test matches

As `seriea evaluate` counts them, including those where the value is unknown
and nothing changes. The package gives the same numbers as the separate
script that ran the test:

| Forecast | Matches | RPS | With today's squads | Gain |
|---|---|---|---|---|
| early odds | 4,329 | 0.1881 | **0.1876** | 0.00053 ± 0.00018 |
| past-odds | 4,329 | 0.1897 | **0.1888** | 0.00101 ± 0.00027 |
| two-speed | 4,329 | 0.1933 | **0.1920** | 0.00127 ± 0.00029 |
| average closing odds (from 2019-20) | 2,810 | 0.1905 | **0.1902** | 0.00031 ± 0.00013 |

With today's squads past-odds is 0.0006 ± 0.0005 from the early odds: about
one standard error. The comparison is not even, though: the early odds were
set days before, without the squads.

The line-ups of matches still to be played are not downloaded yet: `seriea
update` asks only for finished matches. That belongs to the phase that will
forecast the next round.
