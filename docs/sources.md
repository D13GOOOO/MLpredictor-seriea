# Data sources survey (phase 7.1)

Every source of information that might help forecast Serie A matches, checked
one by one in December 2026: what it adds, how far back it goes, whether its
information was known before kick-off, under which terms it may be used, and
what it costs. The survey started from the best-known sites and datasets and
worked down. Its verdicts decide what sub-phases 7.2 to 7.5 will build.

Facts were checked on the sources' own pages on 20 December 2026, unless a
row says otherwise. Where a fact could not be checked (a page refused the
request, or did not say), the table says **unverified**: those points are
settled before any code depends on them.

## What a source must offer

1. **History.** To find out whether a piece of information helps, it must
   exist for the tuning seasons (2005-06 to 2014-15) and the test seasons
   (2015-16 onwards). A source that covers only recent seasons can still be
   evaluated on them, with less certainty.
2. **Known before kick-off.** A value recorded after the match (who actually
   played, a result) may only be used for later matches. The source must make
   it possible to tell.
3. **The current season.** A model can only use information it will also
   have for next weekend's matches. A dataset that stopped updating can help
   research, but not the forecasts.
4. **Terms that allow it.** The project only uses data whose terms allow this
   use: no scraping where a site forbids it (the same principle that kept the
   project away from ClubElo's pages when its API closed).
5. **Value for effort.** Football is noisy: a source enters the model only if
   it improves the forecasts by more than chance (see the
   [roadmap](../README.md#phase-7-information-expansion)).

## Summary

| Source | What it adds | Serie A history | Terms and cost | Verdict |
|---|---|---|---|---|
| **football-data.co.uk** (already used) | Asian handicap odds, closing odds for every market, Betfair Exchange prices | Handicap odds from 2003-04; closing 1X2 (Pinnacle) 2012-13 to 2025-26; closing odds for all markets and the market handicap line from 2019-20 | Free ("My data is free"); no explicit licence | **Use**, sub-phase 7.4 |
| **Our own match table** | Standings situation, what is at stake, schedule within Serie A | Every season | Ours | **Use**, 7.2 |
| **Wikipedia** (added in 7.3) | Every match of the European cups, the Coppa Italia and the Supercoppa, with dates, fixtures to come included | Every season of the European cups; Coppa Italia from 1995-96 (one gap) | CC BY-SA 4.0 | **Used**, 7.3 (see `docs/cups.md`) |
| **Italian Wikipedia**, club-season articles (added in 7.5) | Every league scorer of each match, the summer and winter transfers, the squad | Every Serie A club since 2004-05; transfer tables for 8 to 16 of 20 clubs until 2007-08, nearly all since | CC BY-SA 4.0 | **Used**, 7.5 (see `docs/squads.md`) |
| **openfootball/champions-league** | Match-by-match results of the Champions League, Europa League and Conference League | Champions League 2011-12 to 2025-26; Europa League only from 2020-21, Conference League from 2021-22 (checked in 7.3) | CC0 (public domain) | **Cross-check only**, 7.3: too incomplete |
| **football-data.org**, free tier | Serie A and Champions League fixtures and results, current season included | Champions League: current season and the two before; nothing else past (tested in 7.3) | Free with registration, 10 calls a minute; attribution required | **Cross-check** in 7.3; the fixture list, phase 12 |
| **Wikidata** | Head coaches with start and end dates (property P286), stadium locations | Varies by club | CC0 | **Use**, 7.2, cross-checked by hand |
| **Open-Meteo** historical weather | Temperature, rain and wind at the stadium at kick-off | Archive back to 1940 (third-party claim, unverified) | CC BY 4.0; free for non-commercial use | **Try**, 7.2; little expected |
| **FiveThirtyEight** SPI | xG, non-shot xG, game-state-adjusted scores, match importance | 2016-17 to 2022-23; no updates since June 2023 | CC BY 4.0 | **Research only**: ends in 2023 |
| **StatsBomb** open data | Full event data | Serie A 2015-16 only (and 1986-87) | Free for research, attribution required | **Research only**: one season |
| **Wyscout** public dataset (Pappalardo et al., 2019) | Full event data | Serie A 2017-18 (unverified; pages refused the request) | Unverified | **Research only** |
| **API-Football** | Line-ups, injuries and suspensions, player statistics, coaches, odds | Unverified; the free plan limits seasons | From 19 $/month (7,500 requests a day); free plan: 100 requests a day | **Not used**: no paid sources (the free plan stays possible, with an account) |
| **Highlightly**, free plan (added on 23 December 2026) | Line-ups with the bench, substitutions | 2026-27 complete so far; older seasons with gaps | Free with registration, 100 requests a day; storing allowed, passing the data on and betting operations forbidden | **Usable** for the current season, tested with a key (see `docs/players.md`) |
| **football-data.org**, Deep Data | Line-ups, substitutions, cards, squads | Unverified ("10 seasons of history" is stated for another plan) | 29 €/month | **Not used**: no paid sources |
| **Sportmonks** | Line-ups, xG, predictions; injuries unverified | Unverified | From 29 €/month; 14-day trial | **Not used**: no paid sources |
| **transfermarkt-datasets** (Kaggle / GitHub) | Line-ups, appearances, cards and goals, market values, transfers | Unverified start; **stopped at 6 July 2026** | CC0 on the repository, but built from Transfermarkt pages | **Research only** (owner's decision): cannot serve the current season |
| **Transfermarkt** (the site) | Market values, injuries, line-ups, coaches | Long | Terms reported to forbid automated extraction | **Excluded** |
| **FBref** / Sports Reference | Line-ups, player statistics | Long | Data use policy: tools built on scraped data need permission and a licence fee | **Excluded** unless licensed |
| **Understat** | xG | Already used, via the Internet Archive | Site offline since November 2026 | Nothing more to take |
| **ClubElo** | Elo ratings | – | API closed in September 2026 | Excluded (the project has its own Elo) |
| **EA Sports FC / FIFA ratings** (Kaggle re-uploads) | Player ratings per season | FIFA 15 to FC 24 in the best-known dataset | Scraped from third-party sites; licences of the copies unclear | **Excluded** for now |
| **European Soccer Database** (Kaggle) | Line-ups, player attributes, odds | 2008 to 2016 | ODbL according to a mirror (unverified on Kaggle) | **Research only**: ends in 2016 |
| **engsoccerdata** | Historical results | To 2020 | GPL, but its README says non-commercial use only: contradictory | Excluded: nothing beyond football-data |
| **Betfair** historical data | Exchange prices | Basic tier: last traded price per minute | Free basic tier with an account | Excluded: football-data already carries Betfair Exchange prices |
| **The Odds API** | Historical odds | From June 2020 | Paid | Excluded: redundant |

## The sources in detail

### Free and usable now

**football-data.co.uk: much more than we read today.** The files the project
already downloads contain far more than the average odds it keeps. Checking
every cached Serie A file:

| Columns | Serie A seasons |
|---|---|
| Over/under 2.5 goals odds | from 2002-03 |
| Asian handicap odds (several bookmakers) | from 2003-04; the market average from 2005-06 |
| Pinnacle closing 1X2 odds | 2012-13 to 2025-26 (Pinnacle's prices stop during 2025-26) |
| Closing odds for every market (1X2, over/under, Asian handicap) and the market's handicap line (`AHh`, `AHCh`) | from 2019-20 |
| Betfair Exchange prices | from 2024-25 |
| Referee | only 2005-06 and 2006-07: no use |
| xG | only 2026-27 (already used) |

The Asian handicap line is the market's estimate of the goal difference, and
the over/under prices of the total goals: together, the bookmakers' expected
goals for both sides, before kick-off. The move from the early to the closing
odds measures the late news (line-ups, injuries) the market absorbed.
football-data.co.uk states "My data is free" but gives no formal licence; the
project already relies on it. Odds for weekend matches are collected on
Friday afternoons and for midweek matches on Tuesday afternoons, so the
"early" odds are known two or three days before kick-off. → **Sub-phase 7.4**,
as the separate *model + market* track.

**Our own match table.** Without any new source: the points each side needs
(title race, European places, relegation), how many matches are left, whether
a team has nothing to play for, rest days between Serie A matches. →
**Sub-phase 7.2**.

**openfootball (CC0).** `openfootball/champions-league` holds the Champions
League, Europa League and Conference League match by match, for the 15
seasons 2011-12 to 2025-26, in a plain text format with dates, results and
scorers. `openfootball/italy` holds Serie A from 2013-14 and describes itself
as covering the Coppa Italia too (not yet verified file by file). Both are
dedicated to the public domain. Gaps: the seasons before 2011-12 (half of the
tuning seasons) and the current season. → **Sub-phase 7.3**. *Checked file
by file in 7.3: the Europa League appears only from 2020-21, the Conference
League from 2021-22 and the Coppa Italia for 2020-21 to 2024-25 only, too
little to count a club's matches; Wikipedia replaced it, and openfootball
served to check Wikipedia's dates.*

**football-data.org, free tier.** Twelve competitions, including Serie A and
the Champions League, with fixtures and results of the current season, for
free after registering, at up to 10 requests a minute. It can fill the
current-season gap of openfootball for the Champions League, and is a
candidate for the fixture list of phase 12. The Europa League, the Conference
League and the Coppa Italia are not in the free list. Its terms are to be
read when registering. → **Sub-phase 7.3**. *Tested with a free key in 7.3:
past seasons are limited to the two before the current one, and only for
the Champions League. Its terms ask for the credit "Football data provided
by the Football-Data.org API" wherever its data is shown, allow one
application per key and forbid keys in code repositories. It served to check
Wikipedia's dates of the current Champions League; its fixture list of
Serie A remains the candidate for phase 12.*

**Wikidata (CC0).** Clubs carry their head coaches (property P286) with start
and end dates as qualifiers, and stadiums their coordinates. Completeness
varies from club to club, so the coach list will be checked against
Wikipedia by hand: there are only about ten changes a season. The
coordinates give the travel distance of the away side. → **Sub-phase 7.2**.

**Open-Meteo (CC BY 4.0).** Historical weather by location and hour, free for
non-commercial use (which this portfolio project is), with attribution. The
effect of weather on Serie A results is likely small; it is cheap to test.
→ **Sub-phase 7.2**, low priority.

### Useful for research, not for the forecasts

These cannot feed a model that has to forecast next weekend, because they
stop in the past; they can still answer questions ("would market values
help?") that decide whether a paid source is worth it.

- **FiveThirtyEight SPI** (CC BY 4.0): match by match from 2016, with xG,
  non-shot xG, game-state-adjusted scores and a 0-100 *importance* of each
  match for each side. Updates stopped on 13 June 2023.
- **StatsBomb open data**: every event of Serie A 2015-16, free for research
  with attribution to StatsBomb.
- **Wyscout public dataset** (Pappalardo et al., *Scientific Data*, 2019):
  events of the 2017-18 season of the big leagues; licence not verified (the
  pages refused automated requests).
- **European Soccer Database** (Kaggle, Hugo Mathien): 2008 to 2016, ODbL
  according to a mirror; contents not verified.
- **transfermarkt-datasets**: CC0 on its repository and very rich (line-ups,
  appearances, events, market values), but its maintainer announced on
  5 September 2026 that updates are paused indefinitely, with data current to
  6 July 2026. It is also built from Transfermarkt's pages, whose own terms
  are reported to forbid automated extraction, and the CC0 waiver cannot
  clear rights its author does not hold.

### Paid: not used (owner's decision)

Line-ups, injuries and player statistics, with history and the current
season, only come from paid services. The three candidates:

| Service | Price | What matters | Open questions |
|---|---|---|---|
| **API-Football** (api-sports.io) | From 19 $/month (Pro, 7,500 requests a day); free plan with 100 requests a day and limited seasons | Line-ups, injuries and suspensions with dates (per player), player statistics, coaches, odds | How far back each of them goes for Serie A |
| **football-data.org** Deep Data | 29 €/month | Line-ups, substitutions, cards, squads | History depth; no injuries listed |
| **Sportmonks** | From 29 €/month; 14-day trial | Line-ups, xG, predictions | Injuries; history depth |

Prices are those published on 20 December 2026 (API-Football's from
third-party pages, since its own page refused automated requests). The
recommended path: use **API-Football's free plan** to check, at no cost,
exactly how far back line-ups and injuries go for Serie A, then decide on a
month of the paid plan to download the history. An API key would be kept out
of the repository, in an environment variable.

### Excluded

- **Transfermarkt, FBref, SofaScore, FotMob, WhoScored**: no open-data offer;
  Transfermarkt's terms are reported to forbid automated extraction, and
  Sports Reference requires permission and a licence fee for tools built on
  its data. They would only be considered with a licence.
- **EA Sports FC / FIFA ratings**: the datasets in circulation are scraped
  copies with unclear licences, and the ratings are partly built from the
  very performances we are trying to forecast.
- **Understat, ClubElo**: already handled (archived copies; own Elo).
- **engsoccerdata, Betfair historical data, The Odds API**: nothing that
  football-data.co.uk does not already give.

## Decisions

Taken in this survey:

1. **Sub-phase 7.2** uses our own table, Wikidata (coaches, stadiums) and, at
   low priority, Open-Meteo.
2. **Sub-phase 7.3** uses openfootball for 2011-12 to 2025-26 and
   football-data.org's free tier for the current season. The gap before
   2011-12 means the tuning seasons can only be partly used for European
   fatigue; sub-phase 7.3 looks for an open source of older European results
   first. *It found one: Wikipedia covers every competition and season, and
   replaced both (see `docs/cups.md`).*
3. **Sub-phase 7.4** uses football-data.co.uk's columns we already download,
   as the separate *model + market* track. *Done with the result and
   over/under odds, early and closing (see `docs/market.md`); the Asian
   handicap was left out, as it prices again the goal difference the result
   odds already pin down.*
4. Research-only sources may be used in analyses and notebooks, never as
   inputs of the forecasting models.

Taken by the owner on 20 December 2026:

5. **No paid sources.** Every free, usable source is taken; the paid services
   (API-Football, football-data.org Deep Data, Sportmonks) are not. Line-ups
   and injuries with history therefore stay out of reach, which sets the
   limit of sub-phase 7.5: it works with what the free sources hold. *A
   second survey in 7.5 confirmed that no free source has line-ups or
   minutes with history; Italian Wikipedia's article on each club's season
   has every league scorer and the summer transfers for every season since
   2004-05, and 7.5 built its squad features from them (see
   `docs/squads.md`). They did not pass the selection rule.*
6. **transfermarkt-datasets is used for research only.** The project
   downloads the dataset as its maintainer published it, under CC0, and never
   collects anything from Transfermarkt's site itself. Since the data stops
   in July 2026, it cannot feed the forecasts of the current season; it can
   answer questions such as how much line-ups or market values would have
   helped in past seasons.

Taken in phase 12, on 23 December 2026:

7. **football-data.org's free tier gives the fixture list**, with the credit
   its terms ask for. It agreed with our table on every kick-off and score;
   the alternatives are out of date (openfootball) or do not allow storing
   their data (fixturedownload.com). See `docs/fixtures.md`.

Free services that need an account (the free tiers of football-data.org and
API-Football) are registered by the owner, if and when a sub-phase needs
them; their keys stay in environment variables, never in the repository.

## References

- football-data.co.uk: [notes](https://www.football-data.co.uk/notes.txt),
  [Italy page](https://www.football-data.co.uk/italym.php),
  [disclaimer](https://football-data.co.uk/disclaimer.php)
- [openfootball/champions-league](https://github.com/openfootball/champions-league),
  [openfootball/italy](https://github.com/openfootball/italy),
  [openfootball/europe](https://github.com/openfootball/europe)
- football-data.org: [pricing](https://www.football-data.org/pricing),
  [coverage](https://www.football-data.org/coverage)
- Wikidata: [head coach (P286)](https://www.wikidata.org/wiki/Property:P286)
- Open-Meteo: [licence](https://open-meteo.com/en/licence),
  [terms](https://open-meteo.com/en/terms),
  [pricing](https://open-meteo.com/en/pricing)
- FiveThirtyEight: [data repository](https://github.com/fivethirtyeight/data),
  [soccer-spi](https://github.com/fivethirtyeight/data/blob/master/soccer-spi/README.md)
- StatsBomb: [open data](https://github.com/statsbomb/open-data),
  [Serie A 2015-16 release](https://statsbomb.com/news/the-2015-16-big-5-leagues-free-data-release-serie-a/)
- Wyscout public dataset: [Scientific Data article](https://www.nature.com/articles/s41597-019-0247-7),
  [figshare collection](https://figshare.com/collections/Soccer_match_event_dataset/4415000)
- transfermarkt-datasets: [repository](https://github.com/dcaribou/transfermarkt-datasets),
  [pause announcement](https://github.com/dcaribou/transfermarkt-datasets/discussions/383)
- API-Football: [pricing](https://www.api-football.com/pricing),
  [overview of plans](https://sportdex.net/providers/api-sports/),
  [comparison](https://highlightly.net/blogs/best-football-apis-in-2026)
- Sportmonks: [plans](https://www.sportmonks.com/football-api/plans-pricing),
  [Serie A](https://www.sportmonks.com/football-api/serie-a-api)
- Sports Reference: [data use](https://www.sports-reference.com/data_use.html),
  [bot traffic](https://sportsreference.com/bot-traffic.html)
- Transfermarkt terms, as reported by:
  [soccerdata FAQ](https://soccerdata.readthedocs.io/en/stable/_sources/faq.rst.txt)
- Kaggle re-uploads: [European Soccer Database mirror](https://huggingface.co/datasets/julien-c/kaggle-hugomathien-soccer),
  [EA Sports FC 24 dataset](https://baselight.app/u/kaggle/dataset/stefanoleone992_ea_sports_fc_24_complete_player_dataset)
- [engsoccerdata](https://rdrr.io/github/jalapic/engsoccerdata),
  [Betfair data sources](https://betfair-datascientists.github.io/modelling/dataSources)
