# Data

## Sources

### football-data.co.uk

One CSV per season at `https://football-data.co.uk/mmz4281/<code>/I1.csv`
(`I1` = Serie A, `<code>` = e.g. `2526` for 2025-26). Serie A starts in 1993-94.
The column meanings are documented on the site in `notes.txt`.

Quirks the parser deals with (see `src/seriea/data/football_data.py`):

| Quirk | Handling |
|---|---|
| Dates are `dd/mm/yy` until 2017-18, `dd/mm/yyyy` afterwards | Format picked from the length of each value |
| Recent files start with a UTF-8 byte-order mark | Decoded with `utf-8-sig` (Latin-1 as a fallback) |
| Old files have unnamed trailing columns, and rows with extra empty cells | Ignored; a *non-empty* extra cell is an error |
| Columns renamed over time (`BbAvH` → `AvgH`) | Each output column lists its possible source names |
| Columns appear and disappear (Pinnacle odds stop in 2025-26) | Missing columns become empty columns, so every season has the same schema |
| The `www.` host redirects to the bare domain | The bare domain is used directly |

### Understat, through the Internet Archive

[Understat](https://understat.com/) published free match xG for Serie A from
2014-15. Each season page (`understat.com/league/Serie_A/<start year>`)
embedded all the season's matches as escaped JSON in a `datesData` variable.
Since November 2026 the site only shows a maintenance page, so we read copies
of those pages saved by the [Internet Archive](https://web.archive.org/)
(`src/seriea/data/wayback.py` and `src/seriea/data/understat.py`).

How the copy for a season is chosen:

1. Ask the Archive which copies exist of the season's page (taken after the
   season began) and of the main league page (taken while the season was the
   current one, since that page always showed the season in progress).
2. Drop copies too small to hold data: from early 2026 Understat used a new
   layout that loads data separately and is not usable from the Archive.
3. Open the remaining copies, newest first (up to five). Keep only those whose
   earliest match falls in the season and whose matches all lie in its window.
   Choose the one with the most matches played, and stop at the first complete
   one.

The result is saved in `data/raw/understat/Serie_A_<code>.json`: the address of
the copy used, plus the match records exactly as published. Archived copies
never change, so this file is reused forever (`--refresh` searches again).

Coverage found:

| Seasons | Understat xG |
|---|---|
| 2014-15 | none (no copy of the old layout exists) |
| 2015-16 to 2024-25 | complete |
| 2025-26 | partial: 130 of 380 matches (last old-layout copy, December 2025) |
| 2026-27 | none, but football-data.co.uk has its own xG for this season |

**Cross-check with football-data.co.uk.** Every Understat match must pair up
with exactly one match of the main table (same season, home team and away
team) with the same final score. Out of 3,930 matches, the only difference is
Sassuolo-Pescara 2016-17. Sassuolo won it 2-1 on the pitch (Understat), but it
was awarded 0-3 to Pescara (football-data.co.uk) because Sassuolo had fielded a
player who was not properly registered. Such cases are listed, with their
reason, in `KNOWN_SCORE_DIFFERENCES`. Any new disagreement stops the update.

Understat names three clubs differently (`AC Milan`, `Parma Calcio 1913`,
`SPAL 2013`); they are mapped to canonical names in `src/seriea/teams.py`.

## The match table

`seriea update` writes `data/processed/matches.parquet`; `load_matches()` reads
it. One row per match, sorted by date. Missing values are `<NA>` / `NaN`.

| Column | Type | Description |
|---|---|---|
| `match_id` | string | `<season code>-<home>-<away>`, e.g. `2526-inter-milan`; unique |
| `season` | string | e.g. `2025-26` |
| `date` | datetime | Match date |
| `time` | string | Kick-off time `HH:MM` (UK time), from 2019-20 |
| `home_team`, `away_team` | string | Canonical names (see `src/seriea/teams.py`) |
| `home_goals`, `away_goals` | int | Full-time score |
| `result` | string | `H` home win, `D` draw, `A` away win |
| `home_goals_half_time`, `away_goals_half_time` | int | From 1995-96 |
| `home_xg`, `away_xg` | float | Expected goals published by football-data.co.uk, from 2026-27 |
| `home_xg_understat`, `away_xg_understat` | float | Expected goals from Understat, 2015-16 to 2024-25 and part of 2025-26 |
| `home_shots`, `away_shots` | int | From 2005-06 |
| `home_shots_on_target`, `away_shots_on_target` | int | From 2005-06 |
| `home_corners`, `away_corners` | int | From 2005-06 |
| `home_fouls`, `away_fouls` | int | From 2005-06 |
| `home_yellow_cards`, `away_yellow_cards`, `home_red_cards`, `away_red_cards` | int | From 2005-06 |
| `odds_avg_{home,draw,away}` | float | Market average, some days before the match, from 2005-06 |
| `odds_max_{home,draw,away}` | float | Best price in the market, from 2005-06 |
| `odds_avg_close_{home,draw,away}` | float | Market average at kick-off, from 2019-20 |
| `odds_max_close_{home,draw,away}` | float | Best price at kick-off, from 2019-20 |
| `odds_pinnacle_{home,draw,away}` | float | Pinnacle, 2012-13 to mid 2025-26 |
| `odds_pinnacle_close_{home,draw,away}` | float | Pinnacle at kick-off, 2012-13 to mid 2025-26 |
| `odds_b365_{home,draw,away}` | float | Bet365, from 2002-03 |
| `odds_b365_close_{home,draw,away}` | float | Bet365 at kick-off, from 2019-20 |
| `odds_avg_{over,under}_2_5` | float | Market average for over/under 2.5 goals, from 2005-06 |
| `odds_avg_close_{over,under}_2_5` | float | Same, at kick-off, from 2019-20 |

All odds are decimal (a 2.50 price returns 2.50 per unit staked). Closing odds,
especially Pinnacle's, are the sharpest public estimate of a match's
probabilities, which is why they will be the benchmark for our models.

The two xG sources are kept in separate columns on purpose: each provider
computes xG with its own model, so the numbers are similar but not
interchangeable. Models will decide explicitly how to use them.

Note on awarded matches: the score columns hold the official result. For the
rare matches decided by a sports judge (see above), that is not the score
played on the pitch.

Run `seriea info` for the exact coverage of each season.

## Validation

Before saving, `src/seriea/data/validation.py` checks that:

- required values (teams, date, score, result) are present;
- every fixture appears once and no team plays itself;
- goals are non-negative and half-time goals do not exceed full-time goals;
- the result letter matches the score;
- every date falls inside its season (1 July to 31 August of the next year,
  because 2019-20 finished in August 2020);
- odds are above 1 and xG is non-negative;
- every finished season is complete: *n* teams play *n × (n − 1)* matches;
- Understat agrees with football-data.co.uk on every match (see above).

Any failure stops `seriea update` with a list of the offending matches.

## Other tables

`seriea update` also builds five tables beside the match table, used by the
context features (`docs/context.md`, `docs/cups.md`, `docs/squads.md`), by the
correction for the missing regulars (`docs/players.md`) and by the forecasts of
the next round (`docs/fixtures.md`):

| File | Read with | One row per | Source |
|---|---|---|---|
| `data/processed/weather.parquet` | `load_weather()` (`seriea.data.weather`) | match: the day's highest temperature, rain and strongest wind at the home stadium | Open-Meteo's archive |
| `data/processed/cup_matches.parquet` | `load_cup_matches()` (`seriea.data.cups`) | match of a Serie A club in another competition since 1995-96: date, competition, teams (canonical names for Serie A clubs), goals (empty if not played yet) | Wikipedia |
| `data/processed/squad_changes.parquet` | `load_squads()` (`seriea.data.squads`) | Serie A club and season since 2005-06: league goals of last season let go and signed in the summer, per match (empty when unknown), and the day the summer window closed | Italian Wikipedia |
| `data/processed/lineups.parquet` | `load_lineups()` (`seriea.data.lineups`) | player of a squad in a match: minutes played, 0 for who stayed on the bench | Highlightly for the current season, with your own key; `seriea import-lineups` for the past |
| `data/processed/fixtures.parquet` | `load_fixtures()` (`seriea.data.fixtures`) | match of the season in progress, played or not: round, kick-off in universal time, whether it is settled, whether it is over, and the odds of the next few days | football-data.org, with your own key; odds from football-data.co.uk |

A sixth, `data/processed/features.parquet`, is built from all the others by
`seriea features` and read with `load_features()` (`seriea.features.table`):
the pre-match features of every match, by `match_id` ([features.md](features.md)).

The cup table is checked before it is saved: every Serie A club of every
finished season must appear in its Coppa Italia, apart from the known gaps
listed in `docs/cups.md`. The squad table too: each club's scorers must add
up to its goals in the match table (see `docs/squads.md`).

## Caching

Raw files are kept in `data/raw/football_data/` exactly as downloaded. A file
is downloaded again only if it belongs to a season that was still running when
it was fetched and it is older than 6 hours, or if you pass `--refresh`.

Understat data is kept in `data/raw/understat/` and reused forever, because
archived copies cannot change; `--refresh` searches the Archive again.

Wikipedia's articles and lists of titles are kept in `data/raw/wikipedia/`,
by the same rule as football-data.co.uk's files: forever once their season
is over, for 6 hours while it is running.

Highlightly's line-ups are kept in `data/raw/highlightly/`, one file per match
played, and never asked for again: its free plan allows 100 requests a day.
