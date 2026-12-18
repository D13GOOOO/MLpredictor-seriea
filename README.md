# Serie A Predictor

Probabilistic models for Italian Serie A matches and Monte Carlo simulations of
the season, built on open football data.

The goal is to answer questions like *"what are the chances of a home win in
Inter–Juventus?"* or *"how likely is each team to win the title, reach the
Champions League or be relegated?"* with probabilities that are **honestly
evaluated**: every model is tested only on matches it has never seen, and
compared against the bookmakers' odds, the hardest benchmark there is.

> **Status:** phases 1 to 4 of 17 complete: the data foundation, historical xG, Elo
> ratings, the evaluation framework and time-decay weighting. See the
> [roadmap](#roadmap) and the [first results](#results-so-far).

## Quick start

Requires Python 3.12 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS / Linux

pip install --require-hashes -r requirements-dev.txt
pip install --no-deps -e .

seriea update        # download every Serie A season since 1993-94 (about a minute the first time)
seriea info          # season-by-season overview of what was downloaded
seriea ratings       # current Elo ratings of the teams
seriea evaluate      # backtest the models on 2015-16 onwards and compare them with the bookmakers
seriea tune-elo      # search the best Elo settings on 2005-06 to 2014-15 (about a minute)
seriea tune-recency  # search how fast old matches should fade, on the same seasons
```

From Python or a notebook:

```python
from seriea.data import load_matches

matches = load_matches()  # one row per match, columns described in docs/data.md

from seriea.ratings.elo import compute_elo

matches = matches.join(compute_elo(matches))  # adds pre-match Elo ratings (docs/ratings.md)
```

## Roadmap

The work is split into small phases, tackled one at a time. Each phase ends
with its tests, its documentation and, for every new model, a walk-forward
evaluation against the bookmakers on the test seasons (2015-16 onwards).

**Foundations**

| Phase | Content | Status |
|---|---|---|
| 1. Data foundation | Safe downloads, football-data.co.uk ingestion (results, stats, odds), cleaning, validation, CLI | ✅ Done |
| 2. Richer data | Historical xG from Understat (via the Internet Archive), cross-checked against the main source; our own Elo ratings | ✅ Done |
| 3. Evaluation framework | Walk-forward backtesting, log loss / RPS / Brier / calibration, baselines and bookmaker odds, Elo model with tuned settings | ✅ Done |

**Models**

| Phase | Content | Status |
|---|---|---|
| 4. Recency | Give recent matches more weight than old ones when fitting, to follow changes such as the shrinking home advantage; apply it to the Elo model | ✅ Done |
| 5. Poisson goals model | Attack and defence strength for every team, goals as Poisson counts: a model that forecasts scores, not only results | Planned |
| 6. Dixon–Coles | The standard refinement of the Poisson model: correction for low scores (0-0, 1-0, 1-1) and time decay, tuned on the tuning seasons | Planned |
| 7. Expected goals | Ratings fitted on xG as well as goals, and the best mix of the two | Planned |
| 8. Feature table | Pre-match features for every match (ratings, form, rest days, rolling xG and shots, model outputs), each checked for look-ahead | Planned |
| 9. Machine learning | A model trained on the feature table (regularised logistic regression, then gradient boosting), with careful tuning | Planned |
| 10. Ensembles and calibration | Combining models, recalibrating their probabilities, final comparison with the bookmakers | Planned |

**Season simulation**

| Phase | Content | Status |
|---|---|---|
| 11. Fixtures | A reliable source for the full fixture list of the current season, validated and cached | Planned |
| 12. Monte Carlo simulation | Simulate the remaining matches thousands of times, with Serie A tie-break rules: title, Champions League and relegation odds | Planned |
| 13. Simulation backtest | Were past simulations right? Check their probabilities against how earlier seasons really ended | Planned |

**Interfaces**

| Phase | Content | Status |
|---|---|---|
| 14. Command line | `seriea predict` for the next matches, `seriea simulate` for the season, tidy output | Planned |
| 15. Notebooks | Guided analyses: the data, the models, the evaluation, the simulations | Planned |
| 16. Web app | Streamlit dashboard with forecasts, ratings and season odds | Planned |
| 17. Finishing touches | Automatic checks on every change (continuous integration), final documentation review | Planned |

## Project layout

```
src/seriea/
├── cli.py            the `seriea` command
├── config.py         where data is stored
├── seasons.py        the Season type ("2025-26")
├── teams.py          canonical team names
├── forecasts.py      the shape of a forecast: home/draw/away probabilities
├── recency.py        time-decay weights: recent matches count more
├── data/
│   ├── http.py           the only way the project talks to the internet
│   ├── storage.py        atomic file writes
│   ├── football_data.py  football-data.co.uk: download and parsing
│   ├── wayback.py        reading archived pages from the Internet Archive
│   ├── understat.py      historical xG from archived Understat pages
│   ├── validation.py     sanity checks on the match table
│   ├── pipeline.py       update_matches() / load_matches()
│   └── summary.py        overviews for the CLI and notebooks
├── ratings/
│   └── elo.py            Elo ratings computed from the results
├── evaluation/
│   ├── metrics.py        log loss, RPS, Brier score, calibration tables
│   ├── backtest.py       walk-forward backtest and the Model interface
│   ├── report.py         models side by side, on the same matches
│   └── tuning.py         choosing the Elo settings and half-life on past seasons
└── models/
    ├── baselines.py      1/3 each; historical frequencies
    ├── bookmakers.py     probabilities implied by the betting odds
    ├── ordered_logit.py  from one strength gap to three probabilities
    └── elo.py            the Elo model
tests/                offline unit tests (+ opt-in network tests)
docs/
├── data.md           sources, table schema, coverage, validation
├── ratings.md        how the Elo ratings work and how their settings were chosen
├── evaluation.md     how models are tested, and the results
└── development.md    setup, checks, dependency updates, PyCharm
LICENSE               proprietary license, all rights reserved
```

## Results so far

Walk-forward backtest on the 4,329 Serie A matches from 2015-16 to December
2026. Every forecast was made by a model trained only on earlier seasons.
The scores are ranked probability scores, where lower is better:

| Model | RPS |
|---|---|
| Bookmakers (average odds, margin removed) | **0.1885** |
| Elo model | 0.1944 |
| Historical home/draw/away frequencies | 0.2315 |
| 1/3 each | 0.2357 |

Elo gets most of the way from the naive baselines to the bookmakers, but the
bookmakers remain clearly better in every season. Since phase 4 the Elo model
lets old matches fade (a match counts half as much every three years), which
helps it follow a striking decline of the home advantage: a small but
consistent gain, from 0.1947 to 0.1944. The details are in
[docs/evaluation.md](docs/evaluation.md).

## Design principles

- **Simple parts.** Each module does one job and starts with a docstring that
  explains it. Plain functions and dataclasses; no clever frameworks.
- **No look-ahead.** A prediction for a match may only use information
  available before kick-off. The backtest hides every outcome from the model
  it tests, and the tests check that features never use later matches.
- **Fail loudly on bad data.** Downloads are validated before they are saved;
  an unknown team name or an inconsistent score stops the pipeline.
- **Secure by default.** Network access only over HTTPS to an allowlist of
  hosts, with timeouts and size limits; dependencies pinned with hashes and
  audited with `pip-audit`; no `pickle` for stored artifacts.

## Data sources

- [football-data.co.uk](https://www.football-data.co.uk/): results, match
  statistics and bookmaker odds for every Serie A season since 1993-94, plus
  xG from 2026-27.
- [Understat](https://understat.com/): match xG from 2015-16 to 2024-25, and
  part of 2025-26. Understat has been offline since November 2026, so the data
  is read from copies of its pages kept by the
  [Internet Archive](https://web.archive.org/).

Elo ratings are computed by the project itself. The plan was to use
[ClubElo](http://clubelo.com/), but its free API closed in September 2026.
Many thanks to the people who keep these resources free.

## Disclaimer

This is an educational and research project. Football is noisy and the
bookmakers' odds are very hard to beat: nothing here is betting advice.

## License

Copyright (c) 2026 Diego Guerini. **All rights reserved.**

This is proprietary software, not open source. The code is visible here, but
that does not give you the right to use it: without the author's written
permission you may not copy, modify, distribute or reuse any part of it, for
commercial purposes or otherwise. See [LICENSE](LICENSE) for the full terms.

The third-party libraries the project depends on keep their own licenses, and
the downloaded data keeps the terms of the sites it comes from.
