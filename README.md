# Serie A Predictor

Probabilistic models for Italian Serie A matches and Monte Carlo simulations of
the season, built on open football data.

The goal is to answer questions like *"what are the chances of a home win in
Inter–Juventus?"* or *"how likely is each team to win the title, reach the
Champions League or be relegated?"* with probabilities that are **honestly
evaluated**: every model is tested only on matches it has never seen, and
compared against the bookmakers' odds, the hardest benchmark there is.

> **Status:** built, and waiting for its last exam. The project forecasts the next
> round (`seriea predict`), simulates the rest of the season (`seriea simulate`),
> both tested on past seasons, and shows them in a [web app](#web-app). Four
> [guided notebooks](#guided-notebooks) tell the whole story with charts. What is
> left is a date: at the end of May 2027 the final models, frozen on 1 January, are
> judged once on 220 matches nobody has looked at
> ([the plan](docs/final-check.md)). See the [architecture](#architecture), the
> [roadmap](#roadmap) and the [results](#results-so-far).

## Quick start

Requires Python 3.12 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS / Linux

pip install --require-hashes -r requirements-dev.txt
pip install --no-deps -e .

seriea update            # every Serie A season since 1993-94, the weather and the cup matches
                         # (about 20 minutes the first time, a minute afterwards)
seriea info              # season-by-season overview of what was downloaded
seriea predict           # forecast the next round (needs a free key, see below)
seriea simulate          # title, top four and relegation chances (same key)
seriea web               # the forecasts, the season and the teams in the browser
seriea evaluate-simulation  # were past simulations right?
seriea ratings           # current Elo ratings of the teams
seriea evaluate          # backtest the models on 2015-16 onwards and compare them with the bookmakers
seriea tune-elo          # search the best Elo settings on 2005-06 to 2014-15 (about a minute)
seriea tune-recency      # search how fast old matches should fade, on the same seasons
seriea tune-poisson      # search the Poisson model's window and ridge (a few minutes)
seriea tune-dixon-coles  # the same for Dixon–Coles, half-life included (about 20 minutes)
seriea tune-xg           # how much to learn from the chances created, not only the goals
                         # (about half an hour)
seriea tune-xg-forward   # the same on the real xG, choosing again before every season
                         # (about two hours)
seriea select-context    # which context features (rest, standings, travel, weather,
                         # cup fatigue) clearly help
seriea features          # build the table of 52 pre-match features, for machine learning
seriea features --check  # and verify that none of them looks ahead
seriea tune-market       # does the model add anything to the bookmakers' odds?
seriea final-check       # judge the final models on the sealed matches (from the end of May 2027)
```

Two free keys, kept in environment variables, unlock the season in progress:

- `FOOTBALL_DATA_ORG_KEY`, from [football-data.org](https://www.football-data.org/client/register),
  for the fixture list, without which `seriea predict` has nothing to forecast
  ([docs/fixtures.md](docs/fixtures.md));
- `HIGHLIGHTLY_KEY`, for the line-ups, which make the forecasts a little
  better. An hour before kick-off, `seriea predict --squads` also reads the
  squads just announced.

The line-ups are optional. They need a free key of your
own from [Highlightly](https://highlightly.net/football-api/), in the
`HIGHLIGHTLY_KEY` environment variable; the free plan allows 100 requests a
day, so the first times run `seriea update` on a few days in a row.

From Python:

```python
from seriea.data import load_matches

matches = load_matches()  # one row per match, columns described in docs/data.md

from seriea.ratings.elo import compute_elo

matches = matches.join(compute_elo(matches))  # adds pre-match Elo ratings (docs/ratings.md)
```

## Guided notebooks

The quickest way to see what the project does: four short analyses, with their
charts and results saved inside, to read on GitHub without installing anything.

| Notebook | What it answers |
|---|---|
| [1. The data](notebooks/01_data.ipynb) | What do we know about each match, and since when? Is playing at home still an advantage? Are chances a better guide than goals? |
| [2. The models](notebooks/02_models.ipynb) | How does a list of past results become the probability of every score? |
| [3. The evaluation](notebooks/03_evaluation.ipynb) | How are probabilities judged, how far are the bookmakers, and could the gap be luck? |
| [4. The simulation](notebooks/04_simulation.ipynb) | How may this season end, and were the simulations of the past ones right? |

To run them, `jupyter lab notebooks` after the quick start (details in
[docs/development.md](docs/development.md#notebooks)).

## Web app

`seriea web` opens it in the browser, on this computer only. Four pages:

| Page | What it shows |
|---|---|
| Next round | The chances of every match and, for the one you choose, of every score |
| Season | Title, top four, top six and relegation chances, every final place, the points |
| Teams | Attack and defence of each team today, and the Elo ratings of up to four teams over the years |
| How it works | The method in a few words, how far to trust it, all the sources |

Every page says in a few words what it shows and how to read it, up to when
the data go, and where they come from. The app only reads: `seriea update`
downloads the data, `seriea predict` records the forecasts. More in
[docs/web.md](docs/web.md).

## Architecture

Solid green boxes are at work, the dashed grey one waits for the end of the
season, blue ones are outside the project.

```mermaid
flowchart TB
    subgraph SRC["① External sources"]
        direction LR
        FD["football-data.co.uk<br/>results · match stats · odds"]
        IA["Internet Archive<br/>archived Understat xG"]
        FX["football-data.org<br/>fixture list<br/>Highlightly<br/>line-ups"]
        WD["Wikidata · Open-Meteo · Wikipedia<br/>stadiums · weather<br/>cup matches · transfers"]
        FD ~~~ IA ~~~ WD ~~~ FX
    end

    subgraph DATA["② Data layer · seriea.data"]
        direction LR
        HTTP["HTTP client<br/>HTTPS allowlist<br/>timeouts · size caps"]
        PARSE["Parsers and adapters<br/>old and new CSV formats<br/>archived JSON pages"]
        VAL["Validation<br/>canonical team names<br/>fail-fast checks"]
        TABLE[("Match table<br/>tidy · Parquet<br/>atomic writes")]
        HTTP --> PARSE --> VAL --> TABLE
    end

    subgraph FEAT["③ Ratings and features · computed without look-ahead"]
        direction LR
        ELO["Elo ratings<br/>online updates · carry-over"]
        DECAY["Time-decay weights<br/>exponential half-life"]
        CTX["Context covariates<br/>rest · standings · travel<br/>weather · cup fatigue<br/>squad changes<br/>fixed selection rule"]
        FT["Feature table<br/>form · rolling xG · surprises<br/>model outputs<br/>one look-ahead check"]
        ELO ~~~ DECAY ~~~ CTX ~~~ FT
    end

    subgraph MOD["④ Models · one interface: add_features → fit → predict"]
        direction LR
        BASE["Baselines<br/>uniform · frequencies"]
        BOOK["Bookmakers<br/>implied probabilities<br/>market expected goals"]
        OL["Elo + ordered logit<br/>maximum likelihood"]
        POI["Poisson GLM<br/>attack · defence<br/>ridge prior · time decay<br/>weekly refits"]
        DC["Dixon–Coles<br/>low-score correction<br/>ρ by maximum likelihood"]
        XG["Expected goals<br/>strengths fitted on goals<br/>and chances (xG, shots)"]
        TS["Two-speed<br/>long-run strengths as the<br/>prior of recent ones"]
        PO["Past-odds<br/>strengths from the odds<br/>of earlier matches"]
        ENS["Calibration and ensemble<br/>draws put right<br/>two-speed mixed with Elo"]
        BASE ~~~ BOOK ~~~ OL ~~~ POI ~~~ DC
        XG ~~~ TS ~~~ PO ~~~ ENS
    end

    subgraph EVAL["⑤ Evaluation"]
        direction LR
        WF["Walk-forward backtest<br/>outcomes hidden"]
        SC["Proper scoring rules<br/>RPS · log loss · Brier<br/>calibration"]
        TUNE["Grid search<br/>tuning 2005–15<br/>testing 2015→<br/>sealed from 2027"]
        FC["Sealed final check<br/>frozen models<br/>opens in May 2027"]
        WF ~~~ SC ~~~ TUNE ~~~ FC
    end

    subgraph SIM["⑥ Season simulation · seriea.simulation"]
        direction LR
        MC["Monte Carlo<br/>sampled scores · tie-breaks"]
        TAB["Title · Europe ·<br/>relegation odds"]
        MC --> TAB
    end

    subgraph UI["⑦ Interfaces"]
        direction LR
        CLI["Command line<br/>seriea"]
        NB["Notebooks<br/>guided analyses<br/>tested charts"]
        WEB["Streamlit web app<br/>four pages"]
        CLI ~~~ NB ~~~ WEB
    end

    subgraph KEY["Legend"]
        direction LR
        K1["at work"]
        K2["waiting"]
        K3["external"]
        K1 ~~~ K2 ~~~ K3
    end

    SRC --> DATA --> FEAT --> MOD
    MOD --> EVAL
    MOD --> SIM
    EVAL --> UI
    SIM --> UI
    UI ~~~ KEY

    classDef done fill:#dcfce7,stroke:#15803d,color:#052e16
    classDef waiting fill:#f8fafc,stroke:#94a3b8,stroke-dasharray:5 4,color:#475569
    classDef source fill:#e0f2fe,stroke:#0369a1,color:#082f49
    class FD,IA,WD,FX,K3 source
    class HTTP,PARSE,VAL,TABLE,ELO,DECAY,CTX,BASE,BOOK,OL,POI,DC,XG,TS,PO,ENS,WF,SC,TUNE,MC,TAB,CLI,NB,WEB,FT,K1 done
    class FC,K2 waiting
    style SRC fill:#ffffff,stroke:#cbd5e1,color:#0f172a
    style DATA fill:#ffffff,stroke:#cbd5e1,color:#0f172a
    style FEAT fill:#ffffff,stroke:#cbd5e1,color:#0f172a
    style MOD fill:#ffffff,stroke:#cbd5e1,color:#0f172a
    style EVAL fill:#ffffff,stroke:#cbd5e1,color:#0f172a
    style SIM fill:#ffffff,stroke:#cbd5e1,color:#0f172a
    style UI fill:#ffffff,stroke:#cbd5e1,color:#0f172a
    style KEY fill:#ffffff,stroke:#e2e8f0,color:#64748b
```

### The layers, top to bottom

Data flows downwards, and each layer only uses the ones above it (a
*layered architecture*): the models know nothing about downloads, the
interfaces nothing about how a model is fitted.

1. **External sources.** [football-data.co.uk](https://www.football-data.co.uk/)
   for results, match statistics and odds since 1993-94; the
   [Internet Archive](https://web.archive.org/) for the xG of Understat,
   which went offline in 2026; [football-data.org](https://www.football-data.org/)
   for the fixture list and [Highlightly](https://highlightly.net/) for the
   line-ups of the current season.
2. **Data layer** (`seriea.data`), a small *ETL pipeline*.
   **Extract:** one HTTP client is the only code allowed to touch the
   network: HTTPS only, an allowlist of hosts, timeouts, a cap on response
   size, retries for GET requests only, and a cache so that downloads are
   *idempotent*. **Transform:** one *adapter* per source maps its formats
   (three decades of CSV layouts, JSON embedded in archived web pages) onto a
   single schema, with canonical team names. **Load:** the result is a
   *tidy* table, one row per match, stored as Parquet with *atomic writes*
   (a temporary file, then a rename), so a crash never leaves a half-written
   file. Validation is *fail-fast*: an unknown team or an impossible score
   stops the pipeline instead of slipping into the models.
3. **Ratings and features**, under one rule: whatever is attached to a match
   is a function of *earlier* matches only, so there is no *data leakage*.
   **Elo ratings** are an *online learning* algorithm, updated after every
   match, with *regression to the mean* over the summer. **Time-decay
   weights** make old matches count less, halving every *half-life*.
   **Context covariates** (rest, standings, travel, weather, fatigue from
   the European and cup matches) describe the
   circumstances of a match, and enter a model only if they pass a
   selection rule fixed in advance. The **feature table**
   (`seriea.features`) gathers all of it, with form, chances, results the
   market did not expect and the forecasts of the two best models, in one row
   per match; it is the one part of this layer that also reads from the
   models below. Tests enforce the rule against look-ahead by replacing with
   nonsense everything from a certain day on, and checking that nothing
   computed up to that day changes.
4. **Models.** Every model implements one abstract interface, `Model`, with
   three methods: `add_features`, `fit`, `predict`. This is the *strategy
   pattern*: the backtest, the tuning and the command line work with any
   model, and a new model needs no change elsewhere (the *open/closed
   principle*). The statistics, from the simplest to the most refined:
   - **baselines**: uniform probabilities and historical *base rates*;
   - **bookmakers**: *implied probabilities* with the *overround* removed;
   - **Elo + ordered logit**: a *cumulative link model* turning a rating gap
     into three ordered probabilities, fitted by weighted *maximum
     likelihood*;
   - **Poisson GLM**: attack and defence strengths with a log link, a
     *ridge penalty* that acts as a Gaussian *prior* (a *MAP estimate*),
     fitted with *Newton's method* and refitted every week with
     *warm starts*;
   - **Dixon–Coles**: dependence between low scores, with its ρ by maximum
     likelihood, and time decay;
   - **expected goals**: the same strengths fitted on a mix of goals and
     chances created (xG, or shots on target where there is none), a
     *quasi-likelihood* since the mix is not a whole number;
   - **two-speed**: the same strengths at two time scales, the slow ones
     serving as the prior of the fast ones (a *hierarchical* fit);
   - **past-odds**: strengths fitted on the goals the bookmakers expected in
     matches already played, never on the odds of the match being forecast;
   - tried on the feature table and not used: **regularised multinomial
     logistic regression** and **gradient-boosted trees**, as corrections of
     past-odds ([docs/learning.md](docs/learning.md));
   - **calibration and ensemble**: past-odds with its probabilities corrected
     by five numbers, and two-speed mixed with Elo by a *logarithmic pool*
     (a weighted geometric mean), both fitted by maximum likelihood on other
     leagues ([docs/ensembles.md](docs/ensembles.md)).
5. **Evaluation.** A *walk-forward backtest*, the time-series form of
   cross-validation: each season is forecast by a model trained on earlier
   seasons only, and the outcomes are hidden from it. Forecasts are judged
   with *proper scoring rules* (ranked probability score, log loss, Brier
   score) and *calibration tables*; differences between models come with
   *paired standard errors*. Settings are chosen by *grid search* on tuning
   seasons kept apart from the test seasons.
6. **Season simulation** (`seriea.simulation`). A *Monte Carlo* simulation
   samples the scores of the remaining matches from the past-odds model
   thousands of times, with strengths that follow a *random walk*,
   applies Serie A's tie-break rules, and counts how often each team wins the
   title, reaches the top four or goes down. Like every model, it is
   backtested on past seasons.
7. **Interfaces.** Thin layers over the core library: the `seriea` command
   (no logic of its own, only parsing options and printing), four guided
   notebooks and a Streamlit web app. The package does the work; the
   interfaces only present it. What they draw is part of the package too
   (`seriea.charts` for the notebooks, `seriea.web.blocks` for the web app), so
   that tests can check that it shows the right numbers.

### Engineering principles

- **Single responsibility.** Each module does one job and opens with a
  docstring explaining it. Plain functions and dataclasses, no frameworks.
- **Immutable values, pure functions.** Settings and fitted models are frozen
  dataclasses (`EloSettings`, `OrderedLogit`, `TeamStrengths`); functions
  return new tables instead of changing their inputs.
- **Fail fast, fail loudly.** Bad data and meaningless settings raise clear
  errors at once; the command line shows expected errors as one-line
  messages and lets real bugs show their full traceback.
- **Tests that need no internet.** Fake HTTP sessions, hand-written files
  with the real quirks, and a *synthetic league* whose true team strengths
  are known, so tests can check that a model learns what it should
  (*simulation-based testing*). Tests against the real websites are opt-in.
- **Static checks.** `mypy --strict` for types; `ruff` for style, likely
  bugs and security rules (the checks of *bandit*).
- **Secure by default.** Network allowlist, no `pickle` for stored data,
  dependencies pinned with hashes (`uv`) and audited for known
  vulnerabilities (`pip-audit`).

### Statistical principles

- **No look-ahead.** A forecast uses only what was known before kick-off.
- **Honest evaluation.** Out-of-sample only, scored with proper scoring
  rules, against the strongest benchmark available: the bookmakers.
- **Tuning is learning too.** Settings are chosen on 2005-06 to 2014-15 with
  a rule fixed in advance; the test seasons, 2015-16 onwards, are used once.
- **Shrinkage for small samples.** Priors and penalties keep a team with a
  handful of matches from looking like a world-beater.
- **Report uncertainty, and failures.** Every comparison comes with its
  standard error, and a model that does not help is reported as such (see
  the Poisson model in [the results](#results-so-far)).

## How it was built

The project was rewritten from scratch in two stages, with a different
method for each.

```mermaid
flowchart LR
    subgraph P1["Part 1 · Foundations · phases 1–3"]
        direction TB
        A1["Data retrieval<br/>safe downloads · caching"]
        A2["Cleaning and validation<br/>canonical team names<br/>score and schema checks"]
        A3["Evaluation framework<br/>walk-forward backtest<br/>proper scoring rules<br/>baselines · bookmakers"]
        A1 --> A2 --> A3
    end

    subgraph P2["Part 2 · Models, test-driven · phase 4 onwards"]
        direction TB
        B1["Feature branch<br/>feature/phase-N"]
        subgraph TDD["TDD cycle"]
            direction LR
            R["🔴 Red<br/>failing test<br/>committed"]
            G["🟢 Green<br/>simplest code<br/>that passes"]
            F["🔵 Refactor<br/>tests stay green"]
            R --> G --> F --> R
        end
        B2["Tuning on 2005–15<br/>selection rule fixed first"]
        B3["One evaluation<br/>on 2015 onwards"]
        B4["Docs · pull request<br/>merge into master"]
        B1 --> TDD --> B2 --> B3 --> B4
    end

    P1 --> P2

    classDef step fill:#eef2ff,stroke:#4f46e5,color:#1e1b4b
    classDef red fill:#fee2e2,stroke:#dc2626,color:#450a0a
    classDef green fill:#dcfce7,stroke:#15803d,color:#052e16
    classDef blue fill:#dbeafe,stroke:#2563eb,color:#172554
    class A1,A2,A3,B1,B2,B3,B4 step
    class R red
    class G green
    class F blue
    style P1 fill:#ffffff,stroke:#cbd5e1,color:#0f172a
    style P2 fill:#ffffff,stroke:#cbd5e1,color:#0f172a
    style TDD fill:#f8fafc,stroke:#94a3b8,color:#0f172a
```

**Part 1: foundations (phases 1 to 3).** Data came first, because every
number downstream depends on it. The first step was a survey of the free
sources, which in 2026 had changed a lot: FBref had lost its xG data,
Understat had gone offline (its pages are now read from the Internet
Archive), and the ClubElo API had closed (so the project computes its own Elo
ratings). Then came retrieval, cleaning and validation, and then the
evaluation framework, *before* any serious model, so that every model since
has been judged by the same rules. Tests were written alongside the code,
built around the real quirks of the data: two date formats, renamed columns,
a match awarded 0-3 after being played 2-1.

**Part 2: models, test-driven (phase 4 onwards).** Each phase now follows
*test-driven development* and the *GitHub flow*: a branch per phase, a
failing test committed before the code that makes it pass, a pull request at
the end. Empirical choices, such as a half-life or a ridge penalty, are not
something a unit test can decide; they follow the tuning protocol above. The
details are in [docs/development.md](docs/development.md#workflow).

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'git0': '#2563eb', 'git1': '#d97706', 'git2': '#059669', 'git3': '#7c3aed', 'gitBranchLabel0': '#ffffff', 'gitBranchLabel1': '#ffffff', 'gitBranchLabel2': '#ffffff', 'gitBranchLabel3': '#ffffff', 'commitLabelColor': '#0f172a', 'commitLabelBackground': '#f1f5f9'}, 'gitGraph': {'mainBranchName': 'master', 'rotateCommitLabel': true}} }%%
gitGraph
    commit id: "phases 1–3"
    branch feature/phase-4-recency
    checkout feature/phase-4-recency
    commit id: "test: decay weights" type: REVERSE
    commit id: "feat: decay weights"
    commit id: "test: weighted fit" type: REVERSE
    commit id: "feat: weighted fit"
    commit id: "feat: tuned defaults" type: HIGHLIGHT
    commit id: "docs: results"
    checkout master
    merge feature/phase-4-recency id: "PR #1"
    branch feature/phase-5-poisson
    checkout feature/phase-5-poisson
    commit id: "test: scores" type: REVERSE
    commit id: "feat: scores"
    commit id: "test: Poisson model" type: REVERSE
    commit id: "feat: Poisson model"
    commit id: "perf: warm starts"
    commit id: "feat: tuned settings" type: HIGHLIGHT
    commit id: "docs: architecture"
    checkout master
    merge feature/phase-5-poisson id: "PR #2"
    branch feature/phase-6-dixon-coles
    checkout feature/phase-6-dixon-coles
    commit id: "test: sealed check" type: REVERSE
    commit id: "feat: sealed check"
    commit id: "test: decay in Poisson" type: REVERSE
    commit id: "feat: decay in Poisson"
    commit id: "test: Dixon–Coles" type: REVERSE
    commit id: "feat: Dixon–Coles"
    commit id: "feat: tuned half-life" type: HIGHLIGHT
    checkout master
    merge feature/phase-6-dixon-coles id: "PR #3"
```

In the history, ✕ marks a *red* commit (a test that fails on purpose,
specifying what comes next) and ■ a tuning decision. Every green commit
passes the full suite of checks: `pytest`, `ruff check`, `ruff format` and
`mypy --strict`. Since phase 18 GitHub repeats them on every pull request, on
Linux and Windows (*continuous integration*).

## Roadmap

The work is split into small phases, tackled one at a time. Each phase ends
with its tests, its documentation and, for every new model, a walk-forward
evaluation against the bookmakers on the test seasons (2015-16 onwards).

The tables follow the order of the work, not that of the numbers. Phases 12 to
15 were moved ahead of phases 9 to 11, so that the forecasts of the season in
progress could be written down before its matches are played. The numbers
stayed the same, because branches, pull requests and documents use them.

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
| 5. Poisson goals model | Attack and defence strength for every team, goals as Poisson counts: a model that forecasts scores, not only results | ✅ Done |
| 6. Dixon–Coles | The standard refinement of the Poisson model: correction for low scores (0-0, 1-0, 1-1), which should fix its shortage of draws, and the time-decay weights of phase 4 applied to the attack and defence strengths, tuned on the tuning seasons | ✅ Done |
| 7. Information expansion | Every source of information that can be found and lawfully used, in five sub-phases (below); nothing passed the selection rule | ✅ Done |
| 8. Expected goals | Ratings fitted on xG as well as goals, and the best mix of the two, falling back on shots on target where xG is missing ([docs/xg.md](docs/xg.md)) | ✅ Done |
| Model review | Every score recomputed independently, new ideas tried on four other leagues, two new models and a fairer benchmark ([docs/review.md](docs/review.md)) | ✅ Done |
| Player information | What line-ups, absences and market values are worth, and a free source for the current season ([docs/players.md](docs/players.md)) | ✅ Done |

**The season in progress**

| Phase | Content | Status |
|---|---|---|
| 12. Fixtures | The full fixture list of the current season, validated, and the forecasts of the next round with `seriea predict` ([docs/fixtures.md](docs/fixtures.md)) | ✅ Done |
| 13. Monte Carlo simulation | Simulate the remaining matches thousands of times, with Serie A tie-break rules: title, top four and relegation chances ([docs/simulation.md](docs/simulation.md)) | ✅ Done |
| 14. Simulation backtest | Were past simulations right? Yes: half the error of the table alone, and probabilities that happen as often as they say | ✅ Done |
| 15. Command line | `seriea predict` and `seriea simulate` | ✅ Done, with phases 12 and 13 |

**Combining what we know**

| Phase | Content | Status |
|---|---|---|
| 9. Feature table | Pre-match features for every match (ratings, form, rest days, rolling xG and shots, model outputs, and everything phase 7 brings), each checked for look-ahead: 52 numbers a match, for past and coming matches alike ([docs/features.md](docs/features.md)) | ✅ Done |
| 10. Machine learning | Regularised logistic regression and gradient boosting on the feature table, as corrections of the past-odds model, with the rules written in advance. Chosen on five leagues, the correction gained 0.00009 ± 0.00005 on six new ones: too little to pass, so it is not used and recent Serie A was not touched ([docs/learning.md](docs/learning.md)) | ✅ Done, negative result |
| 11. Ensembles and calibration | Past-odds with its draws put right, and two-speed mixed with Elo. Chosen on ten leagues, confirmed on five second divisions never used before, then better on Serie A: log loss −0.00123 ± 0.00047 and −0.00340 ± 0.00101. Mixing other models into past-odds does not help ([docs/ensembles.md](docs/ensembles.md)) | ✅ Done |

**Interfaces**

| Phase | Content | Status |
|---|---|---|
| 16. Notebooks | Guided analyses: [the data](notebooks/01_data.ipynb), [the models](notebooks/02_models.ipynb), [the evaluation](notebooks/03_evaluation.ipynb), [the simulation](notebooks/04_simulation.ipynb), on a module of tested charts | ✅ Done |
| 17. Web app | Four Streamlit pages with the forecasts, the season odds and the ratings, for this computer only ([docs/web.md](docs/web.md)) | ✅ Done |
| 18. Finishing touches | Automatic checks on every change, on Linux and Windows ([docs/development.md](docs/development.md#automatic-checks)); a review of the documents, whose links and commands are now tested; the sealed final check, with its plan written before the first match and its models frozen ([docs/final-check.md](docs/final-check.md)) | ✅ Built; the check opens at the end of May 2027 |

### Phase 7: information expansion

The bookmakers' edge is mostly information: line-ups, injuries, rotation,
European fatigue, the market's reaction to late news. Phase 7 goes after all
of it, one kind of information per sub-phase, each with its own branch and
pull request:

| Sub-phase | Content |
|---|---|
| 7.1 Source survey ✅ | Done: [docs/sources.md](docs/sources.md). Every candidate source (European and cup matches, line-ups, injuries and suspensions, player statistics, market values, coaches, betting markets, weather...), with its history, what was known before kick-off, its licence and its cost, written up in a decision document. Paid sources are listed with their price, for the owner to decide |
| 7.2 Context ✅ | Done: [docs/context.md](docs/context.md). Rest days, the standings situation, the away side's travel (stadiums from Wikidata) and the weather (Open-Meteo), as covariates of the goals models, judged by a fixed rule: none of them helps enough to be kept. Coaches were left out after measuring Wikidata's coverage (35% in the tuning seasons) |
| 7.3 European and cup matches ✅ | Done: [docs/cups.md](docs/cups.md). Every match of Serie A clubs in the European cups, the Coppa Italia and the Supercoppa since 1995-96 (4,245, fixtures to come included), read from Wikipedia's match boxes after openfootball and football-data.org's free tier proved too incomplete, and checked against both. Rest across all competitions and the days to the next cup match vary far more than rest in Serie A alone, and show the expected effect (about 5% fewer goals for a tired side), but too small to pass the selection rule |
| 7.4 Market information ✅ | Done: [docs/market.md](docs/market.md). The market's expected goals, from the result and over/under odds (a probability for every score, at a cost of 0.0001 of RPS); a *model + market* track, reported apart, where every share of our model makes the market worse; and the value of the late news: closing odds beat those of two or three days before by only 0.0005 to 0.0008, a seventh of the gap |
| 7.5 Players ✅ | Done: [docs/squads.md](docs/squads.md). No free source has line-ups, minutes or injuries with history; Italian Wikipedia's article on each club's season has every league scorer and the summer transfers since 2004-05 (checked: the scorers add up to the goals in our table). From them, the goals each club let go and signed in the summer, used once the window closes: they do not improve the forecasts, not even in the first weeks of the season |

**Try everything, keep what demonstrably helps.** Every source is a
candidate, but a candidate becomes part of the model only if it improves the
forecasts on the tuning seasons by more than chance would (a "gain" smaller
than the standard error is noise, and noise in the inputs makes forecasts
worse on new matches); it is then checked once on the test seasons. Every
new column gets a look-ahead test, and sources are only used within their
terms of use: no scraping where a site forbids it.

### What the results so far have changed

The first five phases were planned before any model had been tested. Their
results led to four adjustments:

- **Dixon–Coles has a precise target.** The Poisson model gives draws 23.6%
  against 25.3% observed, the flaw the Dixon–Coles correction exists for;
  phase 6 also gives the Poisson strengths the time-decay weights that helped
  Elo in phase 4. *Done: draws now 24.8%, and the decay made it the best
  model so far.*
- **The xG gap is planned for, not discovered.** Match xG exists for 2015-16
  to 2024-25 and from 2026-27, but only 130 of the 380 matches of 2025-26
  have it. Phase 8 must fall back on goals where xG is missing. *Done, with
  shots on target as a better fallback. They also solved a second problem:
  the tuning seasons have no xG at all, so the mix was chosen on shots.*
- **A sealed final check.** Every model is evaluated once on the test
  seasons, but as more models are compared on the same matches, the best of
  them is slightly flattered by luck. So the matches played **from January
  2027 onwards** are kept out of every analysis: the final model is frozen
  first, then judged on them, once. No choice can have been influenced by
  matches that had not been played yet. A promise is not enough, so the code
  enforces it: since phase 6, every evaluation and tuning command leaves
  those matches out by itself. *The questions it will ask were written on 1
  January 2027, the day before the first of those matches
  ([docs/final-check.md](docs/final-check.md)).*
- **A realistic target.** The bookmakers are 0.006 of RPS ahead, in every
  season. Beating them is not a credible goal; closing a good part of the gap
  with well-calibrated probabilities, which is what the season simulation
  needs, is. *Later: the past-odds model brought the gap down to 0.0015.*
- **A ceiling for the player data.** Phase 7.4 measured what the news of the
  last days before a match is worth: the closing odds beat those of two or
  three days before by 0.0005 to 0.0008 of RPS. Line-ups and injuries can
  close at most that part of the gap; the rest of the market's edge is a
  better reading of the teams, there days before. *Phase 7.5 found no free
  line-ups to try, and the summer transfers, the only player information
  free for every season, did not help. Later a free source of line-ups was
  found: read in the squads announced an hour before kick-off, the missing
  regulars improve every forecast, the closing odds included
  ([docs/players.md](docs/players.md)).*

## Project layout

```
src/seriea/
├── cli.py            the `seriea` command
├── charts.py         the charts of the notebooks
├── labels.py         where to write names on a map so that none covers another
├── config.py         where data is stored
├── seasons.py        the Season type ("2025-26")
├── teams.py          canonical team names
├── forecasts.py      the shape of a forecast: home/draw/away probabilities
├── record.py         the forecasts made, written down before the matches
├── tables.py         forecasts and simulated seasons as people read them
├── upcoming.py       the next round and its forecasts
├── recency.py        time-decay weights: recent matches count more
├── data/
│   ├── http.py           the only way the project talks to the internet
│   ├── storage.py        atomic file writes
│   ├── football_data.py  football-data.co.uk: download and parsing
│   ├── wayback.py        reading archived pages from the Internet Archive
│   ├── understat.py      historical xG from archived Understat pages
│   ├── validation.py     sanity checks on the match table
│   ├── pipeline.py       update_matches() / load_matches()
│   ├── weather.py        the weather at each match, from Open-Meteo
│   ├── wikipedia.py      reading match boxes out of Wikipedia's articles
│   ├── cups.py           the clubs' matches in the European cups and the Coppa Italia
│   ├── squads.py         who each club let go and signed in the summer, and their goals
│   ├── fixtures.py       the matches still to be played, and their odds
│   ├── highlightly.py    the line-ups of the current season, with the user's own key
│   ├── lineups.py        the table of line-ups and minutes
│   └── summary.py        overviews for the CLI and notebooks
├── context/          circumstances of a match, as covariates for the goals models
│   ├── schedule.py       rest days
│   ├── fixtures.py       rest across all competitions, days to the next cup match
│   ├── squad.py          the goals each side lost and signed in the summer
│   ├── absences.py       the regulars missing from each side's last squad
│   ├── standings.py      what each side still has to play for
│   ├── travel.py         stadium coordinates and the away side's travel
│   └── weather.py        rain, heat and wind
├── features/         everything known about a match, in one row
│   ├── history.py        form, chances, unexpected results, venue
│   └── table.py          the groups of features, the look-ahead check, saving
├── ratings/
│   └── elo.py            Elo ratings computed from the results
├── simulation/
│   ├── rules.py          the final table, with Serie A's tie-breaks
│   ├── season.py         thousands of possible endings of the season
│   └── backtest.py       were past simulations right?
├── web/              the web app
│   ├── server.py         starting it, for this computer only
│   ├── app.py            the menu
│   ├── pages.py          what each page shows
│   ├── blocks.py         the pieces of the pages: fixture list, tables, map
│   ├── badges.py         the emblems of the clubs
│   └── data.py           the slow results, computed once
├── evaluation/
│   ├── metrics.py        log loss, RPS, Brier score, calibration tables
│   ├── backtest.py       walk-forward backtest and the Model interface
│   ├── report.py         models side by side, on the same matches
│   ├── holdout.py        the seal: matches from January 2027 are left out
│   ├── final_check.py    the one time they are looked at, when the season is over
│   ├── selection.py      which context features the model keeps, by a fixed rule
│   └── tuning.py         grid searches for every model's settings, on past seasons
└── models/
    ├── baselines.py      1/3 each; historical frequencies
    ├── bookmakers.py     probabilities implied by the betting odds
    ├── ordered_logit.py  from one strength gap to three probabilities
    ├── elo.py            the Elo model
    ├── scores.py         from expected goals to scores, results and over/under
    ├── poisson.py        the Poisson goals model: attack and defence strengths
    ├── dixon_coles.py    Poisson plus the correction for low scores
    ├── expected_goals.py Dixon–Coles with strengths fitted on goals and chances
    ├── two_speed.py      long-run strengths corrected by recent form
    ├── past_odds.py      strengths learned from the odds of earlier matches
    ├── absences.py       corrects a forecast for the regulars missing last time
    ├── calibration.py    puts the draws right; mixes two-speed with Elo
    └── market.py         the market's expected goals; the model + market track
notebooks/            four guided analyses, saved with their results
tests/                offline unit tests (+ opt-in network and notebook tests)
docs/
├── data.md           sources, table schema, coverage, validation
├── ratings.md        how the Elo ratings work and how their settings were chosen
├── goals.md          the goals models (Poisson, Dixon–Coles), settings and results
├── sources.md        every candidate data source: coverage, terms, cost, verdict
├── fixtures.md       the fixture list, and the forecasts of the next round
├── simulation.md     simulating the season, and how it did on past ones
├── web.md            the web app
├── xg.md             the expected goals model: method, settings and results
├── review.md         the model review: scores recomputed, two-speed and past-odds models
├── players.md        who is missing: the first information that adds to the odds
├── context.md        the context features, the selection rule and its verdicts
├── cups.md           the European and cup matches, and the fatigue they bring
├── market.md         what the odds know, and whether our model adds to them
├── squads.md         the summer transfers
├── features.md       the feature table: what is in it, when it is known, how it is checked
├── learning.md       machine learning on the feature table: plan, results, why it is not used
├── ensembles.md      calibration and ensembles: plan, three tests, the two models in use
├── evaluation.md     how models are tested, and the results
├── final-check.md    the sealed final check: its plan, written in advance
└── development.md    setup, checks, workflow, dependency updates, PyCharm
.github/              the automatic checks
LICENSE               proprietary portfolio license: free to try, not to reuse
```

## Results so far

Walk-forward backtest on the 4,339 Serie A matches from 2015-16 to December
2026. Every forecast was made by a model that had seen only earlier matches.
The scores are ranked probability scores, where lower is better:

| Model | RPS |
|---|---|
| Bookmakers (average odds, margin removed) | **0.1882** |
| Past-odds, calibrated and corrected for the missing regulars (`seriea predict`) | 0.1895 |
| Past-odds, calibrated | 0.1897 |
| Past-odds model (learns from the odds of earlier matches) | 0.1898 |
| Two-speed mixed with Elo, corrected for the missing regulars | 0.1923 |
| Two-speed mixed with Elo (best on football data alone) | 0.1926 |
| Two-speed model | 0.1933 |
| Expected goals model | 0.1938 |
| Dixon–Coles goals model | 0.1941 |
| Elo model | 0.1944 |
| Poisson goals model | 0.1957 |
| Historical home/draw/away frequencies | 0.2316 |
| 1/3 each | 0.2357 |

Elo gets most of the way from the naive baselines to the bookmakers, but the
bookmakers remain clearly better in every season. Since phase 4 the Elo model
lets old matches fade (a match counts half as much every three years), which
helps it follow a striking decline of the home advantage: a small but
consistent gain, from 0.1947 to 0.1944.

The Poisson goals model of phase 5 does not beat Elo (+0.0012 ± 0.0006):
like every model with independent Poisson goals, it gives draws too little
probability, which is what Dixon–Coles corrects in phase 6. It forecasts
goals as well, but on "more than 2.5 goals" it barely beats the historical
average, while the bookmakers' over/under odds are clearly better. A negative
result, reported as such.

The Dixon–Coles model of phase 6 was the best up to then, but only level with Elo
(−0.0004 ± 0.0005). Taking its two changes one at a time is instructive: the
time-decay weights bring almost all of the gain over Poisson, while the
correction for low scores fixes the share of draws (from 23.6% to 24.8%,
against 25.3% observed) without moving the RPS.

Phase 7.2 tried the circumstances of each match (rest, standings, travel,
weather) as covariates of the Dixon–Coles model, and phase 7.3 the fatigue
of the European and cup matches: none improved the forecasts by the margin
the selection rule requires, so none is used. Phase 7.4 turned to the
market itself: combined with the bookmakers' odds, every share of our model
makes them worse, and the news of the last days before kick-off (line-ups,
injuries) is worth only a seventh of the gap, so the market's edge is there
days before. Phase 7.5 measured the summer transfer market (the goals each
club let go and signed, from Italian Wikipedia): no gain either.

The expected goals model of phase 8 was the best up to then. Its strengths learn
from the chances created as well as from the goals: xG where it exists, shots
on target elsewhere, with a share of 20% (a second search on the real xG hints
at more, but not clearly enough to change it). The gain over Dixon–Coles is small
but holds on the test seasons (−0.00029 ± 0.00015), and closes about 5% of the
gap to the bookmakers.

After phase 8 a review recomputed every score with a second implementation
and tried new ideas on 34,426 matches of other leagues and older seasons,
before a single run on the test seasons. The **two-speed** model starts from
each team's long-run level and corrects it with recent form: slightly better
(−0.00043 ± 0.00032), though Serie A alone cannot prove it. The **past-odds**
model learns the teams' strengths from the bookmakers' odds of matches
already played, never from those of the match it forecasts: it closes about
70% of the gap (−0.00355 ± 0.00050 against two-speed). It borrows the
bookmakers' knowledge, so it is not a way of beating them, but it can
forecast matches that have no odds yet. The review also made the benchmark
itself stronger, from 0.1885 to 0.1881, with a better way of removing the
margin.

After the review came a search for information the odds may miss. One was found: the
share of its **regulars missing** from a side's last match. It adds a little
even to the bookmakers' early odds (0.00012 ± 0.00007, on six leagues never
used before), and corrects both of our best models.

Read in the squads published **an hour before kick-off**, the same number is
worth much more: past-odds goes from 0.1897 to 0.1887, and even the
bookmakers' **closing** odds, which already know the line-ups, improve by
0.0003 ± 0.0001. It was fixed in advance, confirmed on six other leagues and
checked for leaks. It improves the bookmakers' forecast and does not replace
it, and it is far smaller than their margin
([docs/players.md](docs/players.md)).

Phase 10 gave everything we know about a match, form, shots, stakes, rest, to
**machine learning**, and asked whether past-odds was missing anything. On five
leagues a regression found a small gain, and gradient boosting nothing more.
On six leagues never used for this, it did not hold clearly enough (0.00009 ±
0.00005, where two standard errors were asked), so it is not used. The odds of
a team's last matches already contain almost all of it
([docs/learning.md](docs/learning.md)).

Phase 11 used the same information better. Past-odds gave balanced matches
**too few draws** (28.1% against 30.6% observed): five numbers, learned on
other leagues, bring them to 29.6%. And two-speed is better **mixed with Elo**,
because the two are wrong in different ways. Both corrections were confirmed on
43,228 matches of five second divisions before touching Serie A. The best
forecast is now 0.0013 ± 0.0005 behind the bookmakers, who are still ahead
([docs/ensembles.md](docs/ensembles.md)).

The details are in [docs/review.md](docs/review.md), [docs/evaluation.md](docs/evaluation.md), [docs/goals.md](docs/goals.md),
[docs/xg.md](docs/xg.md), [docs/context.md](docs/context.md),
[docs/cups.md](docs/cups.md), [docs/market.md](docs/market.md) and [docs/squads.md](docs/squads.md).

## Data sources

- [football-data.co.uk](https://www.football-data.co.uk/): results, match
  statistics and bookmaker odds for every Serie A season since 1993-94, plus
  xG from 2026-27.
- [Understat](https://understat.com/): match xG from 2015-16 to 2024-25, and
  part of 2025-26. Understat has been offline since November 2026, so the data
  is read from copies of its pages kept by the
  [Internet Archive](https://web.archive.org/).
- [Wikidata](https://www.wikidata.org/): the coordinates of every team's home
  stadium (public domain, CC0).
- [Open-Meteo](https://open-meteo.com/): the weather at each match, from its
  historical archive. Weather data by Open-Meteo.com, licensed under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- [Wikipedia](https://en.wikipedia.org/) (English, and Italian for the oldest
  editions of the Coppa Italia): the dates and scores of the matches Serie A
  clubs played in the European cups, the Coppa Italia and the Supercoppa
  since 1995-96, read from its articles' match boxes; and, from
  [Italian Wikipedia](https://it.wikipedia.org/)'s article on each club's
  season, the league scorers and the summer transfers since 2004-05. Wikipedia's text is
  licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/);
  the project takes only facts from it.
- [football-data.org](https://www.football-data.org/): the fixture list of the
  current season. Football data provided by the Football-Data.org API.
- [Highlightly](https://highlightly.net/): the line-ups of the current season,
  with each user's own free key. Its terms do not allow passing the data on, so
  none of it is in this repository.
- [transfermarkt-datasets](https://github.com/dcaribou/transfermarkt-datasets)
  (CC0): past line-ups, for research only.

The full survey of the sources considered, used or not, is in
[docs/sources.md](docs/sources.md).

Elo ratings are computed by the project itself. The plan was to use
[ClubElo](http://clubelo.com/), but its free API closed in September 2026.
Many thanks to the people who keep these resources free.

The typeface of the web app is [Archivo](https://github.com/Omnibus-Type/Archivo),
by Omnibus-Type, under the SIL Open Font License
([text](src/seriea/web/static/OFL.txt)). The figures on the emblems of the clubs
are by Lorc, Delapouite, Zajkonur and Skoll, from
[game-icons.net](https://game-icons.net/), under
[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), recoloured. The
emblems are not the official crests, which belong to the clubs.

## Disclaimer

This is an educational and research project. Football is noisy and the
bookmakers' odds are very hard to beat: nothing here is betting advice.

## License

Copyright (c) 2026 Diego Guerini. **All rights reserved.**

This is a **proprietary portfolio project**, not open source. It is public so
that its work can be seen and judged.

- **You may** read the code and the documentation, and download and run the
  software, unmodified and on your own computer, to **try it out and
  evaluate it**: for example, to see how it works or to assess the author's
  work.
- **You may not** copy any part of it into other work, modify it, build on
  it, redistribute or publish it, or use it for any commercial purpose,
  without the author's written permission.

See [LICENSE](LICENSE) for the full terms. The third-party libraries the
project depends on keep their own licenses, and the downloaded data keeps the
terms of the sites it comes from.
