# Development

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS / Linux

pip install --require-hashes -r requirements-dev.txt
pip install --no-deps -e .
```

`--require-hashes` makes pip refuse any package whose content differs from the
one recorded in the lockfile. `-e .` installs the project in editable mode, so
changes to `src/` take effect without reinstalling.

## Everyday checks

```bash
pytest                 # offline unit tests (fast)
pytest -m network      # tests against the real websites (slower, needs internet)
pytest -m notebooks    # run the notebooks on the real data (some minutes)
ruff check .           # lint, including security rules
ruff format .          # formatting
mypy                   # static type checks (strict)
```

All of them should pass before a change is committed.

## Workflow

From phase 4 onwards the project follows a fixed routine.

**One branch per phase.** Work happens on a branch such as
`feature/phase-5-poisson`, created from `master`; when the phase is complete
(code, tests, documentation, README) it is merged back through a pull
request. `master` only ever receives finished phases. This is the
lightweight *GitHub flow*: there are no release branches, because the
project is not shipped in versions.

**Test-driven development.** Every behaviour starts as a test:

1. **Red.** Write a test for the next small piece of behaviour, run it and
   watch it fail *for the right reason* (the function does not exist yet,
   or gives the wrong answer), then commit it as `test: ...`.
2. **Green.** Write the simplest code that makes it pass, with every other
   check still passing, and commit it as `feat: ...`.
3. **Refactor.** Improve the code (clarity, speed) with the tests as a
   safety net, committed as `refactor: ...` or `perf: ...`.

The commit history therefore reads as a sequence of specifications, each
followed by its implementation. Commit messages follow the
*Conventional Commits* style: `test:`, `feat:`, `fix:`, `perf:`, `docs:`,
`chore:`.

**Empirical choices are not TDD material.** A test can say that a half-life
halves weights; it cannot say which half-life forecasts best. Those choices
follow their own protocol:

1. the selection rule is written down first (normally: the best average RPS);
2. the search runs on the tuning seasons, 2005-06 to 2014-15, only;
3. if the winner sits at the edge of the grid, the grid is widened and the
   search repeated, still on the tuning seasons;
4. the winner becomes the default, and only then is the model evaluated on
   the test seasons, 2015-16 onwards, once;
5. the matches from January 2027 onwards stay sealed throughout: the
   evaluation and tuning commands leave them out by themselves, and they
   will judge the final model once, at the end.

Looking at the test seasons before choosing would turn them into tuning
seasons, and the reported results would be flattered.

## Writing style for code

The code is meant to be read by anyone, not only by its authors, so comments
and docstrings are written in full sentences, as an explanation to a visitor:

- **Every module** opens with a docstring saying what role it plays in the
  project, how it is organised and why it works the way it does.
- **Every function and class** has a docstring that explains, in plain words,
  what it does; when useful, its arguments (`Args:`), what it returns
  (`Returns:`) and which errors it raises (`Raises:`), plus the reasoning
  behind any non-obvious choice. Technical terms are welcome, as long as they
  are explained.
- **Inline comments** go before the non-obvious steps and explain *why*, not
  *what*: the code already says what it does.
- **Tests** have a docstring stating the behaviour they protect.

## Notebooks

The four notebooks in `notebooks/` are saved **with their results**, so that
they can be read on GitHub. Open them in PyCharm, or in the browser with:

```bash
jupyter lab notebooks
```

They need the data of `seriea update`; the simulation also needs the fixture
list, and so the free key of football-data.org. After changing one, or after an
update of the data, run it again from top to bottom before committing:

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.record_timing=False notebooks/*.ipynb
```

It takes about eight minutes for all of them, one after the other. Without
`record_timing=False` the time of every cell would be saved too, and each run
would change the files even with the same results.

- **Every notebook opens and closes in the same way.** At the top, the author
  and a summary for anyone (*In short*: what it is about, how it works, what
  comes out); at the bottom, the *Sources*: the data it uses, the studies behind
  its methods, the software, the licence. The tests ask for all of them.
- **The code does the work, the text explains it.** A calculation worth
  reusing belongs in the package, with its tests. The charts are in
  `seriea.charts`.
- **Read the text again after every run.** The numbers in the tables change
  with the data, those quoted in the text do not. The first three notebooks
  leave out the matches from January 2027 onwards (`seal`), so theirs stop
  changing there; the text of the fourth quotes no number of the current season.
- **The saved files are tested** (`tests/test_notebooks.py`): cells run in
  order, no errors or warnings, no paths of the author's computer, the sealed
  matches left out.
- **Mind the licences.** A notebook is published together with what it shows:
  no line-ups from Highlightly, whose terms forbid passing them on.

## Dependencies

`pyproject.toml` lists what the project needs, with loose version bounds.
The exact versions, with hashes, live in two generated lockfiles:

- `requirements.txt`: runtime dependencies only;
- `requirements-dev.txt`: runtime + development tools + what the notebooks need
  (Jupyter and matplotlib).

After adding or changing a dependency in `pyproject.toml`, regenerate both and
reinstall:

```bash
pip-compile --generate-hashes --strip-extras -o requirements.txt pyproject.toml
pip-compile --generate-hashes --strip-extras --allow-unsafe --extra dev --extra notebooks --extra web -o requirements-dev.txt pyproject.toml
pip-sync requirements-dev.txt && pip install --no-deps -e .
pip-audit -r requirements-dev.txt --require-hashes --disable-pip   # known vulnerabilities
```

**Known and accepted, on 26 December 2026:** `pip-audit` reports
CVE-2026-137940 in `pillow` 13.0.0, which matplotlib needs. A crafted TIFF
image can crash a program that divides its pixels with `ImageMath`. The
project opens no images but the charts it has just drawn, so it is not exposed. No
fixed version exists yet: upgrade as soon as there is one
(`pip-compile --upgrade-package pillow`, with the other options above).

To upgrade everything to the latest allowed versions, add `--upgrade` to the
two `pip-compile` commands.

## Working in PyCharm

1. **Open** the project folder (`File → Open…`).
2. **Interpreter:** PyCharm usually detects `.venv` by itself. If it does not,
   click the interpreter name in the bottom-right status bar →
   `Add New Interpreter → Add Local Interpreter → Select existing`, and pick
   `.venv\Scripts\python.exe` in the project folder.
3. **Source root:** right-click `src` → `Mark Directory as → Sources Root`
   (and `tests` → `Test Sources Root`).
4. **Tests:** `Settings → Tools → Python Integrated Tools → Default test runner
   → pytest`. Then right-click `tests` → `Run 'pytest in tests'`.
5. **Run the CLI:** open the built-in terminal (`Alt+F12`); it activates
   `.venv` automatically, so `seriea info` works directly.
6. **Optional, Ruff in the editor:** search "Ruff" in `Settings` (install the
   Ruff plugin from `Plugins` if it is not there) and point it to
   `.venv\Scripts\ruff.exe`, to see lint warnings while typing.

The `.idea/` folder PyCharm creates is ignored by git.
