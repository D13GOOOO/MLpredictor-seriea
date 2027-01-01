"""The sealed final check: matches no analysis may look at until the very end.

**Why.** Every model is evaluated once on the test seasons (2015-16
onwards), after its settings were chosen on the tuning seasons. That keeps
each single evaluation honest. But as more and more models are compared on
the same test matches, the best of them is slightly flattered: among many
candidates, the winner is partly the one that got lucky on those particular
matches. Statisticians call this the problem of *multiple comparisons*, or
more colourfully the *garden of forking paths*.

**The remedy** is a set of matches that no decision has ever been based on:
the matches played **from 1 January 2027 onwards**. When the project
decided on this, on 19 December 2026, none of them had been played yet, so
no choice could have been influenced by them, even by accident. They stay
sealed while models are built and tuned; at the end of the season the final
models, frozen on 1 January 2027, are judged on them once, by
:mod:`seriea.evaluation.final_check`.

**How it is enforced.** A promise is easy to break by accident, for
instance by running ``seriea update`` in February and then ``seriea
evaluate``. So every command that evaluates or tunes models passes the match
table through :func:`seal` first, and says how many matches it left out.
"""

from __future__ import annotations

import pandas as pd

HOLDOUT_START = pd.Timestamp("2027-01-01")
"""The first day of the sealed matches."""


def seal(matches: pd.DataFrame, start: pd.Timestamp | None = None) -> pd.DataFrame:
    """Return only the matches played before the seal.

    Args:
        matches: The match table.
        start: The first sealed day; :data:`HOLDOUT_START` if omitted.

    Returns:
        The rows of ``matches`` dated before ``start``, unchanged and in the
        same order.
    """
    # The module constant is read at call time, not when the function is
    # defined, so that a test can move the seal to a date inside its data.
    start = HOLDOUT_START if start is None else start
    return matches[matches["date"] < start]
