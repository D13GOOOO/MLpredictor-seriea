"""The feature table: everything known about a match before it is played, in one row.

The models so far each look at one kind of information: past scores, past
odds, who is missing. A *machine learning* model (phase 10) works the other
way round: it is given many numbers about each match, the **features**, and
finds out by itself which ones matter. This package prepares those numbers.

* :mod:`seriea.features.history` measures what each side did lately: form,
  chances created and conceded, results the bookmakers did not expect;
* :mod:`seriea.features.table` puts them together with what the rest of the
  project already knows (ratings, circumstances, line-ups, the forecasts of
  the best models), says when each number is known, checks that none of them
  looks ahead, and saves the table.

The whole list, with the reasons behind each choice, is in
``docs/features.md``.
"""
