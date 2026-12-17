"""Measuring how good forecasts are, honestly.

* :mod:`~seriea.evaluation.metrics`: scores that compare probabilities with
  results (log loss, ranked probability score, Brier score) and calibration
  tables.
* :mod:`~seriea.evaluation.backtest`: the walk-forward backtest, which only
  ever lets a model forecast matches it has not seen, and the :class:`Model`
  interface every model follows.
* :mod:`~seriea.evaluation.report`: tables that put several models side by side.
* :mod:`~seriea.evaluation.tuning`: choosing the Elo settings on past seasons.

The method is explained in ``docs/evaluation.md``.
"""
