"""Forecasting models: each turns what is known before a match into
home/draw/away probabilities.

* :mod:`~seriea.models.baselines`: the yardsticks from below (1/3 each, and
  the historical frequencies of each result).
* :mod:`~seriea.models.bookmakers`: the yardstick from above, the
  probabilities implied by the betting odds.
* :mod:`~seriea.models.elo`: our first real model, built on Elo ratings.
* :mod:`~seriea.models.ordered_logit`: the statistical tool that turns a
  single strength gap into three probabilities.

Every model follows the :class:`~seriea.evaluation.backtest.Model` interface,
so it can be tested with the walk-forward backtest.
"""
