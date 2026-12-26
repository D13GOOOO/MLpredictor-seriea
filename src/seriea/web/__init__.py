"""The web app: the forecasts, the season and the teams, in a browser.

``seriea web`` starts it on this computer. Like the command line it is a thin
layer: every number comes from the package. It is made of:

* :mod:`~seriea.web.server`: the command that starts it, with safe settings;
* :mod:`~seriea.web.app`: the program Streamlit runs, just the menu;
* :mod:`~seriea.web.pages`: what each page shows;
* :mod:`~seriea.web.blocks`: the pieces of the pages, as HTML;
* :mod:`~seriea.web.badges`: the emblems of the clubs;
* :mod:`~seriea.web.data`: the tables the pages need, computed once and kept.

**The app only reads.** It downloads nothing (that is ``seriea update``) and
writes nothing: the record of the forecasts belongs to ``seriea predict``. It
does not say how the forecasts of this season are doing either, because the
matches from January 2027 are sealed until the final check
(:mod:`seriea.evaluation.holdout`), and a scoreboard would be a way of peeking.

Streamlit is an optional dependency, so nothing is imported here: the command
line must work without it.
"""
