"""Serie A Predictor: match predictions and season simulations from open data.

The package is organised in layers, each building on the previous one:

* ``seriea.data``: downloads, cleans and validates match data (ready);
* models, evaluation and season simulation will follow (see the roadmap in
  ``README.md``).

Shared building blocks live at the top level: ``seasons`` (the ``Season``
type), ``teams`` (canonical team names), ``config`` (where files are stored)
and ``cli`` (the ``seriea`` terminal command).
"""

__version__ = "0.2.0"
"""The project's version, shown by ``seriea --version`` and sent in the HTTP User-Agent."""
