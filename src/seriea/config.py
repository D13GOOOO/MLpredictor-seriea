"""Where the project keeps its files on disk.

The project stores two kinds of data, each in its own folder:

* ``data/raw/`` holds files exactly as they were downloaded, one subfolder per
  source. Keeping the originals untouched means we can always rebuild
  everything from them, and compare them with what we produced.
* ``data/processed/`` holds the clean, validated tables built from the raw
  files, which the rest of the project reads.

The whole ``data/`` folder is excluded from git (see ``.gitignore``): it can be
recreated at any moment with ``seriea update``.

By default ``data/`` sits at the root of the project. To keep it somewhere else,
for example on another disk, set the ``SERIEA_DATA_DIR`` environment variable to
the folder you want before running anything.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
"""The project's root folder.

This file is ``<root>/src/seriea/config.py``: going up three levels from it
(``seriea``, then ``src``, then the root) gives the root folder, wherever the
project has been copied.
"""

DATA_DIR = Path(os.environ.get("SERIEA_DATA_DIR", PROJECT_ROOT / "data"))
"""Root folder for all downloaded and generated data."""


def raw_dir(data_dir: Path = DATA_DIR) -> Path:
    """Return the folder of the files as downloaded (``<data_dir>/raw``).

    Functions take the data folder as a parameter instead of always using
    ``DATA_DIR``, so that tests can work in a temporary folder and never touch
    the real data.
    """
    return data_dir / "raw"


def processed_dir(data_dir: Path = DATA_DIR) -> Path:
    """Return the folder of the clean, validated tables (``<data_dir>/processed``)."""
    return data_dir / "processed"
