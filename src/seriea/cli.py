"""The ``seriea`` command, used from a terminal.

Installing the project creates a ``seriea`` command (it is declared in
``pyproject.toml`` under ``[project.scripts]``). This module defines what that
command understands. It is a thin layer: it reads the options the user typed,
calls the functions that do the real work elsewhere in the package, and prints
the outcome. No data logic lives here.

Examples::

    seriea update                     # download/refresh all seasons and rebuild the table
    seriea update --from 2010-11      # only from 2010-11 onwards
    seriea update --refresh           # ignore the download cache
    seriea info                       # what is in the table, season by season
    seriea ratings                    # current Elo ratings of the teams
    seriea -v update                  # same as update, with detailed log messages

Each sub-command (``update``, ``info``, ``ratings``) is handled by a ``cmd_*`` function that
returns the program's *exit code*: 0 for success, anything else for failure,
as is customary for command-line programs.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable

import pandas as pd

from seriea import __version__
from seriea.data import load_matches, update_matches
from seriea.data.football_data import FIRST_SEASON, DataFormatError
from seriea.data.http import DownloadError
from seriea.data.summary import season_overview
from seriea.data.validation import DataValidationError
from seriea.ratings.elo import final_ratings
from seriea.seasons import Season
from seriea.teams import UnknownTeamError

log = logging.getLogger("seriea")

_EXPECTED_ERRORS = (
    DataFormatError,
    DataValidationError,
    DownloadError,
    FileNotFoundError,
    UnknownTeamError,
)
"""Errors that can happen in normal use and whose message explains them well.

For these, the command prints the message alone and exits with code 1. Any
other error is not caught: it signals a bug, and the full traceback that
Python prints is exactly what is needed to find it.
"""


def _season(text: str) -> Season:
    """Turn a season typed on the command line (e.g. ``2010-11``) into a :class:`Season`.

    ``argparse`` calls this for the ``--from`` and ``--to`` options. Raising
    ``ArgumentTypeError`` makes it print a clean usage error instead of a
    traceback.
    """
    try:
        return Season.parse(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def cmd_update(args: argparse.Namespace) -> int:
    """``seriea update``: download what is needed and rebuild the match table."""
    matches = update_matches(args.first, args.last, refresh=args.refresh)
    seasons = matches["season"].nunique()
    print(f"OK: {len(matches)} matches across {seasons} seasons.")
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    """``seriea info``: print an overview of the match table, one line per season."""
    matches = load_matches()
    first, last = matches["date"].min(), matches["date"].max()
    print(f"{len(matches)} matches, {first:%Y-%m-%d} to {last:%Y-%m-%d}\n")
    # By default pandas abbreviates wide or long tables with "..."; here we want
    # to see every row and column, so we lift those limits for this print only.
    with pd.option_context(
        "display.max_rows", None, "display.max_columns", None, "display.width", 200
    ):
        print(season_overview(matches))
    return 0


def cmd_ratings(args: argparse.Namespace) -> int:
    """``seriea ratings``: print the current Elo ranking of the teams in the latest season."""
    matches = load_matches()
    table = final_ratings(matches)
    latest = matches.iloc[-1]
    print(f"Elo ratings after {latest['date']:%Y-%m-%d} ({latest['season']}):\n")
    print(table.round(0).astype({"elo": int}).to_string())
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Describe the options and sub-commands the ``seriea`` command accepts.

    ``argparse`` (part of Python's standard library) uses this description to
    read what the user typed, to reject invalid input and to generate the
    ``--help`` text. Each sub-command records the function that handles it in
    the ``handler`` attribute, which :func:`main` then calls.
    """
    parser = argparse.ArgumentParser(prog="seriea", description="Serie A predictor.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="show debug messages")
    commands = parser.add_subparsers(dest="command", required=True)

    update = commands.add_parser("update", help="download data and rebuild the match table")
    update.add_argument(
        "--from",
        dest="first",
        type=_season,
        default=FIRST_SEASON,
        help=f"first season, e.g. 2010-11 (default: {FIRST_SEASON})",
    )
    update.add_argument(
        "--to",
        dest="last",
        type=_season,
        default=None,
        help="last season (default: the current one)",
    )
    update.add_argument("--refresh", action="store_true", help="download again even if cached")
    update.set_defaults(handler=cmd_update)

    info = commands.add_parser("info", help="summarize the match table")
    info.set_defaults(handler=cmd_info)

    ratings = commands.add_parser("ratings", help="show the current Elo ratings")
    ratings.set_defaults(handler=cmd_ratings)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the ``seriea`` command and return its exit code.

    Args:
        argv: The command-line arguments, without the program name. Leave it
            empty to read the ones the user actually typed; tests pass a list
            such as ``["info"]`` instead.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    # A check that involves two options together, which argparse cannot express
    # on its own. parser.error prints the message and exits with code 2.
    if args.command == "update" and args.last is not None and args.first > args.last:
        parser.error(f"--from {args.first} comes after --to {args.last}")

    # Messages from the whole package go through the standard "logging" module.
    # Here we decide how much of it is shown: everything with -v, otherwise
    # only INFO and more important messages.
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    handler: Callable[[argparse.Namespace], int] = args.handler
    try:
        return handler(args)
    except _EXPECTED_ERRORS as exc:
        log.error("%s", exc)
        return 1
