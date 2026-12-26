"""Starting the web app, for this computer only.

Streamlit is made to share pages with colleagues, and its usual settings show
it: it answers to any device on the same network, sends statistics on its use
to its makers and, the first time, asks for an email address. If it finds a
coding assistant on the computer, it also offers to install files for it, with
a button on the page. Here none of this is wanted. The app is for whoever runs
it, and part of what it shows comes from sources that do not allow passing
their data on. So :func:`run` gives its own settings on the command line, where
they win over any configuration file.
"""

from __future__ import annotations

from pathlib import Path

APP = Path(__file__).with_name("app.py")
"""The program Streamlit runs."""

DEFAULT_PORT = 8501
"""The usual port of Streamlit: the address is then http://127.0.0.1:8501."""

SETTINGS: tuple[str, ...] = (
    "--server.address=127.0.0.1",  # only this computer can open it
    "--browser.gatherUsageStats=false",
    "--server.showEmailPrompt=false",
    "--logger.hideWelcomeMessage=true",  # and with it the offer to install files
    "--server.fileWatcherType=none",  # the code does not change while it runs
    "--client.toolbarMode=minimal",  # no button to publish it online
    "--server.enableStaticServing=true",  # the font, from this very project
    # The controls of Streamlit in the same clothes as the rest (style.css).
    "--theme.base=light",
    "--theme.font=Archivo",
    "--theme.primaryColor=#1759b8",
    "--theme.secondaryBackgroundColor=#f3f6fa",
    "--theme.textColor=#12203a",
    "--theme.borderColor=#d5deea",
    "--theme.baseRadius=6px",
)
"""The settings that do not depend on the user."""


class WebAppError(RuntimeError):
    """The web app cannot start."""


def run(port: int = DEFAULT_PORT) -> None:
    """Start the web app and serve it until the user stops it with Ctrl+C.

    Args:
        port: The port to listen on.

    Raises:
        WebAppError: If Streamlit is not installed.
    """
    try:
        _streamlit(["run", str(APP), f"--server.port={port}", *SETTINGS])
    except ModuleNotFoundError as error:
        if error.name != "streamlit":
            raise
        raise WebAppError(
            "The web app needs Streamlit, which is not installed: "
            "pip install --require-hashes -r requirements-dev.txt"
        ) from error


def _streamlit(options: list[str]) -> None:
    """Hand over to Streamlit's own command line. Tests put a fake in its place."""
    from streamlit.web.cli import main

    main(options, standalone_mode=False)
