"""Log output for the ``oaeval`` command."""

from __future__ import annotations

import sys

from loguru import logger


def _write(message: str) -> None:
    # Look up stderr on every message, because callers may replace it.
    sys.stderr.write(message)


def configure_logging(*, verbose: bool) -> None:
    """Send warnings to stderr, or debug messages too when ``verbose``.

    Replaces every Loguru handler in the process, so only the CLI may call
    this. Importing the SDK leaves the user's logging alone.
    """
    level = "DEBUG" if verbose else "WARNING"
    logger.remove()
    logger.add(_write, level=level)
