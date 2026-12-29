"""Log output for the ``oaeval`` command."""

from __future__ import annotations

import logging
import sys
from typing import TYPE_CHECKING

from loguru import logger

if TYPE_CHECKING:
    from collections.abc import Callable


def _write(message: str) -> None:
    # Look up stderr on every message, because callers may replace it.
    sys.stderr.write(message)


def configure_logging(*, verbose: bool) -> Callable[[], None]:
    """Send warnings to stderr, or debug messages too when ``verbose``.

    Replaces every Loguru handler in the process, so only the CLI may call
    this. Return a callback to restore the package logger on CLI exit.
    """
    level = "DEBUG" if verbose else "WARNING"
    logger.remove()
    logger.add(_write, level=level)

    package = logging.getLogger("openagent_eval")
    old_level, old_handlers, old_propagate = (
        package.level,
        package.handlers,
        package.propagate,
    )
    handler = logging.StreamHandler()
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter("%(levelname)s | %(name)s | %(message)s"))
    package.handlers = [handler]
    package.setLevel(level)
    package.propagate = False

    def restore() -> None:
        package.handlers = old_handlers
        package.propagate = old_propagate
        package.setLevel(old_level)

    return restore
