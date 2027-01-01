"""Exit codes of the CLI, as documented in ``docs/cli.md``."""

from __future__ import annotations

from openagent_eval.exceptions import (
    ConfigurationError,
    CorpusError,
    DatasetError,
    MetricError,
    ProviderError,
)
from openagent_eval.exceptions.cli import CommandError

GENERAL_ERROR = 1
CONFIGURATION_ERROR = 2
DATASET_ERROR = 3
PROVIDER_ERROR = 4
METRIC_ERROR = 5
CORPUS_ERROR = 6

_CATEGORIES: tuple[tuple[type[Exception], int], ...] = (
    (DatasetError, DATASET_ERROR),
    (ProviderError, PROVIDER_ERROR),
    (MetricError, METRIC_ERROR),
    (CorpusError, CORPUS_ERROR),
)


def exit_code_for(error: BaseException) -> int:
    """Return the documented exit code for *error*.

    Subclasses count as their category. An error raised from another one, such
    as the ``ConfigurationError`` that wraps a dataset error, gets the code of
    the error that caused it.

    Args:
        error: The error that ended the command.

    Returns:
        The code of the error's category, or 1 when it has none.
    """
    code = GENERAL_ERROR
    current: BaseException | None = error
    while current is not None:
        if isinstance(current, CommandError):
            return current.exit_code
        for category, category_code in _CATEGORIES:
            if isinstance(current, category):
                return category_code
        if isinstance(current, ConfigurationError):
            code = CONFIGURATION_ERROR
        current = current.__cause__
    return code
