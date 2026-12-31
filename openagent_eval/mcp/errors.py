"""Turn an exception into the text a client sees."""

import re

from openagent_eval.exceptions import DatasetValidationError, OpenAgentEvalError
from openagent_eval.mcp.saved import sendable_text

# How many invalid dataset items to name, and how much of each message to show
MAX_ITEM_ERRORS = 3
MAX_ITEM_ERROR_CHARS = 200

# The end of a Pydantic error line: [type=..., input_value=..., input_type=...]
_INPUT_VALUE = re.compile(r", input_value=.*")


def describe_error(error: Exception) -> str:
    """Give an error's message, with the first invalid items of a dataset."""
    if not isinstance(error, OpenAgentEvalError):
        return str(error)
    if not isinstance(error, DatasetValidationError) or not error.validation_errors:
        return error.message
    shown = [_shorten(text) for text in error.validation_errors[:MAX_ITEM_ERRORS]]
    if hidden := len(error.validation_errors) - len(shown):
        shown.append(f"and {hidden} more")
    return sendable_text(f"{error.message}: {'; '.join(shown)}")


def _shorten(text: str) -> str:
    # Pydantic spreads one error over several lines and adds a link to its docs.
    # It also quotes the rejected value, which may be private.
    lines = [
        _INPUT_VALUE.sub("]", line.strip())
        for line in text.splitlines()
        if not line.strip().startswith("For further information")
    ]
    short = " ".join(line for line in lines if line)
    if len(short) <= MAX_ITEM_ERROR_CHARS:
        return short
    return short[:MAX_ITEM_ERROR_CHARS] + "…"
