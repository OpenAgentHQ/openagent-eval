"""Exceptions for saved reports."""

from openagent_eval.exceptions.base import OpenAgentEvalError


class ReportNotFoundError(OpenAgentEvalError):
    """Raised when a saved report doesn't exist."""
