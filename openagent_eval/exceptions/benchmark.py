"""Community benchmark submission exceptions."""

from openagent_eval.exceptions.base import OpenAgentEvalError


class BenchmarkError(OpenAgentEvalError):
    """Base exception for community benchmark submissions."""


class BenchmarkPayloadError(BenchmarkError):
    """Raised when a report cannot be turned into a benchmark payload.

    For example, when it has fewer evaluated items than the minimum sample
    count or no allowlisted metric has enough scored items.
    """


class BenchmarkSubmissionError(BenchmarkError):
    """Raised when a confirmed submission could not be handed to the browser."""
