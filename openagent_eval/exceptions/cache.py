"""Response cache exceptions."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

from openagent_eval.exceptions.base import OpenAgentEvalError


class CacheError(OpenAgentEvalError):
    """Raised when a response cache backend can't store or clear entries.

    Attributes:
        backend: Name of the cache backend, such as ``redis``.
        original_error: The exception raised by the backend client.
    """

    def __init__(
        self,
        message: str,
        backend: str | None = None,
        original_error: Exception | None = None,
        details: Mapping[str, object] | None = None,
    ) -> None:
        """Initialize the exception.

        Args:
            message: Human-readable error message.
            backend: Name of the cache backend.
            original_error: The exception raised by the backend client.
            details: Additional context about the error.
        """
        error_details = dict(details) if details is not None else {}
        if backend is not None:
            error_details["backend"] = backend
        if original_error is not None:
            error_details["original_error"] = type(original_error).__name__
        super().__init__(message=message, details=error_details)
        self.backend = backend
        self.original_error = original_error
