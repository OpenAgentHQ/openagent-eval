"""Base exception class for OpenAgent Eval."""

from collections.abc import Mapping


class OpenAgentEvalError(Exception):
    """Base exception for all OpenAgent Eval errors.

    All custom exceptions in the framework should inherit from this class.
    This enables consistent error handling and catching.
    """

    def __init__(
        self, message: str, details: Mapping[str, object] | None = None
    ) -> None:
        """Initialize the exception.

        Args:
            message: Human-readable error message.
            details: Additional context, shallow-copied for the exception.
        """
        super().__init__(message)
        self.message = message
        self.details: dict[str, object] = dict(details) if details is not None else {}

    def __str__(self) -> str:
        """Return string representation of the error."""
        if self.details:
            details_str = ", ".join(f"{k}={v}" for k, v in self.details.items())
            return f"{self.message} ({details_str})"
        return self.message

    def __repr__(self) -> str:
        """Return developer-friendly representation."""
        return f"{self.__class__.__name__}(message={self.message!r}, details={self.details!r})"
