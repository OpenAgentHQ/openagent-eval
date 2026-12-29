"""Exceptions for the MCP server."""

from openagent_eval.exceptions.base import OpenAgentEvalError


class MCPError(OpenAgentEvalError):
    """Base exception for the MCP server."""


class MCPRequestError(MCPError):
    """Raised when a tool can't do what was asked, with a message for the client."""


class RunRefusedError(MCPError):
    """Raised when the server's limits don't allow an evaluation."""
