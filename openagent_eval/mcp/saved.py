"""Check saved report files before their content is sent to a client."""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel, ValidationError

from openagent_eval.exceptions.mcp import MCPRequestError


class _Summary(BaseModel):
    total_items: int | None = None
    metrics_summary: dict[str, Any] | None = None
    skipped_metrics: dict[str, int] | None = None
    metric_errors: dict[str, int] | None = None
    lower_is_better_metrics: list[str] | None = None
    retrieval_failures: int | None = None


class _LLM(BaseModel):
    provider: str | None = None
    model: str | None = None


class _Config(BaseModel):
    llm: _LLM | None = None
    metrics: dict[str, list[str] | None] | None = None


class _Item(BaseModel):
    contexts: list[Any] | None = None
    metrics: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None


class _Report(BaseModel):
    """The parts of a saved report that the tools rely on."""

    config: _Config | None = None
    configuration: _Config | None = None
    summary: _Summary | None = None
    metadata: dict[str, Any] | None = None
    results: list[Any] | None = None
    errors: list[Any] | None = None


def clean(report: dict[str, Any]) -> dict[str, Any]:
    """Return a report whose shape is known and that can be sent as JSON.

    Raises:
        MCPRequestError: If a part the tools rely on has the wrong type.
    """
    cleaned: dict[str, Any] = _sendable(report)
    try:
        _Report.model_validate(cleaned)
        for item in cleaned.get("results") or []:
            if isinstance(item, dict):
                _Item.model_validate(item)
    except ValidationError as e:
        first = e.errors()[0]
        where = ".".join(str(part) for part in first["loc"])
        raise MCPRequestError(
            f"This file isn't a readable evaluation report ({where}: {first['msg']})"
        ) from e
    return cleaned


def sendable_text(text: str) -> str:
    """Replace characters that UTF-8 can't encode, such as half an emoji."""
    return text.encode("utf-8", "replace").decode("utf-8")


def _sendable(value: Any) -> Any:
    if isinstance(value, str):
        return sendable_text(value)
    if isinstance(value, dict):
        return {_sendable(key): _sendable(entry) for key, entry in value.items()}
    if isinstance(value, list):
        return [_sendable(entry) for entry in value]
    if isinstance(value, (int, float)) and not _is_finite(value):
        return None
    return value


def _is_finite(number: float) -> bool:
    try:
        return math.isfinite(number)
    except OverflowError:  # an integer too large for a float
        return False
