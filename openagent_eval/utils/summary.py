"""Helpers for reading an evaluation run's summary."""

from __future__ import annotations

from typing import Any


def describe_measurement_failures(summary: dict[str, Any]) -> list[str]:
    """Describe scores in ``summary`` that weren't really measured.

    Covers failed retrievals, whose items were answered from dataset context,
    and metrics that raised, which count as the worst score.
    """
    messages: list[str] = []
    if count := summary.get("retrieval_failures", 0):
        messages.append(
            f"Retrieval failed for {count} item(s): {summary.get('retrieval_error')}"
        )
    for name, count in sorted((summary.get("metric_errors") or {}).items()):
        items = "item" if count == 1 else "items"
        messages.append(f"{name} failed on {count} {items}, counted as the worst score")
    return messages
