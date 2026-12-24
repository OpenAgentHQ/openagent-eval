"""Which metrics count a lower score as better."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Collection

# Reports saved before 1.1.0 don't record the direction of their metrics.
_LEGACY_LOWER_IS_BETTER = frozenset({"hallucination"})


def lower_is_better_metrics(summary: dict[str, Any]) -> frozenset[str]:
    """Return the metrics in a run summary for which 0.0 is the best score."""
    recorded = summary.get("lower_is_better_metrics")
    return _LEGACY_LOWER_IS_BETTER if recorded is None else frozenset(recorded)


def quality(name: str, score: float, lower_is_better: Collection[str]) -> float:
    """Return ``score`` on a scale where 1.0 is always best."""
    return 1.0 - score if name in lower_is_better else score


def worst_score(name: str, lower_is_better: Collection[str]) -> float:
    """Return the score that counts as the worst result for a metric."""
    return 1.0 if name in lower_is_better else 0.0


def average_quality(
    scores: dict[str, float], lower_is_better: Collection[str]
) -> float | None:
    """Return the mean quality of ``scores``, or None if there are none."""
    if not scores:
        return None
    total = sum(quality(name, s, lower_is_better) for name, s in scores.items())
    return total / len(scores)
