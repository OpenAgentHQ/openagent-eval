"""Dollar-cost estimation metric backed by ``openagent_eval.providers.pricing``."""

from __future__ import annotations

import functools
import logging
from typing import Any

from openagent_eval.metrics.base import BaseMetric, MetricResult
from openagent_eval.providers.pricing import estimate_cost_usd, get_model_pricing

logger = logging.getLogger(__name__)


@functools.cache
def _warn_unpriced(provider: str, model: str) -> None:
    """Log once per provider/model that its cost could not be scored."""
    logger.warning(
        "No price on file for %s/%s; cost_estimate does not score its items. "
        "Add the model to MODEL_PRICING in openagent_eval/providers/pricing.py.",
        provider or "unknown",
        model or "unknown",
    )


class CostEstimateMetric(BaseMetric):
    """Estimates LLM dollar cost using the maintained per-model pricing table.

    Produces a normalized score in ``[0.0, 1.0]`` against ``max_cost_usd``
    (``1.0`` at ``$0``, decaying linearly to ``0.0`` at ``max_cost_usd``) while
    recording exact ``estimated_cost_usd`` and per-1K rate metadata.

    An item whose cost is unknown is not scored (``metadata["skipped"]``), so
    it is left out of the run average and of threshold gates instead of
    counting as a free, perfect result. The cost is unknown when the model has
    no price on file, or when a paid model reported no token usage.
    """

    name = "cost_estimate"
    description = (
        "Estimates dollar cost from token usage and per-model provider pricing"
    )

    def __init__(self, max_cost_usd: float = 0.10) -> None:
        """Initialize the cost-estimate metric.

        Args:
            max_cost_usd: Cost ceiling (in USD) at which the normalized score
                reaches ``0.0``. Must be strictly positive.
        """
        if max_cost_usd <= 0:
            raise ValueError(f"max_cost_usd must be positive, got {max_cost_usd}")
        self.max_cost_usd = max_cost_usd

    def evaluate(
        self,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        provider: str = "",
        model: str = "",
        **kwargs: Any,
    ) -> MetricResult:
        """Compute estimated dollar cost and normalized efficiency score.

        A cached answer (``cached=True``) cost nothing and scores 1.0.
        """
        cached = kwargs.get("cached") is True
        safe_prompt = max(0, int(prompt_tokens or 0))
        safe_completion = max(0, int(completion_tokens or 0))
        total_tokens = safe_prompt + safe_completion

        pricing = get_model_pricing(provider, model)
        base_metadata: dict[str, Any] = {
            "prompt_tokens": safe_prompt,
            "completion_tokens": safe_completion,
            "total_tokens": total_tokens,
            "provider": provider,
            "model": model,
            "pricing_found": pricing is not None,
            "prompt_per_1k_usd": pricing.prompt_per_1k if pricing else None,
            "completion_per_1k_usd": pricing.completion_per_1k if pricing else None,
        }

        if cached:
            return MetricResult(
                score=1.0,
                reason="$0.000000 (cached answer)",
                metadata={**base_metadata, "estimated_cost_usd": 0.0, "cached": True},
            )

        if pricing is None:
            _warn_unpriced(str(provider or ""), str(model or ""))
            return MetricResult(
                score=0.0,
                reason=(
                    "Not scored: no price on file for "
                    f"{provider or 'unknown'}/{model or 'unknown'}"
                ),
                metadata={
                    **base_metadata,
                    "estimated_cost_usd": None,
                    "skipped": True,
                },
            )

        is_free = pricing.prompt_per_1k == 0 and pricing.completion_per_1k == 0
        if not is_free and total_tokens == 0:
            return MetricResult(
                score=0.0,
                reason=(
                    f"Not scored: {provider or 'unknown'}/{model or 'unknown'} "
                    "reported no token usage"
                ),
                metadata={
                    **base_metadata,
                    "estimated_cost_usd": None,
                    "skipped": True,
                },
            )

        cost_usd = estimate_cost_usd(
            safe_prompt,
            safe_completion,
            provider=provider,
            model=model,
        )
        score = max(0.0, min(1.0, 1.0 - (cost_usd / self.max_cost_usd)))

        return MetricResult(
            score=score,
            reason=(
                f"${cost_usd:.6f} "
                f"({safe_prompt} prompt + {safe_completion} completion tokens)"
            ),
            metadata={**base_metadata, "estimated_cost_usd": cost_usd},
        )
