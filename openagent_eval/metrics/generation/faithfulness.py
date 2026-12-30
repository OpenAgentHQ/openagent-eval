"""Faithfulness metric.

Measures whether the generated answer is grounded in the provided contexts.
Uses Ragas faithfulness score when available, falls back to NLI-based scoring,
and finally to simple word overlap as last resort.
"""

from __future__ import annotations

import re
from typing import Any

from loguru import logger

from openagent_eval.metrics.base import BaseMetric, MetricResult
from openagent_eval.metrics.generation._claims import check_claims
from openagent_eval.metrics.generation._negation import contradicts_by_negation
from openagent_eval.metrics.generation._ragas import ragas_score


class Faithfulness(BaseMetric):
    """Measures faithfulness of answer to provided contexts.

    Faithfulness = |claims supported by context| / |total claims|

    A score of 1.0 means all claims in the answer are supported by contexts.

    Scoring priority:
    1. Ragas (if available) — most accurate
    2. NLI-based (if transformers available) — accurate claim verification
    3. Simple word overlap — fast fallback

    The NLI check has two limits. A closing line such as "Let me know if you have
    other questions!" counts as an unsupported claim, and so can a sentence that
    combines facts from two contexts.
    """

    name = "faithfulness"
    description = "Whether the answer is grounded in the provided contexts"

    def evaluate(self, **kwargs: Any) -> MetricResult:
        """Evaluate faithfulness.

        Args:
            answer: The generated answer.
            contexts: List of context strings used for generation.

        Returns:
            MetricResult with faithfulness score.
        """
        answer = kwargs.get("answer", "")
        contexts = kwargs.get("contexts", [])

        if not answer:
            return MetricResult(
                score=0.0,
                reason="No answer provided",
                metadata={"claims_total": 0, "claims_supported": 0},
            )

        if not contexts:
            return MetricResult(
                score=0.0,
                reason="No contexts provided for faithfulness check",
                metadata={"claims_total": 0, "claims_supported": 0},
            )

        # Try Ragas if available
        try:
            return self._evaluate_with_ragas(
                kwargs.get("question") or "", answer, contexts
            )
        except ImportError:
            pass
        except Exception as e:
            logger.warning(
                "Ragas faithfulness failed: {}; trying NLI", type(e).__name__
            )

        # Try NLI-based scoring if available
        try:
            return self._evaluate_with_nli(answer, contexts)
        except ImportError:
            self._warn_word_overlap()
        except Exception as e:
            logger.warning(
                "NLI faithfulness failed: {}; using word overlap", type(e).__name__
            )

        # Fallback: simple word overlap
        return self._evaluate_simple(answer, contexts)

    def _warn_word_overlap(self) -> None:
        """Warn once per metric instance that scores are only approximate."""
        if getattr(self, "_warned_word_overlap", False):
            return
        self._warned_word_overlap = True
        logger.warning(
            "faithfulness is using approximate word overlap and can miss "
            "contradictions. For claim checking: pip install 'openagent-eval[nli]'"
        )

    @property
    def _ragas_faithfulness_metric(self) -> Any:
        """Lazily import and cache the Ragas faithfulness metric (heavy import)."""
        if getattr(self, "_cached_ragas_faith", None) is None:
            from ragas.metrics import faithfulness as ragas_faithfulness

            self._cached_ragas_faith = ragas_faithfulness
        return self._cached_ragas_faith

    def _evaluate_with_ragas(
        self, question: str, answer: str, contexts: list[str]
    ) -> MetricResult:
        """Evaluate using Ragas faithfulness."""
        score = ragas_score(
            self._ragas_faithfulness_metric,
            question=question,
            answer=answer,
            contexts=contexts,
        )

        return MetricResult(
            score=score,
            reason=f"Ragas faithfulness: {score:.4f}",
            metadata={"method": "ragas"},
        )

    def _evaluate_with_nli(self, answer: str, contexts: list[str]) -> MetricResult:
        """Evaluate using NLI-based claim verification."""
        claims = check_claims(answer, contexts)
        if not claims.total:
            return MetricResult(
                score=0.0,
                reason="No claims to verify (empty or unstructured answer)",
                metadata={"method": "nli", "claims_total": 0, "claims_supported": 0},
            )
        return MetricResult(
            score=claims.supported / claims.total,
            reason=f"NLI faithfulness: {claims.supported}/{claims.total} claims supported",
            metadata={
                "method": "nli",
                "claims_total": claims.total,
                "claims_supported": claims.supported,
                "model": claims.model,
            },
        )

    def _evaluate_simple(self, answer: str, contexts: list[str]) -> MetricResult:
        """Simple word overlap fallback."""
        answer_words = set(answer.lower().split())
        context_text = " ".join(contexts).lower()
        context_words = set(context_text.split())

        if not answer_words:
            return MetricResult(
                score=0.0,
                reason="Empty answer",
                metadata={"method": "simple_overlap"},
            )

        # Digits can change the meaning while leaving most words intact.
        # A sign immediately after a digit separates numbers in a range.
        number_pattern = r"(?:(?<!\d)[+-])?\d+(?:[.,]\d+)*"
        answer_numbers = set(re.findall(number_pattern, answer))
        context_numbers = set(re.findall(number_pattern, context_text))
        if not answer_numbers.issubset(context_numbers):
            return MetricResult(
                score=0.0,
                reason="Word overlap fallback: answer contains a number absent from context",
                metadata={"method": "simple_overlap"},
            )

        if contradicts_by_negation(answer, contexts):
            return MetricResult(
                score=0.0,
                reason="Word overlap fallback: answer and context disagree on a negation",
                metadata={"method": "simple_overlap"},
            )

        overlap = answer_words & context_words
        score = len(overlap) / len(answer_words)

        return MetricResult(
            score=min(score, 1.0),
            reason=f"Word overlap: {len(overlap)}/{len(answer_words)} words found in context",
            metadata={
                "method": "simple_overlap",
                "overlap_words": len(overlap),
                "total_words": len(answer_words),
            },
        )
