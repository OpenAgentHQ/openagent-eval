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

_NEGATIONS = frozenset({"no", "not", "never", "none", "neither", "nor", "without"})
_STOPWORDS = frozenset(
    re.findall(
        r"\w+",
        "a an and are as at be been by did do does for from had has have in is it of on "
        "or that the this to was were will with",
    )
)
# Clauses, not whole sentences: "Refunds take 5 days, but shipping is not refunded"
# must not count as denying "Refunds take 5 days".
_CLAUSE_BREAK = re.compile(
    r"[.!?;:,]+(?:\s+|$)|\n+|\b(?:but|however|although|though|while|whereas)\b"
    r"|\band\s+(?=(?:(?:is|are|was|were|do|does|did|can|will|has|have|had)\s+)?"
    r"(?:not|no|never|without)\b)"
)
# "not safe for children and safe for adults": unclear what the negation covers.
_UNCLEAR_SCOPE = re.compile(r"\b(?:not|no|never|without)\b.*\band\b", re.DOTALL)
_SAME_CLAIM_SIMILARITY = 0.6


def _clauses(text: str) -> list[tuple[frozenset[str], bool, bool]]:
    """Split text into clauses of (content words, is negated, scope is unclear)."""
    text = text.lower().replace("\u2019", "'")
    text = text.replace("cannot", "can not").replace("can't", "can not")
    text = re.sub(r"n't\b", " not", text).replace("not only", "")
    clauses = []
    for part in _CLAUSE_BREAK.split(text):
        words = set(re.findall(r"\w+", part))
        content = frozenset(words - _NEGATIONS - _STOPWORDS)
        if content:
            unclear = bool(_UNCLEAR_SCOPE.search(part))
            clauses.append((content, bool(words & _NEGATIONS), unclear))
    return clauses


def _contradicts_by_negation(answer: str, contexts: list[str]) -> bool:
    """Whether an answer clause negates (or un-negates) its closest context clause."""
    context_clauses = [clause for text in contexts for clause in _clauses(text)]
    for words, negated, unclear in _clauses(answer):
        # The closest clause shares the most words with the answer, then is the most
        # similar overall (Dice). On a tie, a clause that agrees with the answer wins.
        _, similarity, agrees = max(
            (
                (
                    len(words & other),
                    2 * len(words & other) / (len(words) + len(other)),
                    negated == flag or ((unclear or other_unclear) and words != other),
                )
                for other, flag, other_unclear in context_clauses
            ),
            default=(0, 0.0, True),
        )
        if similarity >= _SAME_CLAIM_SIMILARITY and not agrees:
            return True
    return False


class Faithfulness(BaseMetric):
    """Measures faithfulness of answer to provided contexts.

    Faithfulness = |claims supported by context| / |total claims|

    A score of 1.0 means all claims in the answer are supported by contexts.

    Scoring priority:
    1. Ragas (if available) — most accurate
    2. NLI-based (if transformers available) — accurate claim verification
    3. Simple word overlap — fast fallback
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
            return self._evaluate_with_ragas(answer, contexts)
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
    def _ragas_faithfulness_metric(self):
        """Lazily import and cache the Ragas faithfulness metric (heavy import)."""
        if getattr(self, "_cached_ragas_faith", None) is None:
            from ragas.metrics import faithfulness as ragas_faithfulness

            self._cached_ragas_faith = ragas_faithfulness
        return self._cached_ragas_faith

    def _evaluate_with_ragas(self, answer: str, contexts: list[str]) -> MetricResult:
        """Evaluate using Ragas faithfulness."""
        from datasets import Dataset

        data = {
            "question": [""],
            "answer": [answer],
            "contexts": [contexts],
            "ground_truth": [""],
        }
        dataset = Dataset.from_dict(data)
        result = self._ragas_faithfulness_metric.evaluate(dataset)
        score = result["faithfulness"]

        return MetricResult(
            score=score,
            reason=f"Ragas faithfulness: {score:.4f}",
            metadata={"method": "ragas"},
        )

    def _evaluate_with_nli(self, answer: str, contexts: list[str]) -> MetricResult:
        """Evaluate using NLI-based claim verification."""
        from openagent_eval.metrics.nli import ClaimExtractor, EvidenceFinder
        from openagent_eval.metrics.nli.judge import get_default_judge

        judge = get_default_judge()
        extractor = ClaimExtractor()
        finder = EvidenceFinder(judge)

        claims = extractor.extract(answer)
        if not claims:
            return MetricResult(
                score=0.0,
                reason="No claims to verify (empty or unstructured answer)",
                metadata={"method": "nli", "claims_total": 0, "claims_supported": 0},
            )

        score, matches = finder.score_faithfulness(claims, contexts)

        supported = sum(
            1 for m in matches if m is not None and m.nli_result.entailed_score >= 0.5
        )

        return MetricResult(
            score=score,
            reason=f"NLI faithfulness: {supported}/{len(claims)} claims supported",
            metadata={
                "method": "nli",
                "claims_total": len(claims),
                "claims_supported": supported,
                "model": judge.model_name,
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

        if _contradicts_by_negation(answer, contexts):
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
