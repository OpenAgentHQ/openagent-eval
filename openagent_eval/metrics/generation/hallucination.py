"""Hallucination Detection metric.

Measures whether the generated answer contains information not present in the contexts.
Uses DeepEval's hallucination metric when available, then NLI claim checking, and
otherwise an approximate word-coverage score.
"""

from __future__ import annotations

from importlib.metadata import version
from typing import Any

from loguru import logger

from openagent_eval.metrics.base import BaseMetric, MetricResult
from openagent_eval.metrics.generation._claims import check_claims
from openagent_eval.metrics.generation._negation import contradicts_by_negation


def _deepeval_version() -> tuple[int, int]:
    """Return the installed DeepEval's major and minor version."""
    major, minor = version("deepeval").split(".")[:2]
    return int(major), int(minor)


def _describe(error: Exception) -> str:
    """Return a one-line reason for a method that could not be used."""
    return " ".join(str(error).split())[:200] or type(error).__name__


def _fallback_advice(deepeval_error: Exception, nli_error: Exception) -> str:
    """Return what to do about a fallback, based on why each method failed."""
    nli_missing = isinstance(nli_error, ImportError)
    deepeval_missing = (
        isinstance(deepeval_error, ModuleNotFoundError)
        and (deepeval_error.name or "").split(".")[0] == "deepeval"
    )
    if not deepeval_missing:
        # DeepEval and the nli extra need different versions of click.
        advice = " DeepEval needs OPENAI_API_KEY."
        if nli_missing:
            advice += " The NLI extra needs a separate environment."
        return advice
    if nli_missing:
        return " For claim checking: pip install 'openagent-eval[nli]'"
    return ""


class HallucinationDetection(BaseMetric):
    """Detects hallucinated content in generated answers.

    A score of 0.0 means no hallucination detected (lower is better).
    A score of 1.0 means all content is hallucinated.

    With DeepEval, which needs its own environment (see the README) and an
    OpenAI key, the score is the share of contexts the answer contradicts.
    With the ``nli`` extra, it is the share of claims no context supports.
    Without either, the score is only approximate: the share of the answer's words
    missing from the contexts, or 1.0 if the answer and a context disagree on a
    negation. A correct paraphrase can therefore score high.

    The NLI check has two limits. A closing line such as "Let me know if you have
    other questions!" counts as an unsupported claim, and so can a sentence that
    combines facts from two contexts.
    """

    name = "hallucination"
    description = "Detects information in the answer not present in contexts"
    higher_is_better = False

    def evaluate(self, **kwargs: Any) -> MetricResult:
        """Evaluate hallucination.

        Args:
            answer: The generated answer.
            contexts: List of context strings.

        Returns:
            MetricResult with hallucination score (0=no hallucination, 1=all hallucinated).
        """
        answer = kwargs.get("answer", "")
        contexts = kwargs.get("contexts", [])

        if not answer:
            return MetricResult(
                score=0.0,
                reason="No answer to evaluate",
                metadata={"method": "word_coverage"},
            )

        if not contexts:
            return MetricResult(
                score=1.0,
                reason="No contexts provided - cannot verify",
                metadata={"method": "word_coverage"},
            )

        try:
            return self._evaluate_with_deepeval(answer, contexts)
        except Exception as e:
            deepeval_error = e
            logger.debug("DeepEval hallucination unavailable: {}", _describe(e))

        try:
            return self._evaluate_with_nli(answer, contexts)
        except Exception as e:
            self._warn_word_coverage(deepeval_error, e)

        # Fallback: word coverage
        return self._evaluate_simple(answer, contexts)

    def _warn_word_coverage(
        self, deepeval_error: Exception, nli_error: Exception
    ) -> None:
        """Warn once per metric instance that scores are only approximate."""
        if getattr(self, "_warned_word_coverage", False):
            return
        self._warned_word_coverage = True
        logger.warning(
            "hallucination is using approximate word coverage, so correct paraphrases "
            "can score high. DeepEval: {}. NLI: {}.{}",
            _describe(deepeval_error),
            _describe(nli_error),
            _fallback_advice(deepeval_error, nli_error),
        )

    def _evaluate_with_nli(self, answer: str, contexts: list[str]) -> MetricResult:
        """Evaluate as the share of claims that no context supports."""
        claims = check_claims(answer, contexts)
        unsupported = claims.total - claims.supported
        return MetricResult(
            score=unsupported / claims.total if claims.total else 0.0,
            reason=f"NLI: {unsupported}/{claims.total} claims not supported",
            metadata={
                "method": "nli",
                "claims_total": claims.total,
                "claims_supported": claims.supported,
                "model": claims.model,
            },
        )

    def _evaluate_with_deepeval(self, answer: str, contexts: list[str]) -> MetricResult:
        """Evaluate using DeepEval hallucination metric."""
        from deepeval.metrics import HallucinationMetric
        from deepeval.test_case import LLMTestCase

        # Build context string for the input field
        context_text = "\n".join(contexts) if contexts else ""

        test_case = LLMTestCase(
            input=context_text,
            actual_output=answer,
            context=contexts,
        )
        metric = HallucinationMetric(threshold=0.5)
        metric.measure(test_case)
        score = metric.score

        if score is None:
            raise ValueError("DeepEval returned no hallucination score")
        # DeepEval 4.2 turned its score around, so that 1.0 means none.
        hallucination_score = (
            1.0 - float(score) if _deepeval_version() >= (4, 2) else float(score)
        )

        return MetricResult(
            score=hallucination_score,
            reason=f"DeepEval hallucination: {hallucination_score:.4f}",
            metadata={"method": "deepeval"},
        )

    def _evaluate_simple(self, answer: str, contexts: list[str]) -> MetricResult:
        """Simple word coverage fallback."""
        answer_words = set(answer.lower().split())
        context_text = " ".join(contexts).lower()
        context_words = set(context_text.split())

        if not answer_words:
            return MetricResult(
                score=0.0,
                reason="Empty answer",
                metadata={"method": "word_coverage"},
            )

        if contradicts_by_negation(answer, contexts):
            return MetricResult(
                score=1.0,
                reason="Approximate: answer and context disagree on a negation",
                metadata={"method": "word_coverage"},
            )

        unsupported = answer_words - context_words
        score = len(unsupported) / len(answer_words)

        return MetricResult(
            score=min(score, 1.0),
            reason=(
                f"Approximate: {len(unsupported)}/{len(answer_words)} "
                "words not in context"
            ),
            metadata={
                "method": "word_coverage",
                "unsupported_words": len(unsupported),
                "total_words": len(answer_words),
            },
        )
