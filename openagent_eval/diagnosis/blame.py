"""Blame attribution for failed RAG evaluations.

Analyzes retrieval scores, generation scores, and context quality to determine
which component (retrieval, generation, or chunking) caused a failure.

Decision rules are derived from D019 (Blame Attribution) and production
research findings (90% of failures are retrieval problems).
"""

from __future__ import annotations

from openagent_eval.diagnosis.models import (
    BlameResult,
    BlameTarget,
    ComponentScores,
    FailureInstance,
    FailureMode,
)

# ---------------------------------------------------------------------------
# Thresholds (tunable)
# ---------------------------------------------------------------------------

# Retrieval thresholds
LOW_CONTEXT_PRECISION = 0.3
LOW_CONTEXT_RECALL = 0.3

# A zero from any of these means that no relevant context was retrieved. Low
# but non-zero values depend on K and on the ranking, so they are not a failure.
ZERO_HIT_METRICS = ("hit_rate", "mrr", "recall_at_k", "precision_at_k", "ndcg")

# Generation thresholds
LOW_FAITHFULNESS = 0.4
HIGH_HALLUCINATION = 1 - LOW_FAITHFULNESS  # lower is better, unlike the others
LOW_RELEVANCY = 0.4
ANSWER_TOO_SHORT = 10  # characters

# Chunking thresholds
CONTEXT_LENGTH_VARIANCE_RATIO = 5.0  # max/min ratio indicating uneven chunks


class BlameAttribution:
    """Attribute blame for a single evaluation item.

    Usage::

        blamer = BlameAttribution()
        result = blamer.analyze(component_scores)
        print(result.target, result.confidence, result.reason)
    """

    def analyze(self, scores: ComponentScores) -> BlameResult:
        """Analyze component scores and return blame attribution.

        Args:
            scores: Aggregated metric scores for a single evaluation item.

        Returns:
            BlameResult with the blamed component, confidence, and failure details.
        """
        question = scores.question

        # A failed call can leave placeholder scores and an empty context list.
        if scores.generation_error is not None:
            return self.blame_for(scores, self.analyze_answer(scores))

        # A failed retriever leaves fallback contexts, so the retrieval and
        # chunking checks would judge something it never returned.
        if scores.retrieval_error is not None:
            failures = self._analyze_retrieval_error(scores)
            failures.extend(self._analyze_generation(scores, question))
        else:
            failures = self._analyze_retrieval(scores, question)
            failures.extend(self._analyze_generation(scores, question))
            failures.extend(self._analyze_chunking(scores, question))

        # --- Determine primary blame ---
        return self._determine_blame(scores, failures, question)

    def analyze_answer(self, scores: ComponentScores) -> list[FailureInstance]:
        """Check an answer without relying on contexts, and any retriever error."""
        failures = self._analyze_retrieval_error(scores)
        if scores.generation_error is not None:
            failures.append(
                FailureInstance(
                    mode=FailureMode.GENERATION_ERROR,
                    blame=BlameTarget.GENERATION,
                    confidence=1.0,
                    reason=f"Generation failed: {scores.generation_error}",
                    question=scores.question,
                )
            )
            return failures
        failures.extend(self._analyze_generation(scores, scores.question))
        relevancy = scores.generation_scores.get("answer_relevancy", 1.0)
        # The context-gated short-answer check above can't fire without
        # contexts, so check short answers here, still only when relevancy is
        # low: "42" or "Paris" alone is not a failure (issue #66).
        if (
            scores.context_count == 0
            and scores.answer_length < ANSWER_TOO_SHORT
            and relevancy < LOW_RELEVANCY
        ):
            failures.append(
                FailureInstance(
                    mode=FailureMode.OFF_TOPIC_ANSWER,
                    blame=BlameTarget.GENERATION,
                    confidence=0.7,
                    reason=f"Generated answer is empty or very short and answer "
                    f"relevancy is low ({relevancy:.2f}).",
                    question=scores.question,
                    evidence=scores.generation_scores,
                )
            )
        return failures

    def blame_for(
        self, scores: ComponentScores, failures: list[FailureInstance]
    ) -> BlameResult:
        """Pick the primary blame target for already detected failures."""
        return self._determine_blame(scores, failures, scores.question)

    # ------------------------------------------------------------------
    # Private analysis helpers
    # ------------------------------------------------------------------

    def _analyze_retrieval_error(
        self, scores: ComponentScores
    ) -> list[FailureInstance]:
        """Report a retriever that failed, if it did."""
        if scores.retrieval_error is None:
            return []
        return [
            FailureInstance(
                mode=FailureMode.RETRIEVAL_ERROR,
                blame=BlameTarget.RETRIEVAL,
                confidence=0.95,
                reason=f"Retrieval failed: {scores.retrieval_error}",
                question=scores.question,
                evidence=scores.retrieval_scores,
            )
        ]

    def _analyze_retrieval(
        self, scores: ComponentScores, question: str
    ) -> list[FailureInstance]:
        """Check for retrieval-related failures."""
        failures: list[FailureInstance] = []
        ctx_scores = scores.retrieval_scores

        # Empty retrieval
        if scores.context_count == 0:
            failures.append(
                FailureInstance(
                    mode=FailureMode.EMPTY_RETRIEVAL,
                    blame=BlameTarget.RETRIEVAL,
                    confidence=0.95,
                    reason="No contexts were retrieved for this question.",
                    question=question,
                    evidence=ctx_scores,
                )
            )

        # Low context precision
        precision = ctx_scores.get("context_precision", 1.0)
        if precision < LOW_CONTEXT_PRECISION and scores.context_count > 0:
            failures.append(
                FailureInstance(
                    mode=FailureMode.LOW_CONTEXT_RELEVANCE,
                    blame=BlameTarget.RETRIEVAL,
                    confidence=0.8,
                    reason=f"Context precision is low ({precision:.2f}), "
                    f"indicating irrelevant documents were retrieved.",
                    question=question,
                    evidence=ctx_scores,
                )
            )

        # Low context recall, or ranking metrics that found nothing relevant.
        # Both mean missing context, so they count as one failure.
        recall = ctx_scores.get("context_recall", 1.0)
        zero_metrics = [m for m in ZERO_HIT_METRICS if ctx_scores.get(m, 1.0) <= 0]
        reasons = []
        if recall < LOW_CONTEXT_RECALL:
            reasons.append(
                f"Context recall is low ({recall:.2f}), "
                f"indicating relevant documents were missed."
            )
        if zero_metrics:
            reasons.append(
                f"No relevant context was retrieved "
                f"(score 0 for {', '.join(zero_metrics)})."
            )
        if reasons and scores.context_count > 0:
            failures.append(
                FailureInstance(
                    mode=FailureMode.MISSING_CONTEXT,
                    blame=BlameTarget.RETRIEVAL,
                    confidence=0.75,
                    reason=" ".join(reasons),
                    question=question,
                    evidence=ctx_scores,
                )
            )

        return failures

    def _analyze_generation(
        self, scores: ComponentScores, question: str
    ) -> list[FailureInstance]:
        """Check for generation-related failures."""
        failures: list[FailureInstance] = []
        gen_scores = scores.generation_scores

        # Empty or very short answer with non-empty contexts is only flagged
        # when corroborated by low answer relevancy: legitimate short answers
        # ("Yes.", "42", "Paris") are not failures on their own (issue #66).
        relevancy = gen_scores.get("answer_relevancy", 1.0)
        if (
            scores.answer_length < ANSWER_TOO_SHORT
            and scores.context_count > 0
            and relevancy < LOW_RELEVANCY
        ):
            failures.append(
                FailureInstance(
                    mode=FailureMode.OFF_TOPIC_ANSWER,
                    blame=BlameTarget.GENERATION,
                    confidence=0.7,
                    reason=f"Generated answer is empty or very short despite "
                    f"having retrieved contexts, and answer relevancy is low "
                    f"({relevancy:.2f}), corroborating a generation problem.",
                    question=question,
                    evidence=gen_scores,
                )
            )

        # Low faithfulness or high hallucination. Both measure unsupported
        # claims, so they count as one failure.
        faithfulness = gen_scores.get("faithfulness", 1.0)
        hallucination = gen_scores.get("hallucination", 0.0)
        signals = []
        if faithfulness < LOW_FAITHFULNESS:
            signals.append(f"Faithfulness is low ({faithfulness:.2f})")
        if hallucination > HIGH_HALLUCINATION:
            signals.append(f"Hallucination is high ({hallucination:.2f})")
        if signals and scores.answer_length >= ANSWER_TOO_SHORT:
            failures.append(
                FailureInstance(
                    mode=FailureMode.HALLUCINATION,
                    blame=BlameTarget.GENERATION,
                    confidence=0.85,
                    reason=f"{' and '.join(signals)}, "
                    f"suggesting the answer contains unsupported claims.",
                    question=question,
                    evidence=gen_scores,
                )
            )

        # Low relevancy
        if relevancy < LOW_RELEVANCY and scores.answer_length >= ANSWER_TOO_SHORT:
            failures.append(
                FailureInstance(
                    mode=FailureMode.OFF_TOPIC_ANSWER,
                    blame=BlameTarget.GENERATION,
                    confidence=0.75,
                    reason=f"Answer relevancy is low ({relevancy:.2f}), "
                    f"suggesting the answer does not address the question.",
                    question=question,
                    evidence=gen_scores,
                )
            )

        return failures

    def _analyze_chunking(
        self, scores: ComponentScores, question: str
    ) -> list[FailureInstance]:
        """Check for chunking-related failures."""
        failures: list[FailureInstance] = []

        if scores.context_count == 0:
            return failures

        # Highly uneven context lengths — possible chunking inconsistency
        if len(scores.context_lengths) >= 2:
            lengths = scores.context_lengths
            min_len = min(lengths)
            max_len = max(lengths)
            if min_len > 0 and (max_len / min_len) > CONTEXT_LENGTH_VARIANCE_RATIO:
                failures.append(
                    FailureInstance(
                        mode=FailureMode.CHUNKING_SPLIT_INFO_LOST,
                        blame=BlameTarget.CHUNKING,
                        confidence=0.6,
                        reason=f"Context lengths are highly uneven "
                        f"(min={min_len}, max={max_len}), "
                        f"suggesting inconsistent chunking strategy.",
                        question=question,
                        evidence={
                            "min_length": float(min_len),
                            "max_length": float(max_len),
                            "ratio": float(max_len / min_len),
                        },
                    )
                )

        return failures

    def _determine_blame(
        self,
        scores: ComponentScores,
        failures: list[FailureInstance],
        question: str,
    ) -> BlameResult:
        """Determine the primary blame target from all detected failures."""
        if not failures:
            return BlameResult(
                target=BlameTarget.NONE,
                confidence=1.0,
                reason="No failures detected.",
                failure_modes=[],
            )

        # Count blame targets
        blame_counts: dict[BlameTarget, int] = {}
        blame_confidence: dict[BlameTarget, list[float]] = {}
        for f in failures:
            blame_counts[f.blame] = blame_counts.get(f.blame, 0) + 1
            blame_confidence.setdefault(f.blame, []).append(f.confidence)

        # Weighted scoring: count * average_confidence
        blame_scores: dict[BlameTarget, float] = {}
        for target, count in blame_counts.items():
            avg_conf = sum(blame_confidence[target]) / len(blame_confidence[target])
            blame_scores[target] = count * avg_conf

        # Primary blame = highest weighted score, except that a failed
        # retriever explains the rest however many failures they add up to.
        primary_target = max(blame_scores, key=lambda t: blame_scores[t])
        if any(f.mode == FailureMode.RETRIEVAL_ERROR for f in failures):
            primary_target = BlameTarget.RETRIEVAL
        primary_confidence = max(blame_confidence[primary_target])

        # Build reason
        primary_failures = [f for f in failures if f.blame == primary_target]
        reasons = [f.reason for f in primary_failures]
        combined_reason = "; ".join(reasons[:3])  # Top 3 reasons

        return BlameResult(
            target=primary_target,
            confidence=primary_confidence,
            reason=combined_reason,
            failure_modes=failures,
        )
