"""Tests for blame attribution."""

from __future__ import annotations

import pytest

from openagent_eval.diagnosis.blame import (
    LOW_CONTEXT_PRECISION,
    LOW_CONTEXT_RECALL,
    LOW_FAITHFULNESS,
    LOW_RELEVANCY,
    BlameAttribution,
)
from openagent_eval.diagnosis.models import (
    BlameResult,
    BlameTarget,
    ComponentScores,
    FailureMode,
)


class TestBlameAttribution:
    """Tests for BlameAttribution."""

    def setup_method(self) -> None:
        """Set up test fixtures."""
        self.blamer = BlameAttribution()

    # ------------------------------------------------------------------
    # Healthy cases
    # ------------------------------------------------------------------

    def test_healthy_item_returns_none(self) -> None:
        """An item with good scores should return NONE blame (no failures)."""
        scores = ComponentScores(
            question="What is Python?",
            retrieval_scores={"context_precision": 0.9, "context_recall": 0.85},
            generation_scores={"faithfulness": 0.92, "answer_relevancy": 0.88},
            context_count=3,
            context_lengths=[200, 300, 250],
            answer_length=500,
        )
        result = self.blamer.analyze(scores)
        assert result.target == BlameTarget.NONE
        assert result.confidence == 1.0
        assert len(result.failure_modes) == 0

    def test_empty_scores_returns_empty_retrieval(self) -> None:
        """An item with no metric scores and no contexts should blame retrieval."""
        scores = ComponentScores(question="Test", context_count=0)
        result = self.blamer.analyze(scores)
        assert result.target == BlameTarget.RETRIEVAL

    # ------------------------------------------------------------------
    # Retrieval failures
    # ------------------------------------------------------------------

    def test_empty_retrieval(self) -> None:
        """Zero contexts should blame retrieval with high confidence."""
        scores = ComponentScores(
            question="What is AI?",
            retrieval_scores={},
            generation_scores={},
            context_count=0,
        )
        result = self.blamer.analyze(scores)
        assert result.target == BlameTarget.RETRIEVAL
        assert result.confidence >= 0.9
        assert any(f.mode == FailureMode.EMPTY_RETRIEVAL for f in result.failure_modes)

    def test_low_context_precision(self) -> None:
        """Low context precision should blame retrieval."""
        scores = ComponentScores(
            question="What is AI?",
            retrieval_scores={"context_precision": LOW_CONTEXT_PRECISION - 0.1},
            generation_scores={"faithfulness": 0.9},
            context_count=3,
            context_lengths=[100, 100, 100],
            answer_length=200,
        )
        result = self.blamer.analyze(scores)
        assert result.target == BlameTarget.RETRIEVAL
        assert any(
            f.mode == FailureMode.LOW_CONTEXT_RELEVANCE for f in result.failure_modes
        )

    def test_low_context_recall(self) -> None:
        """Low context recall should blame retrieval for missing context."""
        scores = ComponentScores(
            question="What is AI?",
            retrieval_scores={"context_recall": LOW_CONTEXT_RECALL - 0.1},
            generation_scores={"faithfulness": 0.9},
            context_count=2,
            context_lengths=[100, 100],
            answer_length=200,
        )
        result = self.blamer.analyze(scores)
        assert result.target == BlameTarget.RETRIEVAL
        assert any(f.mode == FailureMode.MISSING_CONTEXT for f in result.failure_modes)

    @pytest.mark.parametrize(
        "metric", ["hit_rate", "mrr", "recall_at_k", "precision_at_k", "ndcg"]
    )
    def test_zero_retrieval_metric(self, metric: str) -> None:
        """A retrieval metric of zero should blame retrieval; a low one should not."""

        def analyze(score: float) -> BlameResult:
            return self.blamer.analyze(
                ComponentScores(
                    question="What is AI?",
                    retrieval_scores={metric: score},
                    generation_scores={"faithfulness": 0.9},
                    context_count=2,
                    context_lengths=[100, 100],
                    answer_length=200,
                )
            )

        result = analyze(0.0)
        assert result.target == BlameTarget.RETRIEVAL
        assert [f.mode for f in result.failure_modes] == [FailureMode.MISSING_CONTEXT]
        assert metric in result.reason
        assert analyze(0.1).target == BlameTarget.NONE

    def test_missing_context_is_counted_once(self) -> None:
        """Several metrics for the same problem should not outweigh generation."""
        scores = ComponentScores(
            question="What is AI?",
            retrieval_scores={"context_recall": 0.0, "hit_rate": 0.0, "mrr": 0.0},
            generation_scores={"faithfulness": 0.0},
            context_count=2,
            context_lengths=[100, 100],
            answer_length=200,
        )
        result = self.blamer.analyze(scores)
        assert [f.mode for f in result.failure_modes] == [
            FailureMode.MISSING_CONTEXT,
            FailureMode.HALLUCINATION,
        ]
        assert result.target == BlameTarget.GENERATION

    def test_zero_retrieval_metrics_without_contexts(self) -> None:
        """Without contexts, only the empty retrieval is reported."""
        scores = ComponentScores(
            question="What is AI?",
            retrieval_scores={"hit_rate": 0.0, "mrr": 0.0},
            context_count=0,
        )
        result = self.blamer.analyze(scores)
        assert [f.mode for f in result.failure_modes] == [FailureMode.EMPTY_RETRIEVAL]

    # ------------------------------------------------------------------
    # Generation failures
    # ------------------------------------------------------------------

    def test_low_faithfulness(self) -> None:
        """Low faithfulness should blame generation for hallucination."""
        scores = ComponentScores(
            question="What is AI?",
            retrieval_scores={"context_precision": 0.8},
            generation_scores={"faithfulness": LOW_FAITHFULNESS - 0.1},
            context_count=3,
            context_lengths=[200, 200, 200],
            answer_length=500,
        )
        result = self.blamer.analyze(scores)
        assert result.target == BlameTarget.GENERATION
        assert any(f.mode == FailureMode.HALLUCINATION for f in result.failure_modes)

    def test_high_hallucination(self) -> None:
        """High hallucination should blame generation; a low score is healthy."""

        def analyze(generation_scores: dict[str, float]) -> BlameResult:
            return self.blamer.analyze(
                ComponentScores(
                    question="What is AI?",
                    retrieval_scores={"context_precision": 0.8},
                    generation_scores=generation_scores,
                    context_count=3,
                    context_lengths=[200, 200, 200],
                    answer_length=500,
                )
            )

        result = analyze({"hallucination": 1.0})
        assert result.target == BlameTarget.GENERATION
        assert [f.mode for f in result.failure_modes] == [FailureMode.HALLUCINATION]
        assert "Hallucination is high (1.00)" in result.reason
        assert analyze({"hallucination": 0.0}).target == BlameTarget.NONE

        # Faithfulness measures the same problem, so it is not a second failure.
        both = analyze({"hallucination": 1.0, "faithfulness": 0.0})
        assert [f.mode for f in both.failure_modes] == [FailureMode.HALLUCINATION]

    def test_low_relevancy(self) -> None:
        """Low relevancy should blame generation for off-topic answer."""
        scores = ComponentScores(
            question="What is AI?",
            retrieval_scores={"context_precision": 0.8},
            generation_scores={"answer_relevancy": LOW_RELEVANCY - 0.1},
            context_count=3,
            context_lengths=[200, 200, 200],
            answer_length=500,
        )
        result = self.blamer.analyze(scores)
        assert result.target == BlameTarget.GENERATION
        assert any(f.mode == FailureMode.OFF_TOPIC_ANSWER for f in result.failure_modes)

    def test_empty_answer_blames_generation(self) -> None:
        """Short answer corroborated by low relevancy should blame generation."""
        scores = ComponentScores(
            question="What is AI?",
            retrieval_scores={"context_precision": 0.8},
            generation_scores={"answer_relevancy": LOW_RELEVANCY - 0.1},
            context_count=3,
            context_lengths=[200, 200, 200],
            answer_length=5,  # Too short
        )
        result = self.blamer.analyze(scores)
        assert result.target == BlameTarget.GENERATION

    def test_short_answer_with_good_scores_not_blamed(self) -> None:
        """Legitimate short answers ("Yes.", "42", "Paris") must not be blamed.

        Regression test for issue #66: a short answer corroborated as fine by
        the other generation metrics is not an OFF_TOPIC_ANSWER.
        """
        for answer in ("Yes.", "42", "Paris"):
            scores = ComponentScores(
                question="What is the capital of France?",
                retrieval_scores={"context_precision": 0.9, "context_recall": 0.85},
                generation_scores={"faithfulness": 0.95, "answer_relevancy": 0.9},
                context_count=3,
                context_lengths=[200, 200, 200],
                answer_length=len(answer),
            )
            result = self.blamer.analyze(scores)
            assert result.target == BlameTarget.NONE, answer
            assert not any(
                f.mode == FailureMode.OFF_TOPIC_ANSWER for f in result.failure_modes
            ), answer

    def test_short_answer_with_low_relevancy_still_blamed(self) -> None:
        """A short answer corroborated by low relevancy is still flagged.

        Guards against the fix degenerating into disabling the heuristic.
        """
        scores = ComponentScores(
            question="What is the capital of France?",
            retrieval_scores={"context_precision": 0.9, "context_recall": 0.85},
            generation_scores={
                "faithfulness": 0.95,
                "answer_relevancy": LOW_RELEVANCY - 0.1,
            },
            context_count=3,
            context_lengths=[200, 200, 200],
            answer_length=4,  # Too short, e.g. "idk."
        )
        result = self.blamer.analyze(scores)
        assert result.target == BlameTarget.GENERATION
        assert any(f.mode == FailureMode.OFF_TOPIC_ANSWER for f in result.failure_modes)

    # ------------------------------------------------------------------
    # Chunking failures
    # ------------------------------------------------------------------

    def test_single_context_with_decent_precision(self) -> None:
        """Single context with good precision may indicate chunking issue."""
        scores = ComponentScores(
            question="What is AI?",
            retrieval_scores={"context_precision": 0.8},
            generation_scores={"faithfulness": 0.9},
            context_count=1,
            context_lengths=[500],
            answer_length=300,
        )
        result = self.blamer.analyze(scores)
        # May blame chunking or none depending on thresholds
        assert result.target in (BlameTarget.CHUNKING, BlameTarget.NONE)

    def test_uneven_context_lengths(self) -> None:
        """Highly uneven context lengths should detect chunking issue."""
        scores = ComponentScores(
            question="What is AI?",
            retrieval_scores={"context_precision": 0.5},
            generation_scores={"faithfulness": 0.9},
            context_count=3,
            context_lengths=[50, 100, 2000],  # Highly uneven
            answer_length=300,
        )
        result = self.blamer.analyze(scores)
        # Should detect chunking split issue
        chunking_failures = [
            f
            for f in result.failure_modes
            if f.mode == FailureMode.CHUNKING_SPLIT_INFO_LOST
        ]
        assert len(chunking_failures) > 0

    # ------------------------------------------------------------------
    # Multiple failures
    # ------------------------------------------------------------------

    def test_multiple_retrieval_failures_blame_retrieval(self) -> None:
        """Multiple retrieval failures should still blame retrieval."""
        scores = ComponentScores(
            question="What is AI?",
            retrieval_scores={
                "context_precision": LOW_CONTEXT_PRECISION - 0.1,
                "context_recall": LOW_CONTEXT_RECALL - 0.1,
            },
            generation_scores={"faithfulness": 0.9},
            context_count=3,
            context_lengths=[200, 200, 200],
            answer_length=500,
        )
        result = self.blamer.analyze(scores)
        assert result.target == BlameTarget.RETRIEVAL
        # Should have both low precision and low recall failures
        assert len(result.failure_modes) >= 2

    def test_mixed_failures_blames_highest_weighted(self) -> None:
        """Mixed failures should blame the component with highest weighted score."""
        # Many retrieval failures + one generation failure
        scores = ComponentScores(
            question="What is AI?",
            retrieval_scores={
                "context_precision": LOW_CONTEXT_PRECISION - 0.1,
                "context_recall": LOW_CONTEXT_RECALL - 0.1,
            },
            generation_scores={
                "faithfulness": LOW_FAITHFULNESS - 0.1,
            },
            context_count=2,
            context_lengths=[200, 200],
            answer_length=500,
        )
        result = self.blamer.analyze(scores)
        # With 2 retrieval failures vs 1 generation, retrieval should be primary
        assert result.target == BlameTarget.RETRIEVAL
