"""Integration tests for NLI-based metrics.

Tests the full pipeline: ClaimExtractor -> EvidenceFinder -> Faithfulness/Relevancy.
Uses mocked NLI pipeline to avoid requiring actual model download.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from openagent_eval.metrics.base import MetricResult
from openagent_eval.metrics.generation._claims import ClaimSupport
from openagent_eval.metrics.generation.faithfulness import Faithfulness
from openagent_eval.metrics.generation.relevancy import AnswerRelevancy
from openagent_eval.metrics.nli import (
    Claim,
    ClaimExtractor,
    EvidenceFinder,
    NLIJudge,
    NLILabel,
    NLIResult,
)

# ============================================================
# Mocked NLI Pipeline Fixtures
# ============================================================


def _make_nli_result(entailed: float, neutral: float = 0.0, contradiction: float = 0.0):
    """Helper to create NLI pipeline output."""
    return [
        [
            {"label": "entailment", "score": entailed},
            {"label": "neutral", "score": neutral},
            {"label": "contradiction", "score": contradiction},
        ]
    ]


# ============================================================
# Faithfulness Integration Tests
# ============================================================


class TestFaithfulnessNLIIntegration:
    """Integration tests for Faithfulness metric with NLI fallback."""

    def test_faithfulness_empty_answer(self):
        metric = Faithfulness()
        result = metric.evaluate(answer="", contexts=["context"])
        assert result.score == 0.0
        assert "No answer" in result.reason

    def test_faithfulness_empty_contexts(self):
        metric = Faithfulness()
        result = metric.evaluate(answer="answer", contexts=[])
        assert result.score == 0.0
        assert "No contexts" in result.reason

    @patch(
        "openagent_eval.metrics.generation.faithfulness.Faithfulness._evaluate_with_ragas"
    )
    def test_faithfulness_fallback_to_simple(self, mock_ragas):
        """When Ragas and NLI unavailable, should use simple overlap."""
        mock_ragas.side_effect = ImportError("No ragas")

        metric = Faithfulness()
        # Mock NLI to also fail
        with patch(
            "openagent_eval.metrics.generation.faithfulness.Faithfulness._evaluate_with_nli",
            side_effect=ImportError("No nli"),
        ):
            result = metric.evaluate(
                answer="The sky is blue and clear today",
                contexts=["The sky is blue and the weather is clear"],
            )
            assert result.score > 0.0
            assert result.metadata["method"] == "simple_overlap"

    def test_overlap_treats_range_endpoints_as_positive(self):
        result = Faithfulness()._evaluate_simple(
            "The program ran from 2020 to 2021.",
            ["The program ran from 2020-2021."],
        )

        assert result.score > 0.0

    def test_overlap_distinguishes_negative_numbers(self):
        result = Faithfulness()._evaluate_simple(
            "The temperature was -5 degrees.",
            ["The temperature was 5 degrees."],
        )

        assert result.score == 0.0

    @pytest.mark.parametrize(
        ("answer", "context", "contradicts"),
        [
            (
                "The drug is safe for children.",
                "The drug is not safe for children.",
                True,
            ),
            (
                "The drug isn't safe for children.",
                "The drug is safe for children.",
                True,
            ),
            ("You cannot cancel.", "You can cancel.", True),
            ("The drug isn't safe.", "The drug is not safe.", False),
            ("No, refunds are not available.", "Refunds are not available.", False),
            (
                "Refunds take 5 days.",
                "Refunds take 5 days, but shipping is not refunded.",
                False,
            ),
            (
                "The drug is safe for adults.",
                "The drug is not safe for children. The drug is safe for adults.",
                False,
            ),
            (
                "The drug is safe for adults.",
                "The drug is safe for adults and not safe for children.",
                False,
            ),
            (
                "The drug is safe for children.",
                "The drug is safe for adults and not safe for children.",
                True,
            ),
            (
                "The drug is safe for adults.",
                "The drug is not safe for children and safe for adults.",
                False,
            ),
            (
                "The drug is safe and not expensive.",
                "The drug is not safe and not expensive.",
                True,
            ),
            (
                "Adults can take the drug.",
                "Adults can take the drug safely every day after meals. "
                "Children cannot take the drug.",
                False,
            ),
        ],
    )
    def test_overlap_detects_negation_mismatch(self, answer, context, contradicts):
        result = Faithfulness()._evaluate_simple(answer, [context])

        assert (result.score == 0.0) is contradicts

    def test_overlap_fallback_warns_once(self):
        metric = Faithfulness()
        with (
            patch.object(metric, "_evaluate_with_ragas", side_effect=ImportError),
            patch.object(metric, "_evaluate_with_nli", side_effect=ImportError),
            patch(
                "openagent_eval.metrics.generation.faithfulness.logger.warning"
            ) as warning,
        ):
            metric.evaluate(answer="Blue sky", contexts=["Blue sky"])
            metric.evaluate(answer="Blue sky", contexts=["Blue sky"])

        warning.assert_called_once()

    def test_overlap_rejects_numbers_missing_from_context(self):
        result = Faithfulness()._evaluate_simple(
            "The refund window is 90 days.",
            ["The refund window is 30 days."],
        )

        assert result.score == 0.0

    @patch(
        "openagent_eval.metrics.generation.faithfulness.Faithfulness._evaluate_with_ragas"
    )
    def test_faithfulness_with_mocked_nli(self, mock_ragas):
        """Test NLI fallback path when Ragas unavailable."""
        mock_ragas.side_effect = ImportError("No ragas")

        with (
            patch("openagent_eval.metrics.nli.judge.get_default_judge") as mock_judge,
            patch("openagent_eval.metrics.nli.ClaimExtractor") as mock_extractor,
            patch("openagent_eval.metrics.nli.EvidenceFinder") as mock_finder,
        ):
            # Setup mocks
            mock_judge_instance = MagicMock()
            mock_judge_instance._model_name = "test-model"
            mock_judge.return_value = mock_judge_instance

            mock_extractor_instance = MagicMock()
            mock_extractor_instance.extract.return_value = [
                Claim(text="The sky is blue", index=0),
                Claim(text="It is clear", index=1),
            ]
            mock_extractor.return_value = mock_extractor_instance

            mock_finder_instance = MagicMock()
            mock_finder_instance.score_faithfulness.return_value = (
                0.5,
                [
                    MagicMock(nli_result=MagicMock(entailed_score=0.9)),
                    MagicMock(nli_result=MagicMock(entailed_score=0.3)),
                ],
            )
            mock_finder.return_value = mock_finder_instance

            metric = Faithfulness()
            result = metric.evaluate(
                answer="The sky is blue and clear.",
                contexts=["The sky is blue and the weather is clear."],
            )

            assert result.score == 0.5
            assert result.metadata["method"] == "nli"
            assert result.metadata["claims_total"] == 2
            assert result.metadata["claims_supported"] == 1


# ============================================================
# AnswerRelevancy Integration Tests
# ============================================================


class TestAnswerRelevancyEmbeddingIntegration:
    """Integration tests for AnswerRelevancy metric with embedding fallback."""

    def test_relevancy_empty_question(self):
        metric = AnswerRelevancy()
        result = metric.evaluate(question="", answer="answer")
        assert result.score == 0.0
        assert "No question" in result.reason

    def test_relevancy_empty_answer(self):
        metric = AnswerRelevancy()
        result = metric.evaluate(question="question", answer="")
        assert result.score == 0.0
        assert "No answer" in result.reason

    @patch(
        "openagent_eval.metrics.generation.relevancy.AnswerRelevancy._evaluate_with_ragas"
    )
    def test_relevancy_fallback_to_simple(self, mock_ragas):
        """When Ragas and embeddings unavailable, should use simple overlap."""
        mock_ragas.side_effect = ImportError("No ragas")

        metric = AnswerRelevancy()
        with patch(
            "openagent_eval.metrics.generation.relevancy.cosine",
            side_effect=ImportError("No sentence-transformers"),
        ):
            result = metric.evaluate(
                question="What is Python?",
                answer="Python is a programming language.",
            )
            assert result.score > 0.0
            assert result.metadata["method"] == "word_overlap"

    @patch(
        "openagent_eval.metrics.generation.relevancy.AnswerRelevancy._evaluate_with_ragas"
    )
    def test_relevancy_with_mocked_embeddings(self, mock_ragas):
        """Embedding similarity is used when Ragas is unavailable."""
        mock_ragas.side_effect = ImportError("No ragas")

        with patch(
            "openagent_eval.metrics.generation.relevancy.cosine", return_value=0.88
        ) as mock_cosine:
            result = AnswerRelevancy().evaluate(
                question="What is Python?", answer="A programming language."
            )

        mock_cosine.assert_called_once_with(
            "What is Python?", "A programming language."
        )
        assert result.score == 0.88
        assert result.metadata["method"] == "embedding"


# ============================================================
# Full Pipeline Integration Tests
# ============================================================


class TestNLIPipelineIntegration:
    """End-to-end integration tests for the NLI scoring pipeline."""

    def test_claim_extractor_to_evidence_finder(self):
        """Test full pipeline: extract claims -> find evidence -> score."""
        # Mock NLI judge
        mock_judge = MagicMock(spec=NLIJudge)
        mock_judge.evaluate.side_effect = [
            # Claim 1 vs Context 1
            NLIResult(label=NLILabel.ENTAILMENT, score=0.95, entailed_score=0.95),
            # Claim 1 vs Context 2
            NLIResult(label=NLILabel.NEUTRAL, score=0.7, entailed_score=0.2),
            # Claim 2 vs Context 1
            NLIResult(label=NLILabel.NEUTRAL, score=0.6, entailed_score=0.3),
            # Claim 2 vs Context 2
            NLIResult(label=NLILabel.ENTAILMENT, score=0.88, entailed_score=0.88),
        ]

        extractor = ClaimExtractor()
        finder = EvidenceFinder(judge=mock_judge)

        # Extract claims
        claims = extractor.extract("Python is open source. It was created in 1991.")
        assert len(claims) >= 2

        # Find evidence and score
        contexts = [
            "Python is an open source programming language.",
            "Python was first released in 1991 by Guido van Rossum.",
        ]

        score, matches = finder.score_faithfulness(claims, contexts, threshold=0.5)

        # At least some claims should be supported
        assert score > 0.0
        assert len(matches) >= 2

        # Each match should have evidence
        for match in matches:
            if match is not None:
                assert match.evidence
                assert match.nli_result

    def test_metric_result_format(self):
        """Ensure all NLI-based metrics return proper MetricResult."""
        metric = Faithfulness()
        claims = ClaimSupport(supported=1, total=2, model="test-model")
        with patch(
            "openagent_eval.metrics.generation.faithfulness.check_claims",
            return_value=claims,
        ):
            result = metric.evaluate(answer="test", contexts=["test context"])
        assert isinstance(result, MetricResult)
        assert 0.0 <= result.score <= 1.0
        assert isinstance(result.reason, str)
        assert isinstance(result.metadata, dict)

    def test_relevancy_metric_result_format(self):
        """Ensure relevancy metric returns proper MetricResult."""
        metric = AnswerRelevancy()
        with patch(
            "openagent_eval.metrics.generation.relevancy.cosine", return_value=0.5
        ):
            result = metric.evaluate(question="test question", answer="test answer")
        assert isinstance(result, MetricResult)
        assert 0.0 <= result.score <= 1.0
        assert isinstance(result.reason, str)
        assert isinstance(result.metadata, dict)
