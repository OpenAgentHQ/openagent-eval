"""Tests for contradiction detector."""

from __future__ import annotations

import asyncio

import pytest

from openagent_eval.corpus.contradiction import ContradictionDetector
from openagent_eval.corpus.models import CorpusDocument, IssueType


class MockLLMProvider:
    """Mock LLM provider for testing."""

    def __init__(self, response: str = "") -> None:
        self.response = response
        self.calls: list[str] = []

    async def generate(self, prompt: str) -> str:
        self.calls.append(prompt)
        return self.response


class ConcurrencyTrackingLLMProvider:
    """Tracks maximum concurrent LLM requests."""

    def __init__(self) -> None:
        self.active_calls = 0
        self.max_active_calls = 0

    async def generate(self, prompt: str) -> str:
        self.active_calls += 1
        self.max_active_calls = max(
            self.max_active_calls,
            self.active_calls,
        )

        await asyncio.sleep(0.01)

        self.active_calls -= 1

        return (
            '{"contradicts": false, '
            '"confidence": 0.1, '
            '"topic": "test", '
            '"explanation": "No contradiction"}'
        )


def _related_documents(count: int) -> list[CorpusDocument]:
    """Documents that share enough words for every pair to be compared."""
    return [
        CorpusDocument(
            doc_id=f"{i}.txt", content=f"Every request needs authentication, part {i}"
        )
        for i in range(count)
    ]


class TestContradictionDetector:
    """Tests for ContradictionDetector."""

    @pytest.fixture
    def detector_no_llm(self):
        """Create detector without LLM provider."""
        return ContradictionDetector(llm_provider=None)

    @pytest.fixture
    def mock_contradiction_response(self):
        """JSON response indicating contradiction."""
        return '{"contradicts": true, "confidence": 0.95, "topic": "API version", "explanation": "Doc A says v1, Doc B says v2"}'

    @pytest.fixture
    def mock_no_contradiction_response(self):
        """JSON response indicating no contradiction."""
        return '{"contradicts": false, "confidence": 0.1, "topic": "API version", "explanation": "Both discuss the same version"}'

    @pytest.mark.asyncio
    async def test_no_llm_returns_info_report(self, detector_no_llm):
        """Test that detector without LLM returns informational report."""
        docs = [
            CorpusDocument(doc_id="a.txt", content="Content A"),
            CorpusDocument(doc_id="b.txt", content="Content B"),
        ]

        report = await detector_no_llm.analyze(docs)

        assert len(report.issues) == 0
        assert report.metadata.get("requires_llm") is True

    @pytest.mark.asyncio
    async def test_detects_contradiction(self, mock_contradiction_response):
        """Test that contradictions are detected."""
        llm = MockLLMProvider(response=mock_contradiction_response)
        detector = ContradictionDetector(llm_provider=llm)

        docs = [
            CorpusDocument(
                doc_id="a.txt",
                content="The API version is 1.0 and supports basic features including authentication and rate limiting.",
            ),
            CorpusDocument(
                doc_id="b.txt",
                content="The API version is 2.0 and supports advanced features including batch processing and webhooks.",
            ),
        ]

        report = await detector.analyze(docs)

        assert len(report.issues) >= 1
        assert report.issues[0].issue_type == IssueType.CONTRADICTION
        assert "a.txt" in report.issues[0].document_ids
        assert "b.txt" in report.issues[0].document_ids

    @pytest.mark.asyncio
    async def test_no_contradiction(self, mock_no_contradiction_response):
        """Test when documents don't contradict."""
        llm = MockLLMProvider(response=mock_no_contradiction_response)
        detector = ContradictionDetector(llm_provider=llm)

        docs = [
            CorpusDocument(
                doc_id="a.txt",
                content="The API version is 1.0 and supports basic features including authentication and rate limiting.",
            ),
            CorpusDocument(
                doc_id="b.txt",
                content="The API version is 1.0 and supports advanced features including batch processing and webhooks.",
            ),
        ]

        report = await detector.analyze(docs)

        assert len(report.issues) == 0

    @pytest.mark.asyncio
    async def test_empty_corpus(self, detector_no_llm):
        """Test empty corpus raises error."""
        with pytest.raises(ValueError, match="empty"):
            await detector_no_llm.analyze([])

    @pytest.mark.asyncio
    async def test_single_document_no_pairs(self, detector_no_llm):
        """Test single document produces no pairs."""
        docs = [CorpusDocument(doc_id="a.txt", content="Unique content here")]

        report = await detector_no_llm.analyze(docs)
        assert len(report.issues) == 0

    @pytest.mark.asyncio
    async def test_pairs_generation_heuristic(self, detector_no_llm):
        """Test that pairs are generated based on shared words."""
        docs = [
            CorpusDocument(
                doc_id="related.txt",
                content="Python programming language is great for machine learning and data science applications",
            ),
            CorpusDocument(
                doc_id="related2.txt",
                content="Python programming language is used for machine learning and data science projects",
            ),
            CorpusDocument(
                doc_id="unrelated.txt",
                content="The weather today is sunny with clear skies and warm temperatures",
            ),
        ]

        pairs = detector_no_llm._generate_pairs(docs)
        # The two Python docs should be paired
        assert len(pairs) >= 1

    @pytest.mark.asyncio
    async def test_summary_generation(self, mock_contradiction_response):
        """Test summary text generation."""
        llm = MockLLMProvider(response=mock_contradiction_response)
        detector = ContradictionDetector(llm_provider=llm)

        docs = [
            CorpusDocument(
                doc_id="a.txt",
                content="The API uses REST architecture for all endpoints including authentication and data processing",
            ),
            CorpusDocument(
                doc_id="b.txt",
                content="The API uses GraphQL architecture for all endpoints including authentication and data processing",
            ),
        ]

        report = await detector.analyze(docs)
        assert (
            "contradiction" in report.summary.lower()
            or "no contradictions" in report.summary.lower()
        )

    @pytest.mark.asyncio
    async def test_health_score_computation(self, detector_no_llm):
        """Test health score computation."""
        # No issues = perfect score
        score = detector_no_llm._compute_health_score(10, 0)
        assert score == 1.0

        # Single doc = perfect score
        score = detector_no_llm._compute_health_score(1, 0)
        assert score == 1.0

        # Some issues = reduced score
        score = detector_no_llm._compute_health_score(10, 5)
        assert score < 1.0

    @pytest.mark.asyncio
    async def test_limits_concurrent_llm_requests(self):
        """Ensure contradiction detection limits concurrent LLM requests."""

        llm = ConcurrencyTrackingLLMProvider()
        detector = ContradictionDetector(
            llm_provider=llm,
            max_pairs=20,
        )

        docs = [
            CorpusDocument(
                doc_id=f"doc{i}.txt",
                content=(
                    "Python programming language supports machine learning "
                    f"applications and data science version {i}"
                ),
            )
            for i in range(8)
        ]

        await detector.analyze(docs)

        assert llm.max_active_calls <= 5
        assert 1 < llm.max_active_calls <= detector.max_concurrency

    @pytest.mark.asyncio
    async def test_warns_when_pairs_are_skipped(self, mock_no_contradiction_response):
        """Pairs above the limit are reported, not passed off as clean."""
        llm = MockLLMProvider(response=mock_no_contradiction_response)
        detector = ContradictionDetector(llm_provider=llm, max_pairs=4)
        docs = _related_documents(5)  # 10 pairs

        report = await detector.analyze(docs)

        assert len(llm.calls) == 4
        assert report.warnings == [
            "contradiction: compared 4 of 10 related document pairs, the limit is 4"
        ]
        assert report.summary == (
            "No contradictions found across 5 documents. "
            "Compared 4 of 10 related document pairs."
        )
        assert report.metadata["pairs_compared"] == 4
        assert report.metadata["total_possible_pairs"] == 10

    @pytest.mark.asyncio
    async def test_summary_with_issues_gives_pairs_compared(
        self, mock_contradiction_response
    ):
        """The number of pairs is given when contradictions are found too."""
        llm = MockLLMProvider(response=mock_contradiction_response)
        detector = ContradictionDetector(llm_provider=llm, max_pairs=2)

        report = await detector.analyze(_related_documents(3))

        assert len(report.issues) == 2
        assert report.summary.endswith("Compared 2 of 3 related document pairs.")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("contradicts", "start"),
        [
            (False, "No contradictions detected in completed comparisons."),
            (True, "Found 2 contradiction(s) across 3 documents."),
        ],
    )
    async def test_summary_does_not_count_a_failed_call_as_compared(
        self,
        contradicts,
        start,
        mock_contradiction_response,
        mock_no_contradiction_response,
    ):
        """A failed call was attempted, so the summary doesn't call it compared."""
        response = (
            mock_contradiction_response
            if contradicts
            else mock_no_contradiction_response
        )

        class FailsOnce(MockLLMProvider):
            async def generate(self, prompt: str, **kwargs) -> str:
                answer = await super().generate(prompt, **kwargs)
                if len(self.calls) == 1:
                    raise RuntimeError("rate limited")
                return answer

        detector = ContradictionDetector(llm_provider=FailsOnce(response=response))
        report = await detector.analyze(_related_documents(3))

        assert report.summary.startswith(start)
        assert report.summary.endswith(
            "Attempted 3 of 3 related document pairs, 1 failed."
        )

    @pytest.mark.asyncio
    async def test_no_warning_at_the_limit(self, mock_no_contradiction_response):
        """A corpus that fits the limit exactly was checked completely."""
        llm = MockLLMProvider(response=mock_no_contradiction_response)
        detector = ContradictionDetector(llm_provider=llm, max_pairs=10)

        report = await detector.analyze(_related_documents(5))

        assert len(llm.calls) == 10
        assert report.warnings == []

    @pytest.mark.parametrize(
        ("left", "right"),
        [
            ("Maximum upload size is 10 MB.", "Maximum upload size is 20 MB."),
            ("Guests may download it.", "Guests may not download it."),
        ],
    )
    async def test_short_policy_reaches_judge(
        self, left, right, mock_contradiction_response
    ):
        llm = MockLLMProvider(mock_contradiction_response)
        docs = [
            CorpusDocument(doc_id="a", content=left),
            CorpusDocument(doc_id="b", content=right),
        ]
        report = await ContradictionDetector(llm).analyze(docs)
        assert len(llm.calls) == 1
        assert report.issues[0].document_ids == ["a", "b"]
        assert report.warnings == []

    async def test_no_candidates_warns_without_calling_judge(self):
        llm = MockLLMProvider()
        docs = [
            CorpusDocument(doc_id="a", content="Maximum upload size is 10 MB."),
            CorpusDocument(
                doc_id="b", content="Upload logs show maximum latency per server."
            ),
        ]
        report = await ContradictionDetector(llm).analyze(docs)
        assert not llm.calls
        assert report.metadata["pairs_compared"] == 0
        assert "no document pairs" in report.warnings[0]
        assert "No contradictions found" not in report.summary

    async def test_existing_comparisons_keep_priority(
        self, mock_no_contradiction_response
    ):
        llm = MockLLMProvider(mock_no_contradiction_response)
        docs = [
            CorpusDocument(doc_id="a", content="Maximum upload size is 10 MB."),
            CorpusDocument(doc_id="b", content="Maximum upload size is 20 MB."),
            *_related_documents(2),
        ]
        report = await ContradictionDetector(llm, max_pairs=1).analyze(docs)
        assert len(llm.calls) == 1
        assert "Every request needs authentication" in llm.calls[0]
        assert report.metadata["total_possible_pairs"] == 2
        assert "compared 1 of 2" in report.warnings[0]

    async def test_single_document_needs_no_comparison(self):
        report = await ContradictionDetector(MockLLMProvider()).analyze(
            _related_documents(1)
        )
        assert report.warnings == []

    async def test_matching_limits_for_different_accounts_do_not_trigger_calls(self):
        docs = [
            CorpusDocument(
                doc_id=str(i), content=f"Maximum upload size for ID{i} is 10 MB."
            )
            for i in range(20)
        ]
        llm = MockLLMProvider()
        report = await ContradictionDetector(llm).analyze(docs)
        assert report.metadata["total_possible_pairs"] == 0
        assert not llm.calls
