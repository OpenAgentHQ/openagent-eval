"""Tests for the corpus coverage analyzer."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import pytest

from openagent_eval.corpus.coverage import CoverageAnalyzer
from openagent_eval.corpus.models import CorpusDocument, IssueSeverity, IssueType

if TYPE_CHECKING:
    import numpy as np


class FakeEmbedder:
    """Give each runbook entry the same vector regardless of input order."""

    def __init__(self, vectors: dict[str, tuple[int, int]]) -> None:
        self.vectors = vectors

    def encode(
        self, contents: list[str], *, show_progress_bar: bool = False
    ) -> np.typing.NDArray[np.float64]:
        import numpy as np

        return np.array([self.vectors[text] for text in contents], dtype=float)


@pytest.fixture
def fake_package(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Replace sentence_transformers so tests never download a model."""
    package = MagicMock()
    monkeypatch.setitem(sys.modules, "sentence_transformers", package)
    return package


@pytest.fixture
def runbook(fake_package: MagicMock) -> dict[str, CorpusDocument]:
    """Provide retry and trace documents with fixed embeddings for both topics."""
    pytest.importorskip("numpy")
    pytest.importorskip("sklearn.cluster")

    entries = [
        ("A", "Retry a job", (1, 1)),
        ("B", "Rerun a build", (1, 3)),
        ("C", "Retry limit. A failed job may be retried once.", (1, 2)),
        ("D", "Save a trace", (8, 4)),
        ("E", "Open a trace", (8, 2)),
        ("F", "Investigate a trace. Open the Playwright trace viewer.", (8, 3)),
    ]
    vectors = {text: point for _, text, point in entries}
    fake_package.SentenceTransformer.return_value = FakeEmbedder(vectors)
    return {
        doc_id: CorpusDocument(doc_id=doc_id, content=text)
        for doc_id, text, _ in entries
    }


class TestCoverageAnalyzer:
    """Tests for CoverageAnalyzer."""

    @pytest.mark.asyncio
    async def test_too_few_documents_skips_model_loading(
        self, fake_package: MagicMock
    ) -> None:
        """Return an empty topic report without loading the embedding model."""
        analyzer = CoverageAnalyzer(min_cluster_size=2)
        documents = [CorpusDocument(doc_id="A", content="Retry a job")]

        report = await analyzer.analyze(documents)

        assert report.total_documents == 1
        assert report.metadata["num_topics"] == 0
        assert report.metadata["clusters"] == []
        assert report.issues == []
        assert report.health_score == 1.0
        fake_package.SentenceTransformer.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("min_cluster_size", "count"), [(2, 2), (2, 3), (3, 5)])
    async def test_corpus_too_small_for_two_topics_has_no_gaps(
        self, runbook: dict[str, CorpusDocument], min_cluster_size: int, count: int
    ) -> None:
        """Two clusters can't both reach the minimum, so the check is skipped."""
        documents = list(runbook.values())[:count]

        report = await CoverageAnalyzer(min_cluster_size=min_cluster_size).analyze(
            documents
        )

        assert report.issues == []
        assert report.health_score == 1.0
        assert report.checks_performed == []
        assert report.skipped_checks == {
            "coverage": f"It needs at least {2 * min_cluster_size} documents, "
            f"the corpus has {count}"
        }

    @pytest.mark.asyncio
    async def test_identical_documents_form_one_topic(
        self, runbook: dict[str, CorpusDocument]
    ) -> None:
        """Skip empty clusters when all four documents share an embedding."""
        from sklearn.exceptions import ConvergenceWarning

        documents = [
            CorpusDocument(doc_id=doc_id, content=runbook["A"].content)
            for doc_id in ("A", "B", "C", "D")
        ]

        with pytest.warns(ConvergenceWarning, match="Number of distinct clusters"):
            report = await CoverageAnalyzer().analyze(documents)

        assert report.metadata["num_topics"] == 1
        (cluster,) = report.metadata["clusters"]
        assert cluster["size"] == 4
        assert cluster["document_ids"] == ["A", "B", "C", "D"]
        assert cluster["representative_doc_id"] in cluster["document_ids"]
        assert report.issues == []
        assert report.health_score == 1.0

    @pytest.mark.asyncio
    async def test_well_covered_topics_select_documents_nearest_centroids(
        self, runbook: dict[str, CorpusDocument]
    ) -> None:
        """Each topic takes its name from the document closest to its centre."""
        # Interleave topics so C and F occupy different positions in their groups.
        documents = [runbook[doc_id] for doc_id in ("A", "D", "C", "E", "B", "F")]

        report = await CoverageAnalyzer(min_cluster_size=2).analyze(documents)

        assert report.metadata["num_topics"] == 2
        clusters = report.metadata["clusters"]
        assert len(clusters) == 2
        by_representative = {c["representative_doc_id"]: c for c in clusters}
        assert set(by_representative) == {"C", "F"}
        assert set(by_representative["C"]["document_ids"]) == {"A", "B", "C"}
        assert by_representative["C"]["topic"] == "Retry limit"
        assert set(by_representative["F"]["document_ids"]) == {"D", "E", "F"}
        assert by_representative["F"]["topic"] == "Investigate a trace"
        assert report.issues == []
        assert report.health_score == 1.0

    @pytest.mark.asyncio
    async def test_single_document_topic_reports_coverage_gap(
        self, runbook: dict[str, CorpusDocument]
    ) -> None:
        """Only the trace topic falls below the two-document minimum."""
        documents = [runbook[doc_id] for doc_id in ("A", "D", "C", "B")]

        report = await CoverageAnalyzer(min_cluster_size=2).analyze(documents)

        assert report.metadata["num_topics"] == 2
        assert len(report.issues) == 1
        gap = report.issues[0]
        assert gap.issue_type == IssueType.COVERAGE_GAP
        assert gap.severity == IssueSeverity.LOW
        assert gap.document_ids == ["D"]
        assert gap.metadata["topic"] == "Save a trace"
        assert gap.metadata["document_count"] == 1
        assert "Save a trace" in gap.description

        clusters = {c["cluster_id"]: c for c in report.metadata["clusters"]}
        assert sorted(c["size"] for c in clusters.values()) == [1, 3]
        gap_cluster = clusters[gap.metadata["cluster_id"]]
        assert gap_cluster["document_ids"] == gap.document_ids

        # One of two topics has a gap, so half the maximum 0.30 penalty applies.
        assert report.health_score == pytest.approx(0.85)

    @pytest.mark.asyncio
    async def test_topic_at_min_cluster_size_has_no_coverage_gap(
        self, runbook: dict[str, CorpusDocument]
    ) -> None:
        """Adding E to D brings the trace topic exactly to the minimum."""
        documents = [runbook[doc_id] for doc_id in ("A", "D", "C", "E", "B")]

        report = await CoverageAnalyzer(min_cluster_size=2).analyze(documents)

        clusters = sorted(report.metadata["clusters"], key=lambda c: c["size"])
        assert [c["size"] for c in clusters] == [2, 3]
        assert set(clusters[0]["document_ids"]) == {"D", "E"}
        assert report.issues == []
        assert report.health_score == 1.0

    @pytest.mark.asyncio
    async def test_custom_min_cluster_size_flags_two_document_topic(
        self, runbook: dict[str, CorpusDocument]
    ) -> None:
        """Raising the minimum to three makes the two trace documents a gap."""
        documents = [runbook[doc_id] for doc_id in ("A", "D", "C", "E", "B")]
        documents.append(CorpusDocument(doc_id="G", content=runbook["A"].content))

        report = await CoverageAnalyzer(min_cluster_size=3).analyze(documents)

        assert report.metadata["num_topics"] == 2
        assert len(report.issues) == 1
        gap = report.issues[0]
        assert gap.issue_type == IssueType.COVERAGE_GAP
        assert set(gap.document_ids) == {"D", "E"}
        assert gap.metadata["document_count"] == 2
        assert report.health_score == pytest.approx(0.85)
