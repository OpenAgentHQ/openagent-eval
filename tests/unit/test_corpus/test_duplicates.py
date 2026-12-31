"""Duplicate detection with fake embeddings, so no model is downloaded."""

from __future__ import annotations

import sys
from unittest.mock import MagicMock, patch

import pytest

from openagent_eval.corpus.duplicates import DuplicateDetector
from openagent_eval.corpus.models import AuditReport, CorpusDocument, IssueSeverity

np = pytest.importorskip("numpy")

PREFIX = "A" * 5100


async def _analyze(*contents: str) -> AuditReport:
    """Audit documents whose embeddings are all the same."""
    fake = MagicMock()
    fake.SentenceTransformer.return_value.encode.side_effect = lambda texts, **_: (
        np.array([[1.0, 0.0]] * len(texts))
    )
    docs = [
        CorpusDocument(doc_id=f"{i}.txt", content=content)
        for i, content in enumerate(contents)
    ]
    with patch.dict(sys.modules, {"sentence_transformers": fake}):
        return await DuplicateDetector().analyze(docs)


@pytest.mark.parametrize("content", ["Refunds take 14 days.", PREFIX + " the end"])
async def test_same_content_is_an_exact_duplicate(content: str) -> None:
    report = await _analyze(content, content)

    (issue,) = report.issues
    assert issue.title == "Exact duplicate: 0.txt & 1.txt"
    assert issue.severity is IssueSeverity.LOW
    assert issue.metadata["is_exact"] is True


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (PREFIX + " ending one", PREFIX + " ending two"),  # differ after 5000 chars
        ("Refunds take 14 days.", "Refunds take 30 days."),
    ],
)
async def test_different_content_is_a_divergent_duplicate(
    first: str, second: str
) -> None:
    report = await _analyze(first, second)

    (issue,) = report.issues
    assert issue.title == "Divergent duplicate: 0.txt & 1.txt"
    assert issue.severity is IssueSeverity.MEDIUM
    assert issue.metadata["is_exact"] is False
    assert "exact copy" not in issue.description


async def test_summary_counts_both_kinds() -> None:
    report = await _analyze("same", "same", "other")

    assert "1 exact duplicate(s)" in report.summary
    assert "2 divergent duplicate(s)" in report.summary


async def test_one_document_skips_duplicate_detection_without_loading_model() -> None:
    detector = DuplicateDetector()
    with patch.object(detector, "_get_embedder") as get_embedder:
        report = await detector.analyze([CorpusDocument(doc_id="one", content="Hello")])

    get_embedder.assert_not_called()
    assert report.checks_performed == []
    assert "at least 2 documents" in report.skipped_checks["duplicate"]
