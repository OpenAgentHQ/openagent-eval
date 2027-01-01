"""Tests for staleness detector."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from openagent_eval.corpus import staleness as staleness_module
from openagent_eval.corpus.models import CorpusDocument, IssueSeverity, IssueType
from openagent_eval.corpus.staleness import StalenessDetector


@pytest.fixture
def frozen_clock(monkeypatch):
    """Pin the analyzer's clock to December 27, 2026 for tests with fixed dates."""

    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 27, tzinfo=UTC)

    monkeypatch.setattr(staleness_module, "datetime", FrozenDatetime)


class TestStalenessDetector:
    """Tests for StalenessDetector."""

    @pytest.fixture
    def detector(self):
        """Create a staleness detector with 365-day threshold."""
        return StalenessDetector(staleness_days=365)

    @pytest.fixture
    def recent_doc(self):
        """Create a recently updated document."""
        return CorpusDocument(
            doc_id="recent.txt",
            content="Recently updated content.",
            metadata={"updated_at": datetime.now(UTC).isoformat()},
        )

    @pytest.fixture
    def stale_doc(self):
        """Create a stale document."""
        old_date = datetime.now(UTC) - timedelta(days=500)
        return CorpusDocument(
            doc_id="stale.txt",
            content="Old content.",
            metadata={"updated_at": old_date.isoformat()},
        )

    @pytest.mark.asyncio
    async def test_no_issues_for_recent_documents(self, detector, recent_doc):
        """Test that recent documents don't generate issues."""
        report = await detector.analyze([recent_doc])

        assert len(report.issues) == 0
        assert report.health_score == 1.0

    @pytest.mark.asyncio
    async def test_detects_stale_documents(self, detector, stale_doc):
        """Test that stale documents are detected."""
        report = await detector.analyze([stale_doc])

        assert len(report.issues) == 1
        assert report.issues[0].issue_type == IssueType.STALENESS
        assert report.issues[0].severity in (
            IssueSeverity.MEDIUM,
            IssueSeverity.HIGH,
            IssueSeverity.CRITICAL,
        )
        assert "stale.txt" in report.issues[0].document_ids

    @pytest.mark.asyncio
    async def test_naive_metadata_datetime_is_treated_as_utc(self, detector):
        """Test that naive metadata datetimes do not fail UTC comparisons."""
        doc = CorpusDocument(
            doc_id="naive.txt",
            content="Old content.",
            metadata={"last_modified": datetime(2020, 1, 15)},
        )

        report = await detector.analyze([doc])

        assert len(report.issues) == 1
        assert report.issues[0].metadata["last_updated"].endswith("+00:00")

    @pytest.mark.asyncio
    async def test_out_of_range_numeric_timestamp_is_ignored(self, detector):
        """Test that an out-of-range numeric timestamp does not abort the audit."""
        bad_doc = CorpusDocument(
            doc_id="bad.txt",
            content="x",
            metadata={"updated_at": 1e20},
        )
        stale = CorpusDocument(
            doc_id="stale.txt",
            content="Old content.",
            metadata={"last_modified": datetime(2020, 1, 15)},
        )

        report = await detector.analyze([bad_doc, stale])

        assert len(report.issues) == 1
        assert report.issues[0].document_ids == ["stale.txt"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("value", [True, False])
    async def test_boolean_timestamp_is_ignored(self, detector, value):
        """Test that a boolean metadata timestamp is not read as a Unix timestamp."""
        doc = CorpusDocument(
            doc_id="b.txt",
            content="hi",
            metadata={"updated_at": value},
        )

        report = await detector.analyze([doc])

        assert report.issues == []

    @pytest.mark.asyncio
    async def test_numeric_timestamp_is_still_used(self, detector):
        """Test that a valid numeric Unix timestamp still marks an old document stale."""
        doc = CorpusDocument(
            doc_id="old.txt",
            content="x",
            metadata={"updated_at": 1579046400},  # 2020-01-15
        )

        report = await detector.analyze([doc])

        assert len(report.issues) == 1
        assert report.issues[0].document_ids == ["old.txt"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("generic_key", "update_key"),
        [
            ("date", "modified"),
            ("created_at", "updated"),
            ("timestamp", "date_modified"),
            ("publish_date", "date_updated"),
        ],
    )
    async def test_update_metadata_precedes_generic_dates(
        self, detector, frozen_clock, generic_key, update_key
    ):
        """The update field wins even when the generic date is more recent."""
        old, recent = "2020-01-15", "2026-12-20"
        docs = [
            CorpusDocument(
                doc_id="fresh.txt",
                content="Body.",
                metadata={generic_key: old, update_key: recent},
            ),
            CorpusDocument(
                doc_id="stale.txt",
                content="Body.",
                metadata={generic_key: recent, update_key: old},
            ),
        ]

        report = await detector.analyze(docs)

        assert [issue.document_ids for issue in report.issues] == [["stale.txt"]]

    @pytest.mark.asyncio
    async def test_invalid_update_falls_back_to_generic_date(
        self, detector, frozen_clock
    ):
        """An unreadable modification date must not hide a valid creation date."""
        doc = CorpusDocument(
            doc_id="old.txt",
            content="Body.",
            metadata={"modified": "not-a-date", "created_at": "2020-01-15"},
        )

        report = await detector.analyze([doc])

        assert len(report.issues) == 1
        assert report.issues[0].metadata["last_updated"].startswith("2020-01-15")

    @pytest.mark.asyncio
    async def test_health_score_decreases_with_staleness(
        self, detector, recent_doc, stale_doc
    ):
        """Test health score decreases with more stale documents."""
        # All recent = perfect score
        report = await detector.analyze([recent_doc])
        assert report.health_score == 1.0

        # Mix of recent and stale
        report = await detector.analyze([recent_doc, stale_doc, stale_doc])
        assert report.health_score < 1.0

    @pytest.mark.asyncio
    async def test_empty_corpus(self, detector):
        """Test handling of empty corpus."""
        with pytest.raises(ValueError, match="empty"):
            await detector.analyze([])

    @pytest.mark.asyncio
    async def test_no_metadata_skips_document(self, detector):
        """Test documents without timestamps are skipped."""
        doc = CorpusDocument(
            doc_id="no_date.txt",
            content="Content without any date information.",
        )

        report = await detector.analyze([doc])
        assert len(report.issues) == 0

    @pytest.mark.asyncio
    async def test_content_date_extraction(self, detector):
        """Test extracting dates from document content."""
        doc = CorpusDocument(
            doc_id="content_date.txt",
            content="Last updated: 2020-01-15. This is old content.",
        )

        report = await detector.analyze([doc])
        # Should detect the 2020 date as stale
        assert len(report.issues) == 1

    @pytest.mark.asyncio
    async def test_historical_date_without_update_label_is_ignored(self, detector):
        """Test that an unlabelled historical date does not mark a document stale."""
        doc = CorpusDocument(
            doc_id="d",
            content="Acme was founded on 1998-05-01.",
        )

        report = await detector.analyze([doc])

        assert len(report.issues) == 0

    @pytest.mark.asyncio
    async def test_labelled_update_date_takes_priority_over_other_dates(self, detector):
        """Test that the 'Last updated' date is used rather than an earlier date."""
        recent = (datetime.now(UTC) - timedelta(days=10)).strftime("%Y-%m-%d")
        doc = CorpusDocument(
            doc_id="d",
            content=f"Acme was founded on 1998-05-01.\nLast updated: {recent}",
        )

        report = await detector.analyze([doc])
        assert len(report.issues) == 0

        stale = CorpusDocument(
            doc_id="s",
            content="Acme was founded on 2024-03-01.\nLast updated: 2020-01-15",
        )
        report = await detector.analyze([stale])

        assert len(report.issues) == 1
        assert report.issues[0].metadata["last_updated"].startswith("2020-01-15")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "content",
        [
            "updated_at: 2020-01-15",
            "updatedAt: 2020-01-15",
            "date_modified: 2020-01-15",
            "lastmod: 2020-01-15",
            "Last update: 2020-01-15",
            "Revision date: 2020-01-15",
            "last_updated_at: 2020-01-15",
            "last_modified_at: 2020-01-15",
            "lastModifiedAt: 2020-01-15",
            "Last updated:\n2020-01-15",
            '{"updated_at": "2020-01-15"}',
        ],
    )
    async def test_common_update_labels_are_detected(self, detector, content):
        """Test that common metadata-style update labels are recognised."""
        report = await detector.analyze([CorpusDocument(doc_id="d", content=content)])

        assert len(report.issues) == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "content",
        [
            "**Last updated**: 2020-01-15",
            "**Last updated:** 2020-01-15",
        ],
    )
    async def test_markdown_bold_update_labels_are_detected(self, detector, content):
        """Test that bold Markdown around an update label is accepted."""
        report = await detector.analyze([CorpusDocument(doc_id="d", content=content)])

        assert len(report.issues) == 1

    @pytest.mark.parametrize(
        "content",
        [
            '{"updated_at": null, "published": "2020-01-15"}',
            "Last updated:\nPublished: 2020-01-15",
            "Last updated: unknown, published 2020-01-15",
            "not_updated: 2020-01-15",
            '{"updated": true, "date": "2020-01-15"}',
        ],
    )
    async def test_label_without_its_own_date_takes_no_date(self, detector, content):
        """Test that a date belonging to another field is never used for a label."""
        report = await detector.analyze([CorpusDocument(doc_id="d", content=content)])

        assert len(report.issues) == 0

    @pytest.mark.asyncio
    async def test_prose_update_word_is_not_a_label(self, detector, frozen_clock):
        """Test that 'updated' in a sentence does not pick up a later date."""
        content = "We updated the 1998-05-01 agreement.\nLast updated: 2026-12-20"
        report = await detector.analyze([CorpusDocument(doc_id="d", content=content)])

        assert len(report.issues) == 0

    @pytest.mark.asyncio
    async def test_label_date_wins_over_later_iso_date(self, detector, frozen_clock):
        """Test that the date nearest the label is used, whatever its format."""
        content = "Last updated: Dec 20, 2026, replaces 2019-01-02"
        report = await detector.analyze([CorpusDocument(doc_id="d", content=content)])

        assert len(report.issues) == 0

    @pytest.mark.asyncio
    async def test_custom_threshold(self):
        """Test custom staleness threshold."""
        detector = StalenessDetector(staleness_days=30)

        # 60 days old = stale with 30-day threshold
        old_date = datetime.now(UTC) - timedelta(days=60)
        doc = CorpusDocument(
            doc_id="doc.txt",
            content="Content",
            metadata={"updated_at": old_date.isoformat()},
        )

        report = await detector.analyze([doc])
        assert len(report.issues) == 1

    @pytest.mark.asyncio
    async def test_summary_generation(self, detector, recent_doc, stale_doc):
        """Test summary text generation."""
        report = await detector.analyze([recent_doc, stale_doc])
        assert "stale" in report.summary.lower()

    @pytest.mark.asyncio
    async def test_metadata_in_report(self, detector, stale_doc):
        """Test that report metadata is populated."""
        report = await detector.analyze([stale_doc])

        assert "staleness_threshold_days" in report.metadata
        assert "cutoff_date" in report.metadata
        assert report.metadata["staleness_threshold_days"] == 365
