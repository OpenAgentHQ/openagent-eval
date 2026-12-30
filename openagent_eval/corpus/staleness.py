"""Staleness detector using timestamp analysis.

Detects outdated documents by analyzing metadata timestamps
and content freshness signals.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from typing import Any

from openagent_eval.corpus.base import BaseCorpusAnalyzer
from openagent_eval.corpus.models import (
    AuditReport,
    CorpusDocument,
    CorpusIssue,
    IssueSeverity,
    IssueType,
)

# Common date patterns in document metadata or content
_DATE_PATTERNS = [
    # ISO 8601 variants
    r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}",
    r"\d{4}-\d{2}-\d{2}",
    # US format
    r"\d{1,2}/\d{1,2}/\d{4}",
    # Written format
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*\s+\d{1,2},?\s+\d{4}",
]

# Labels that mark a date as the document's last update, e.g. "Last updated: ...",
# "updated_at: ...", "lastmod: ...", "Revision date: ...". A separator (: = |) must
# follow the label (a closing quote from a JSON key may sit between), so prose such as
# "We updated the agreement" is not a label.
_UPDATE_LABEL_PATTERN = re.compile(
    r"(?<![A-Za-z_])"
    r"(?:last[\s_-]*(?:updated?|modified|revised|edited)(?:[\s_-]*(?:at|date|on))?"
    r"|lastmod"
    r"|(?:date[\s_-]*)?(?:updated?|modified|revised|edited|revision)(?:[\s_-]*(?:at|date|on))?)"
    r"(?![A-Za-z])[\"'*]*[ \t_-]*[:=|][ \t]*",
    re.IGNORECASE,
)
# How many characters after an update label may hold its date.
_UPDATE_LABEL_WINDOW = 40
# A label's date must be the first thing in its value (optionally quoted or bold).
_LEADING_DATE_PATTERN = re.compile(
    r"[\s\"'*]*(" + "|".join(f"(?:{pattern})" for pattern in _DATE_PATTERNS) + ")"
)


class StalenessDetector(BaseCorpusAnalyzer):
    """Detects outdated documents using timestamp analysis.

    Checks document metadata for timestamps and flags documents
    that are older than a configurable threshold.

    Attributes:
        name: Identifier for this analyzer.
        description: Human-readable description.
    """

    name = "staleness"
    description = "Detects outdated documents using timestamp analysis"

    def __init__(self, staleness_days: int = 365) -> None:
        """Initialize the staleness detector.

        Args:
            staleness_days: Documents older than this many days are flagged.
        """
        self.staleness_days = staleness_days

    async def analyze(
        self,
        documents: list[CorpusDocument],
        **kwargs: Any,
    ) -> AuditReport:
        """Analyze documents for staleness.

        Args:
            documents: List of corpus documents to analyze.
            **kwargs: Additional configuration.

        Returns:
            AuditReport with detected stale documents.

        Raises:
            CorpusAuditError: If analysis fails.
        """
        self.validate_inputs(documents)

        issues: list[CorpusIssue] = []
        now = datetime.now(UTC)
        cutoff = now - timedelta(days=self.staleness_days)

        for doc in documents:
            issue = self._check_document(doc, now, cutoff)
            if issue:
                issues.append(issue)

        health_score = self._compute_health_score(len(documents), len(issues))

        return AuditReport(
            corpus_path="",
            total_documents=len(documents),
            issues=issues,
            health_score=health_score,
            checks_performed=[self.name],
            summary=self._generate_summary(issues, len(documents)),
            metadata={
                "staleness_threshold_days": self.staleness_days,
                "cutoff_date": cutoff.isoformat(),
            },
        )

    def _check_document(
        self,
        doc: CorpusDocument,
        now: datetime,
        cutoff: datetime,
    ) -> CorpusIssue | None:
        """Check a single document for staleness.

        Args:
            doc: Document to check.
            now: Current timestamp.
            cutoff: Staleness cutoff timestamp.

        Returns:
            CorpusIssue if stale, None otherwise.
        """
        # Try to extract timestamp from metadata first
        timestamp = self._extract_timestamp_from_metadata(doc.metadata)

        # Fall back to content-based detection
        if timestamp is None:
            timestamp = self._extract_timestamp_from_content(doc.content)

        if timestamp is None:
            # Cannot determine age — skip (not necessarily stale)
            return None

        if timestamp < cutoff:
            age_days = (now - timestamp).days
            severity = self._compute_severity(age_days)

            return CorpusIssue(
                issue_type=IssueType.STALENESS,
                severity=severity,
                title=f"Document is {age_days} days old",
                description=(
                    f"Document '{doc.doc_id}' was last updated on "
                    f"{timestamp.strftime('%Y-%m-%d')}, which is {age_days} days ago "
                    f"(threshold: {self.staleness_days} days)."
                ),
                document_ids=[doc.doc_id],
                metadata={
                    "last_updated": timestamp.isoformat(),
                    "age_days": age_days,
                    "threshold_days": self.staleness_days,
                },
            )

        return None

    def _extract_timestamp_from_metadata(
        self, metadata: dict[str, Any]
    ) -> datetime | None:
        """Extract timestamp from document metadata.

        Prefer the first valid update or modification timestamp. Fall back to
        generic, creation, or publication dates when no update timestamp parses.

        Args:
            metadata: Document metadata dictionary.

        Returns:
            Parsed datetime or None.
        """
        date_keys = [
            "updated_at",
            "modified_date",
            "last_modified",
            "modified",
            "updated",
            "date_modified",
            "date_updated",
            "date",
            "timestamp",
            "created_at",
            "publish_date",
        ]

        for key in date_keys:
            value = metadata.get(key)
            if value is None:
                continue

            if isinstance(value, datetime):
                if value.tzinfo is None:
                    return value.replace(tzinfo=UTC)
                return value

            if isinstance(value, str):
                parsed = self._parse_date_string(value)
                if parsed:
                    return parsed

            # bool is a subclass of int, but True/False are not timestamps
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                # Assume Unix timestamp
                try:
                    return datetime.fromtimestamp(value, tz=UTC)
                except (OverflowError, OSError, ValueError):
                    continue

        return None

    def _extract_timestamp_from_content(self, content: str) -> datetime | None:
        """Extract the last-update timestamp from document content.

        Only dates labelled as an update (e.g. "Last updated: 2020-01-15")
        in the first 500 characters are used. Unlabelled dates, such as
        "founded on 1998-05-01", say nothing about when the document was
        last updated, so they are ignored.

        Args:
            content: Document text content.

        Returns:
            Parsed datetime or None.
        """
        # Only check first 500 chars for date patterns
        snippet = content[:500]

        for label in _UPDATE_LABEL_PATTERN.finditer(snippet):
            window = snippet[label.end() : label.end() + _UPDATE_LABEL_WINDOW]
            parsed = self._parse_leading_date(self._label_value(window))
            if parsed:
                return parsed

        return None

    @staticmethod
    def _label_value(window: str) -> str:
        """Return the text holding a label's value.

        The value is on the label's own line, or on the next line when the
        label line ends after the separator (e.g. "Last updated:\\n2020-01-15").
        The value is never taken from further down, so a date belonging to
        another field is not used.

        Args:
            window: Text following the label.

        Returns:
            The value text, possibly empty.
        """
        lines = window.split("\n", 2)
        if lines[0].strip() or len(lines) < 2:
            return lines[0]
        return lines[1]

    def _parse_leading_date(self, text: str) -> datetime | None:
        """Parse a date only when it opens the text.

        Args:
            text: A label's value text.

        Returns:
            Parsed datetime or None.
        """
        match = _LEADING_DATE_PATTERN.match(text)
        if not match:
            return None
        return self._parse_date_string(match.group(1))

    def _parse_date_string(self, date_str: str) -> datetime | None:
        """Parse a date string into a datetime object.

        Args:
            date_str: Date string to parse.

        Returns:
            Parsed datetime or None.
        """
        # Normalize timezone format: +00:00 -> +0000
        normalized = re.sub(r"([+-]\d{2}):(\d{2})$", r"\1\2", date_str.strip())

        formats = [
            "%Y-%m-%dT%H:%M:%S.%f%z",
            "%Y-%m-%dT%H:%M:%S.%fZ",
            "%Y-%m-%dT%H:%M:%S%z",
            "%Y-%m-%dT%H:%M:%SZ",
            "%Y-%m-%dT%H:%M:%S.%f",
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%d",
            "%m/%d/%Y",
            "%b %d, %Y",
            "%B %d, %Y",
            "%b %d %Y",
            "%B %d %Y",
        ]

        for fmt in formats:
            try:
                dt = datetime.strptime(normalized, fmt)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=UTC)
                return dt
            except ValueError:
                continue

        return None

    def _compute_severity(self, age_days: int) -> IssueSeverity:
        """Compute severity based on document age.

        Args:
            age_days: Age of the document in days.

        Returns:
            Appropriate severity level.
        """
        if age_days > self.staleness_days * 3:
            return IssueSeverity.CRITICAL
        elif age_days > self.staleness_days * 2:
            return IssueSeverity.HIGH
        elif age_days > self.staleness_days:
            return IssueSeverity.MEDIUM
        else:
            return IssueSeverity.LOW

    def _compute_health_score(self, num_docs: int, num_issues: int) -> float:
        """Compute health score based on staleness.

        Args:
            num_docs: Number of documents.
            num_issues: Number of stale documents.

        Returns:
            Health score between 0.0 and 1.0.
        """
        if num_docs == 0:
            return 1.0

        ratio = num_issues / num_docs
        return max(1.0 - ratio, 0.0)

    def _generate_summary(self, issues: list[CorpusIssue], num_docs: int) -> str:
        """Generate a human-readable summary.

        Args:
            issues: Detected issues.
            num_docs: Number of documents analyzed.

        Returns:
            Summary string.
        """
        if not issues:
            return f"No stale documents found across {num_docs} documents."

        critical = sum(1 for i in issues if i.severity == IssueSeverity.CRITICAL)
        high = sum(1 for i in issues if i.severity == IssueSeverity.HIGH)
        medium = sum(1 for i in issues if i.severity == IssueSeverity.MEDIUM)

        parts = [f"Found {len(issues)} stale document(s) across {num_docs} documents."]
        if critical:
            parts.append(f"{critical} critical (very old).")
        if high:
            parts.append(f"{high} high.")
        if medium:
            parts.append(f"{medium} medium.")

        return " ".join(parts)
