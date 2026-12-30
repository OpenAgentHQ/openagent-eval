"""Corpus auditor orchestrator.

Runs all configured corpus analyzers and aggregates their results
into a single AuditReport.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from openagent_eval.corpus.contradiction import ContradictionDetector
from openagent_eval.corpus.coverage import CoverageAnalyzer
from openagent_eval.corpus.duplicates import DuplicateDetector
from openagent_eval.corpus.models import (
    AuditReport,
    CorpusDocument,
    CorpusIssue,
    IssueSeverity,
)
from openagent_eval.corpus.staleness import StalenessDetector
from openagent_eval.exceptions.corpus import (
    CorpusAuditError,
    CorpusNotFoundError,
    CorpusValidationError,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from openagent_eval.corpus.base import BaseCorpusAnalyzer

# Supported file extensions for document loading
_SUPPORTED_EXTENSIONS = {".txt", ".md", ".rst", ".html", ".json", ".jsonl"}
# Line numbers listed in the warning about skipped JSONL lines
_MAX_SHOWN_LINES = 5


class CorpusAuditor:
    """Orchestrates corpus health auditing.

    Loads documents from a path, runs configured analyzers, and
    produces a unified AuditReport.

    Example:
        ```python
        auditor = CorpusAuditor(
            llm_provider=openai_provider,
            checks=["contradiction", "staleness"],
        )
        report = await auditor.audit("./knowledge_base/")
        print(report.health_score)
        ```
    """

    def __init__(
        self,
        llm_provider: Any | None = None,
        checks: list[str] | None = None,
        staleness_days: int = 365,
        similarity_threshold: float = 0.92,
        embedding_model: str = "all-MiniLM-L6-v2",
        max_documents: int = 1000,
    ) -> None:
        """Initialize the corpus auditor.

        Args:
            llm_provider: LLM provider for contradiction detection.
            checks: List of checks to perform (None = all).
            staleness_days: Days threshold for staleness detection.
            similarity_threshold: Similarity threshold for duplicate detection.
            embedding_model: Embedding model for duplicate/coverage detection.
            max_documents: Maximum documents to load.
        """

        if staleness_days < 1:
            raise CorpusValidationError(
                message=f"staleness_days must be at least 1, got {staleness_days}"
            )
        if not 0.0 <= similarity_threshold <= 1.0:
            raise CorpusValidationError(
                message=f"similarity_threshold must be between 0.0 and 1.0, got {similarity_threshold}"
            )
        if max_documents < 1:
            raise CorpusValidationError(
                message=f"max_documents must be at least 1, got {max_documents}"
            )
        self.llm_provider = llm_provider
        self.checks = checks
        self.staleness_days = staleness_days
        self.similarity_threshold = similarity_threshold
        self.embedding_model = embedding_model
        self.max_documents = max_documents

    async def audit(
        self,
        corpus_path: str,
        progress_callback: Callable[[str, int, int], None] | None = None,
    ) -> AuditReport:
        """Run a full corpus audit.

        Args:
            corpus_path: Path to the corpus directory or file.
            progress_callback: Optional callback for reporting audit progress.

        Returns:
            AuditReport with all detected issues.

        Raises:
            CorpusNotFoundError: If corpus path doesn't exist.
            CorpusAuditError: If audit process fails.
        """
        path = Path(corpus_path)

        if not path.exists():
            raise CorpusNotFoundError(corpus_path=corpus_path)

        # Build analyzer list
        analyzers = self._build_analyzers()
        total_steps = len(analyzers) + 1

        if progress_callback:
            progress_callback("Scanning documents...", 0, total_steps)

        # Load documents
        warnings: list[str] = []
        documents = self._load_documents(path, warnings)

        if not documents:
            raise CorpusValidationError(
                message=f"No readable documents found at {corpus_path}",
                corpus_path=corpus_path,
                validation_errors=warnings,
            )

        # Run analyzers
        reports: list[AuditReport] = []
        for i, analyzer in enumerate(analyzers):
            if progress_callback:
                progress_callback(f"Running: {analyzer.name}", i + 1, total_steps)
            try:
                report = await analyzer.analyze(documents)
                reports.append(report)
            except CorpusAuditError:
                raise
            except Exception as e:
                raise CorpusAuditError(
                    message=f"Analyzer '{analyzer.name}' failed: {e}",
                    corpus_path=corpus_path,
                    analyzer_name=analyzer.name,
                    original_error=e,
                ) from e

        if progress_callback:
            progress_callback("Audit complete!", total_steps, total_steps)

        # Merge reports
        return self._merge_reports(reports, corpus_path, len(documents), warnings)

    def _build_analyzers(self) -> list[BaseCorpusAnalyzer]:
        """Build the list of analyzers based on configuration.

        Returns:
            List of configured analyzer instances.
        """
        all_analyzers: dict[str, BaseCorpusAnalyzer] = {
            "contradiction": ContradictionDetector(
                llm_provider=self.llm_provider,
            ),
            "staleness": StalenessDetector(
                staleness_days=self.staleness_days,
            ),
            "duplicate": DuplicateDetector(
                similarity_threshold=self.similarity_threshold,
                embedding_model=self.embedding_model,
            ),
            "coverage": CoverageAnalyzer(
                embedding_model=self.embedding_model,
            ),
        }

        if self.checks is None:
            return list(all_analyzers.values())

        unknown = [name for name in self.checks if name not in all_analyzers]
        if unknown:
            valid = sorted(all_analyzers)
            raise CorpusValidationError(
                message=(
                    f"Unknown corpus check(s): {', '.join(unknown)}. "
                    f"Valid checks are: {', '.join(valid)}."
                ),
                validation_errors=[f"unrecognized check: {name}" for name in unknown],
            )

        return [all_analyzers[name] for name in self.checks]

    def _load_documents(
        self, path: Path, warnings: list[str] | None = None
    ) -> list[CorpusDocument]:
        """Load at most ``max_documents`` documents from a directory or file.

        Args:
            path: Path to corpus directory or file.
            warnings: Optional list that gets a message for skipped JSONL lines
                and for documents left out by ``max_documents``.

        Returns:
            List of CorpusDocument instances.
        """
        warnings = warnings if warnings is not None else []
        documents: list[CorpusDocument] = []
        total = 0
        # Documents over the limit are read too, but only counted (#660).
        for document in self._iter_documents(path, warnings):
            total += 1
            if total <= self.max_documents:
                documents.append(document)

        if total > self.max_documents:
            warnings.append(
                f"audited {len(documents)} of {total} documents, "
                f"the limit is {self.max_documents} (max_documents)"
            )
        return documents

    def _iter_documents(
        self, path: Path, warnings: list[str]
    ) -> Iterator[CorpusDocument]:
        """Yield every document of a directory or single file.

        Args:
            path: Path to corpus directory or file.
            warnings: Gets a message for skipped JSONL lines.

        Yields:
            CorpusDocument instances, in the sorted order of their files.
        """
        if path.is_file():
            extension = path.suffix.lower()
            if extension not in _SUPPORTED_EXTENSIONS:
                supported = ", ".join(sorted(_SUPPORTED_EXTENSIONS))
                file_type = extension or "(no extension)"
                raise CorpusValidationError(
                    message=(
                        f"Unsupported file type: {file_type}. "
                        f"Supported file types: {supported}."
                    ),
                    corpus_path=str(path),
                    validation_errors=[f"unsupported file type: {file_type}"],
                )
            files = [path]
        else:
            files = sorted(path.rglob("*"))

        for file_path in files:
            extension = file_path.suffix.lower()
            if not file_path.is_file() or extension not in _SUPPORTED_EXTENSIONS:
                continue
            if extension == ".jsonl":
                yield from self._iter_jsonl_documents(file_path, warnings)
            elif doc := self._load_single_file(file_path):
                yield doc

    def _load_single_file(self, file_path: Path) -> CorpusDocument | None:
        """Load a single file as a CorpusDocument.

        Args:
            file_path: Path to the file.

        Returns:
            CorpusDocument or None if loading fails.
        """
        try:
            content = file_path.read_text(encoding="utf-8", errors="ignore")
            if not content.strip():
                return None

            # Use relative path as doc_id
            doc_id = str(file_path)

            return CorpusDocument(
                doc_id=doc_id,
                content=content,
                metadata={
                    "filename": file_path.name,
                    "extension": file_path.suffix,
                    "size_bytes": file_path.stat().st_size,
                },
            )
        except (OSError, UnicodeDecodeError):
            return None

    def _iter_jsonl_documents(
        self, file_path: Path, warnings: list[str]
    ) -> Iterator[CorpusDocument]:
        """Yield one CorpusDocument per JSON object in a JSONL file.

        Args:
            file_path: Path to the JSONL file.
            warnings: Gets one message with the lines that were skipped because
                they are not JSON objects.

        Yields:
            CorpusDocument instances (one per line).
        """
        try:
            text = file_path.read_text(encoding="utf-8", errors="ignore")
        except (OSError, UnicodeDecodeError):
            return

        skipped: list[int] = []
        for line_num, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError:
                record = None
            if not isinstance(record, dict):
                skipped.append(line_num)
                continue
            yield CorpusDocument(
                doc_id=f"{file_path}:L{line_num}",
                content=stripped,
                metadata={
                    "filename": file_path.name,
                    "extension": ".jsonl",
                    "line_number": line_num,
                },
            )

        if skipped:
            shown = ", ".join(map(str, skipped[:_MAX_SHOWN_LINES]))
            more = ", ..." if len(skipped) > _MAX_SHOWN_LINES else ""
            warnings.append(
                f"{file_path}: skipped {len(skipped)} line(s) that are not "
                f"JSON objects (line {shown}{more})"
            )

    def _merge_reports(
        self,
        reports: list[AuditReport],
        corpus_path: str,
        total_documents: int,
        load_warnings: list[str],
    ) -> AuditReport:
        """Merge multiple analyzer reports into one.

        Args:
            reports: List of individual analyzer reports.
            corpus_path: Original corpus path.
            total_documents: Total number of documents.
            load_warnings: Problems found while loading the documents.

        Returns:
            Merged AuditReport.
        """
        all_issues: list[CorpusIssue] = []
        all_checks: list[str] = []
        all_metadata: dict[str, Any] = {}

        skipped = {k: v for r in reports for k, v in r.skipped_checks.items()}
        performed = [r for r in reports if not r.skipped_checks]
        if not performed:
            reasons = "; ".join(f"{k}: {v}" for k, v in skipped.items())
            raise CorpusAuditError(
                message=f"No checks could run. {reasons}", corpus_path=corpus_path
            )

        for report in reports:
            all_issues.extend(report.issues)
            all_checks.extend(report.checks_performed)
            all_metadata.update(report.metadata)

        # Average the checks that ran: a skipped check says nothing about health
        avg_score = sum(r.health_score for r in performed) / len(performed)

        # Build summary
        summary = self._build_summary(all_issues, total_documents, len(performed))

        return AuditReport(
            corpus_path=corpus_path,
            total_documents=total_documents,
            issues=all_issues,
            health_score=round(avg_score, 3),
            checks_performed=all_checks,
            skipped_checks=skipped,
            warnings=[*load_warnings, *(w for r in reports for w in r.warnings)],
            summary=summary,
            metadata=all_metadata,
        )

    def _build_summary(
        self,
        issues: list[CorpusIssue],
        num_docs: int,
        num_checks: int,
    ) -> str:
        """Build a high-level summary.

        Args:
            issues: All detected issues.
            num_docs: Number of documents.
            num_checks: Number of checks performed.

        Returns:
            Summary string.
        """
        checks = f"{num_checks} check{'' if num_checks == 1 else 's'}"
        if not issues:
            return (
                f"Corpus audit complete: {num_docs} documents analyzed "
                f"across {checks}. No issues found."
            )

        by_severity: dict[IssueSeverity, int] = {}
        for issue in issues:
            by_severity[issue.severity] = by_severity.get(issue.severity, 0) + 1

        parts = [
            f"Corpus audit complete: {num_docs} documents analyzed "
            f"across {checks}. Found {len(issues)} issue(s)."
        ]

        for severity in [
            IssueSeverity.CRITICAL,
            IssueSeverity.HIGH,
            IssueSeverity.MEDIUM,
            IssueSeverity.LOW,
        ]:
            count = by_severity.get(severity, 0)
            if count:
                parts.append(f"  - {severity.value}: {count}")

        return " ".join(parts)
