"""Contradiction detector using LLM-as-Judge.

Detects cross-document contradictions by comparing document pairs
using an LLM to determine if they present incompatible information.
"""

from __future__ import annotations

import asyncio
from typing import Any

from openagent_eval.corpus.base import BaseCorpusAnalyzer
from openagent_eval.corpus.models import (
    AuditReport,
    CorpusDocument,
    CorpusIssue,
    IssueSeverity,
    IssueType,
)
from openagent_eval.exceptions.corpus import CorpusAuditError

# Maximum content length sent to LLM per document (chars)
_MAX_DOC_CHARS = 2000

# Prompt template for contradiction detection
_CONTRADICTION_PROMPT = """You are a document analysis expert. Compare the following two documents and determine if they contain contradictory information about the same topic.

Document A (ID: {doc_a_id}):
{doc_a_content}

Document B (ID: {doc_b_id}):
{doc_b_content}

Answer with ONLY a JSON object in this exact format:
{{
    "contradicts": true/false,
    "confidence": 0.0 to 1.0,
    "topic": "the topic being discussed",
    "explanation": "brief explanation of the contradiction or why they don't contradict"
}}"""


def _policy_change(left: set[str], right: set[str]) -> bool:
    """Limit extra calls to near matches with a changed number or negation."""
    removed, added = left - right, right - left
    if len(removed) > 1 or len(added) > 1:
        return False
    if (removed | added) & {"no", "not", "never"}:
        return True
    return any(w[0].isdigit() for w in removed) and any(w[0].isdigit() for w in added)


class ContradictionDetector(BaseCorpusAnalyzer):
    """Detects cross-document contradictions using LLM-as-Judge.

    Compares document pairs and uses an LLM to determine if they
    present incompatible information about the same topic.

    Attributes:
        name: Identifier for this analyzer.
        description: Human-readable description.
    """

    name = "contradiction"
    description = "Detects cross-document contradictions using LLM-as-Judge"

    def __init__(
        self,
        llm_provider: Any | None = None,
        model: str | None = None,
        max_pairs: int = 50,
        max_concurrency: int = 5,
    ) -> None:
        """Initialize the contradiction detector.

        Args:
            llm_provider: LLM provider instance with a generate() method.
            model: Model identifier (for display purposes).
            max_pairs: Maximum document pairs to compare.
            max_concurrency: Maximum number of concurrent LLM requests.
        """
        self.llm_provider = llm_provider
        self.model = model
        self.max_pairs = max_pairs
        self.max_concurrency = max_concurrency

    async def analyze(
        self,
        documents: list[CorpusDocument],
        **kwargs: Any,
    ) -> AuditReport:
        """Analyze documents for contradictions.

        Args:
            documents: List of corpus documents to analyze.
            **kwargs: Additional configuration.

        Returns:
            AuditReport with detected contradictions.

        Raises:
            CorpusAuditError: If analysis fails.
        """
        self.validate_inputs(documents)

        issues: list[CorpusIssue] = []

        # Generate document pairs for comparison
        pairs = self._generate_pairs(documents)

        if self.llm_provider is None:
            # Without LLM, return a report indicating LLM is required
            return AuditReport(
                corpus_path="",
                total_documents=len(documents),
                issues=[],
                health_score=1.0,
                skipped_checks={
                    self.name: "It needs an LLM. Pass --llm-provider and "
                    "--llm-model, or set corpus.llm_provider and corpus.model"
                },
                summary="LLM provider required for contradiction detection. Install and configure an LLM provider.",
                metadata={"requires_llm": True},
            )

        # Compare pairs using LLM with bounded concurrency
        semaphore = asyncio.Semaphore(self.max_concurrency)

        async def bounded_compare(
            doc_a: CorpusDocument,
            doc_b: CorpusDocument,
        ) -> CorpusIssue | None:
            async with semaphore:
                return await self._compare_pair(doc_a, doc_b)

        tasks = [
            bounded_compare(doc_a, doc_b) for doc_a, doc_b in pairs[: self.max_pairs]
        ]

        results = await asyncio.gather(
            *tasks,
            return_exceptions=True,
        )

        failures: list[BaseException] = []
        for result in results:
            if isinstance(result, CorpusIssue):
                issues.append(result)
            elif isinstance(result, BaseException):
                # One failed pair doesn't stop the audit, but it is reported:
                # an unchecked pair is not a clean one.
                failures.append(result)

        if failures and len(failures) == len(results):
            reason = f"All {len(results)} LLM comparisons failed: {failures[0]}"
            return AuditReport(
                corpus_path="",
                total_documents=len(documents),
                skipped_checks={self.name: reason},
                summary=reason,
            )

        health_score = self._compute_health_score(len(documents), len(issues))

        warnings: list[str] = []
        if len(documents) > 1 and not pairs:
            warnings.append(
                "contradiction: no document pairs passed the topic prescreen; "
                "no LLM comparisons were made"
            )
        if len(results) < len(pairs):
            warnings.append(
                f"contradiction: compared {len(results)} of {len(pairs)} related "
                f"document pairs, the limit is {self.max_pairs}"
            )
        if failures:
            warnings.append(
                f"contradiction: {len(failures)} of {len(results)} LLM "
                f"comparisons failed: {failures[0]}"
            )

        return AuditReport(
            corpus_path="",
            total_documents=len(documents),
            issues=issues,
            health_score=health_score,
            checks_performed=[self.name],
            summary=self._generate_summary(
                issues, len(documents), len(results), len(pairs), len(failures)
            ),
            warnings=warnings,
            metadata={
                "pairs_compared": len(results),
                "total_possible_pairs": len(pairs),
                "model": self.model,
            },
        )

    def _generate_pairs(
        self, documents: list[CorpusDocument]
    ) -> list[tuple[CorpusDocument, CorpusDocument]]:
        """Generate pairs of documents for comparison.

        First compare pairs sharing at least three distinct words longer
        than four characters. With only two shared long words, also consider
        near matches whose lowercased word sets differ by a numeric
        substitution or a change involving "no", "not" or "never".

        Args:
            documents: List of documents.

        Returns:
            List of document pairs to compare.
        """
        pairs: list[tuple[CorpusDocument, CorpusDocument]] = []

        near_matches: list[tuple[CorpusDocument, CorpusDocument]] = []
        words = [set(doc.content.lower().split()) for doc in documents]
        significant = [{w for w in tokens if len(w) > 4} for tokens in words]
        for i, doc_a in enumerate(documents):
            for j in range(i + 1, len(documents)):
                shared = len(significant[i] & significant[j])
                if shared >= 3:
                    pairs.append((doc_a, documents[j]))
                elif shared == 2 and _policy_change(words[i], words[j]):
                    near_matches.append((doc_a, documents[j]))

        # Do not displace any previously selected pairs under max_pairs.
        pairs.extend(near_matches)
        return pairs

    async def _compare_pair(
        self, doc_a: CorpusDocument, doc_b: CorpusDocument
    ) -> CorpusIssue | None:
        """Compare two documents for contradictions using the LLM.

        Args:
            doc_a: First document.
            doc_b: Second document.

        Returns:
            CorpusIssue if contradiction found, None otherwise.

        Raises:
            CorpusAuditError: If the LLM's answer can't be read.
        """
        if self.llm_provider is None:
            return None

        prompt = _CONTRADICTION_PROMPT.format(
            doc_a_id=doc_a.doc_id,
            doc_a_content=doc_a.content[:_MAX_DOC_CHARS],
            doc_b_id=doc_b.doc_id,
            doc_b_content=doc_b.content[:_MAX_DOC_CHARS],
        )

        response = await self.llm_provider.generate(prompt)
        result = self._parse_response(response)
        if result is None:
            raise CorpusAuditError(
                message="the LLM's answer was not the requested JSON",
                analyzer_name=self.name,
            )

        contradicts, confidence = self._read_verdict(result)
        if not contradicts or confidence <= 0.7:
            return None
        return CorpusIssue(
            issue_type=IssueType.CONTRADICTION,
            severity=IssueSeverity.HIGH if confidence > 0.9 else IssueSeverity.MEDIUM,
            title=f"Contradiction on '{result.get('topic', 'shared topic')}'",
            description=result.get(
                "explanation", "Documents present conflicting information"
            ),
            document_ids=[doc_a.doc_id, doc_b.doc_id],
            metadata={
                "confidence": confidence,
                "topic": result.get("topic", ""),
            },
        )

    def _read_verdict(self, result: dict[str, Any]) -> tuple[bool, float]:
        """Return the verdict and its confidence.

        Raises:
            CorpusAuditError: If either is missing or malformed. Guessing would
                turn an unusable answer into a clean pair or a contradiction.
        """
        contradicts = result.get("contradicts")
        confidence = result.get("confidence")
        if (
            isinstance(contradicts, bool)
            and isinstance(confidence, (int, float))
            and not isinstance(confidence, bool)
            and 0 <= confidence <= 1
        ):
            return contradicts, float(confidence)
        raise CorpusAuditError(
            message="the LLM's answer needs a true or false 'contradicts' and a "
            "'confidence' from 0 to 1",
            analyzer_name=self.name,
        )

    def _parse_response(self, response: str) -> dict[str, Any] | None:
        """Parse LLM response into structured data.

        Args:
            response: Raw LLM response string.

        Returns:
            Parsed dict or None if parsing fails.
        """
        import json

        try:
            # Try to extract JSON from response
            start = response.find("{")
            end = response.rfind("}") + 1
            if start != -1 and end > start:
                parsed = json.loads(response[start:end])
                if isinstance(parsed, dict):
                    return parsed
        except (json.JSONDecodeError, ValueError):
            pass
        return None

    def _compute_health_score(self, num_docs: int, num_issues: int) -> float:
        """Compute corpus health score based on contradictions.

        Args:
            num_docs: Number of documents.
            num_issues: Number of contradictions found.

        Returns:
            Health score between 0.0 and 1.0.
        """
        if num_docs <= 1:
            return 1.0

        # Score decreases with more contradictions
        # Use log scale to avoid extreme penalties for large corpora

        max_expected = num_docs * (num_docs - 1) / 2
        ratio = num_issues / max(max_expected * 0.1, 1)  # 10% of max pairs is "bad"
        penalty = min(ratio * 0.5, 0.5)  # Cap penalty at 0.5
        return max(1.0 - penalty, 0.0)

    def _generate_summary(
        self,
        issues: list[CorpusIssue],
        num_docs: int,
        pairs_attempted: int,
        total_pairs: int,
        failed: int,
    ) -> str:
        """Generate a human-readable summary.

        Args:
            issues: Detected issues.
            num_docs: Number of documents analyzed.
            pairs_attempted: Number of document pairs sent to the LLM.
            total_pairs: Number of related document pairs in the corpus.
            failed: Number of those attempts that gave no usable answer.

        Returns:
            Summary string.
        """
        if num_docs > 1 and not pairs_attempted:
            return f"No document pairs were compared across {num_docs} documents."

        coverage = f"{pairs_attempted} of {total_pairs} related document pairs"
        if failed:
            compared = f"Attempted {coverage}, {failed} failed."
        else:
            compared = f"Compared {coverage}."

        if not issues and failed:
            return f"No contradictions detected in completed comparisons. {compared}"
        if not issues:
            return f"No contradictions found across {num_docs} documents. {compared}"

        high = sum(1 for i in issues if i.severity == IssueSeverity.HIGH)
        medium = sum(1 for i in issues if i.severity == IssueSeverity.MEDIUM)

        parts = [f"Found {len(issues)} contradiction(s) across {num_docs} documents."]
        if high:
            parts.append(f"{high} high-severity.")
        if medium:
            parts.append(f"{medium} medium-severity.")
        parts.append(compared)

        return " ".join(parts)
