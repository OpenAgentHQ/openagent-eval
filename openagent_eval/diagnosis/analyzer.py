"""Diagnosis analyzer — the main orchestrator for component diagnosis.

Runs blame attribution and chunking quality analysis on evaluation results,
producing a DiagnosisReport with actionable recommendations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from openagent_eval.diagnosis.blame import ZERO_HIT_METRICS, BlameAttribution
from openagent_eval.diagnosis.chunking import ChunkingQualityAnalyzer
from openagent_eval.diagnosis.models import (
    BlameResult,
    BlameTarget,
    ChunkingIssue,
    ComponentScores,
    DiagnosisReport,
    FailureInstance,
    FailureMode,
)
from openagent_eval.diagnosis.trajectory import (
    TrajectoryBlame,
    extract_trace,
    has_trace,
)

# ---------------------------------------------------------------------------
# Recommendation templates
# ---------------------------------------------------------------------------

_RECOMMENDATIONS: dict[BlameTarget, list[str]] = {
    BlameTarget.RETRIEVAL: [
        "Check if the retriever is using the correct embedding model.",
        "Verify that the vector store contains the relevant documents.",
        "Consider increasing the retrieval k value.",
        "Review chunking strategy to ensure documents are split correctly.",
        "Check for index staleness — rebuild if documents have changed.",
    ],
    BlameTarget.GENERATION: [
        "Review the prompt template for clarity and completeness.",
        "Consider using a more capable LLM model.",
        "Check if the prompt includes enough context from retrieved documents.",
        "Validate that the LLM is not hallucinating by checking faithfulness.",
        "Consider adding explicit instructions to only use provided context.",
    ],
    BlameTarget.CHUNKING: [
        "Review the chunking strategy (fixed-size vs semantic).",
        "Ensure chunk boundaries do not split important information.",
        "Consider using overlapping chunks to preserve context.",
        "Check if metadata is preserved across chunks.",
        "Test different chunk sizes to find the optimal balance.",
    ],
    BlameTarget.TOOL_CALL: [
        "Open the first failing step: the agent's later steps usually follow from it.",
        "Check the tool descriptions and argument schemas the agent is given.",
        "Add an example of the expected tool sequence to the agent's instructions.",
        "Check that tools return errors the agent can act on.",
        "If the agent loops, lower max_steps or add a stopping rule.",
    ],
    BlameTarget.DATASET: [
        "Validate the dataset format and required fields.",
        "Check that ground truth answers are accurate.",
        "Review dataset for class imbalance or missing entries.",
    ],
    BlameTarget.UNKNOWN: [
        "Run the evaluation with verbose output for more details.",
        "Check individual metric scores for anomalies.",
        "Review the full evaluation report for patterns.",
    ],
}


# Specific advice already represents its component in the recommendation list.
_MODE_RECOMMENDATIONS: dict[FailureMode, tuple[BlameTarget, str]] = {
    FailureMode.GENERATION_ERROR: (
        BlameTarget.GENERATION,
        "Check the reported model error before tuning the prompt.",
    ),
    FailureMode.RETRIEVAL_ERROR: (
        BlameTarget.RETRIEVAL,
        "Check that the retriever is configured correctly and reachable.",
    ),
}


# Only metrics used by the corresponding BlameAttribution checks count here.
_RETRIEVAL_METRICS = ("context_precision", "context_recall", *ZERO_HIT_METRICS)
_GENERATION_METRICS = ("answer_relevancy", "faithfulness", "hallucination")


@dataclass
class _DiagnosticCoverage:
    """Count RAG items eligible for each check and those missing usable scores."""

    retrieval_items: int = 0
    missing_retrieval: int = 0
    generation_items: int = 0
    missing_generation: int = 0

    def record(self, scores: ComponentScores) -> None:
        """Record one RAG result after invalid scores have been filtered out."""
        # A failed call is diagnosed directly, and its scores are placeholders.
        if scores.generation_error is not None:
            return

        # Failed and empty retrievals are diagnosed directly, without quality scores.
        if scores.retrieval_error is None and scores.context_count > 0:
            self.retrieval_items += 1
            if scores.retrieval_scores.keys().isdisjoint(_RETRIEVAL_METRICS):
                self.missing_retrieval += 1

        self.generation_items += 1
        if scores.generation_scores.keys().isdisjoint(_GENERATION_METRICS):
            self.missing_generation += 1

    def to_dict(self) -> dict[str, dict[str, int]]:
        """Report coverage independently of the recommendation limit."""
        return {
            "retrieval": {
                "eligible_items": self.retrieval_items,
                "items_without_usable_scores": self.missing_retrieval,
            },
            "generation": {
                "eligible_items": self.generation_items,
                "items_without_usable_scores": self.missing_generation,
            },
        }

    def warnings(self) -> list[str]:
        """Name the metrics that could have enabled each missing check."""
        warnings = []
        for component, missing, total, metrics in (
            (
                "Retrieval",
                self.missing_retrieval,
                self.retrieval_items,
                _RETRIEVAL_METRICS,
            ),
            (
                "Generation",
                self.missing_generation,
                self.generation_items,
                _GENERATION_METRICS,
            ),
        ):
            if missing:
                scope = f" for {missing} of {total} items" if total > 1 else ""
                metric_list = f"{', '.join(metrics[:-1])}, or {metrics[-1]}"
                warnings.append(
                    f"{component} diagnosis was limited{scope}. "
                    "Check that at least one metric was enabled and returned "
                    f"a usable score ({metric_list})."
                )
        return warnings


class DiagnosisAnalyzer:
    """Orchestrates blame attribution and chunking analysis.

    Usage::

        analyzer = DiagnosisAnalyzer()
        report = analyzer.analyze(evaluation_results)
        print(report.blame_summary)
        print(report.recommendations)
    """

    def __init__(
        self,
        blame_threshold: float = 0.3,
        max_recommendations: int = 5,
    ) -> None:
        """Initialize the diagnosis analyzer.

        Args:
            blame_threshold: Minimum confidence to include a failure in the report.
            max_recommendations: Maximum number of recommendations to generate.
        """
        self._blamer = BlameAttribution()
        self._trajectory_blamer = TrajectoryBlame()
        self._chunking_analyzer = ChunkingQualityAnalyzer()
        self._blame_threshold = blame_threshold
        self._max_recommendations = max_recommendations

    def analyze(
        self,
        results: list[dict[str, object]],
    ) -> DiagnosisReport:
        """Analyze evaluation results and produce a diagnosis report.

        Args:
            results: List of evaluation result dicts. Each dict should contain
                keys: question, answer, contexts, metrics, metadata.
                This matches the format produced by ``Pipeline._evaluate_item``.

        Returns:
            DiagnosisReport with blame summary, failures, and recommendations.
        """
        all_failures: list[FailureInstance] = []
        all_chunking_issues: list[ChunkingIssue] = []
        blame_counts: dict[str, int] = {}
        failure_counts: dict[str, int] = {}
        healthy_count = 0
        hidden_count = 0
        unchecked_count = 0
        coverage = _DiagnosticCoverage()

        for item in results:
            scores = self._extract_scores(item)
            contexts = self._extract_validated_contexts(item)
            question = scores.question

            # A traced item can still be a RAG result, even if retrieval failed.
            traced = has_trace(item)
            if (
                not traced
                or scores.context_count > 0
                or scores.retrieval_error is not None
            ):
                coverage.record(scores)

            if traced:
                blame_result = self._analyze_trace(item, scores)
            else:
                blame_result = self._blamer.analyze(scores)

            # Collect failures above threshold
            reported = False
            for failure in blame_result.failure_modes:
                if failure.confidence >= self._blame_threshold:
                    reported = True
                    all_failures.append(failure)
                    mode_key = failure.mode.value
                    failure_counts[mode_key] = failure_counts.get(mode_key, 0) + 1
                    blame_key = failure.blame.value
                    blame_counts[blame_key] = blame_counts.get(blame_key, 0) + 1

            metadata = item.get("metadata")

            if not isinstance(metadata, dict):
                metadata = None

            # Run chunking analysis
            if (
                scores.context_count > 0
                and scores.retrieval_error is None
                and scores.generation_error is None
            ):
                chunking_issues = self._chunking_analyzer.analyze(
                    question,
                    contexts,
                    metadata,
                )
                all_chunking_issues.extend(chunking_issues)

            # Check if item is healthy
            if blame_result.target == BlameTarget.NONE:
                healthy_count += 1
            elif blame_result.target == BlameTarget.UNKNOWN:
                unchecked_count += 1
            elif not reported:
                hidden_count += 1

        # Build recommendations
        recommendations = self._build_recommendations(
            blame_counts,
            failure_counts,
            self._uncounted_warnings(hidden_count, unchecked_count, len(results))
            + coverage.warnings(),
        )

        overall_health = 1.0 if not results else healthy_count / len(results)

        return DiagnosisReport(
            total_items=len(results),
            blame_summary=blame_counts,
            failure_summary=failure_counts,
            failures=all_failures,
            chunking_issues=all_chunking_issues,
            recommendations=recommendations,
            overall_health=overall_health,
            diagnostic_coverage=coverage.to_dict(),
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _analyze_trace(
        self, item: dict[str, object], scores: ComponentScores
    ) -> BlameResult:
        """Blame an agent item: its first wrong step, else its answer.

        A wrong tool call comes before the answer and usually explains it, so
        a trajectory failure is blamed first. Retrieval and chunking checks
        only run when the item retrieved contexts. An item without contexts
        or expected calls to compare with, whose trajectory shows no tool error
        or step limit and whose answer checks find nothing, is reported as
        ``unknown``: neither counted as a verified match nor blamed on
        retrieval.
        """
        trace = extract_trace(item)
        trajectory_result = self._trajectory_blamer.analyze(scores.question, trace)
        other = (
            self._blamer.analyze(scores).failure_modes
            if scores.context_count > 0
            else self._blamer.analyze_answer(scores)
        )
        if trajectory_result.target == BlameTarget.TOOL_CALL:
            trajectory_result.failure_modes.extend(other)
            return trajectory_result
        if not other and not trace.has_expected and scores.context_count == 0:
            return BlameResult(
                target=BlameTarget.UNKNOWN,
                confidence=0.0,
                reason="No expected tool calls to compare with, so the agent's "
                "tool calls could not be checked.",
            )
        return self._blamer.blame_for(scores, other)

    def _extract_scores(self, item: dict[str, object]) -> ComponentScores:
        """Extract ComponentScores from an evaluation result dict."""
        question = str(item.get("question", ""))
        metrics = item.get("metrics", {})
        if not isinstance(metrics, dict):
            metrics = {}
        metadata = item.get("metadata", {})
        if not isinstance(metadata, dict):
            metadata = {}

        retrieval_scores: dict[str, float] = {}
        generation_scores: dict[str, float] = {}

        for key, value in metrics.items():
            try:
                val = float(value)
            except (TypeError, ValueError):
                continue
            # A NaN or infinite score is corrupt, so treat it like a missing one.
            if not math.isfinite(val):
                continue
            if key in _RETRIEVAL_METRICS:
                retrieval_scores[key] = val
            else:
                generation_scores[key] = val

        raw_contexts = item.get("contexts", []) or []

        if not isinstance(raw_contexts, list):
            contexts: list[str] = []
        else:
            contexts = [context for context in raw_contexts if isinstance(context, str)]

        generation_error = _message(metadata.get("error"))
        if generation_error is None and metadata.get("failed") is True:
            generation_error = _message(metadata.get("error_type")) or "Unknown error"

        return ComponentScores(
            question=question,
            retrieval_scores=retrieval_scores,
            generation_scores=generation_scores,
            context_count=len(contexts),
            context_lengths=[len(c) for c in contexts],
            answer_length=len(str(item.get("answer", ""))),
            latency_ms=_finite_number(metadata.get("latency_ms")),
            retrieval_error=_message(metadata.get("retrieval_error")),
            generation_error=generation_error,
        )

    def _extract_validated_contexts(
        self,
        item: dict[str, object],
    ) -> list[str]:
        """Extract validated context strings from an evaluation item."""

        raw_contexts = item.get("contexts", []) or []

        if not isinstance(raw_contexts, list):
            return []

        return [context for context in raw_contexts if isinstance(context, str)]

    def _uncounted_warnings(self, hidden: int, unchecked: int, total: int) -> list[str]:
        """Explain items that lower the health score without a listed failure."""
        warnings: list[str] = []
        if hidden:
            warnings.append(
                f"{hidden} of {total} items only had failures below the blame "
                f"threshold of {self._blame_threshold:g}. They lower the health "
                "score but aren't listed. Lower the threshold to see them."
            )
        if unchecked:
            warnings.append(
                f"{unchecked} of {total} items could not be checked, so they don't "
                "count as healthy. Add expected_tool_calls to the dataset to check "
                "the agent's tool calls."
            )
        return warnings

    def _build_recommendations(
        self,
        blame_counts: dict[str, int],
        failure_counts: dict[str, int],
        warnings: list[str] | None = None,
    ) -> list[str]:
        """Generate actionable recommendations based on blame distribution."""
        warnings = warnings or []
        if not blame_counts and not warnings:
            return ["No significant failures detected. System appears healthy."]
        if self._max_recommendations <= 0:
            return []

        priority: list[str] = []
        represented: set[BlameTarget] = set()
        for mode, (target, advice) in _MODE_RECOMMENDATIONS.items():
            if mode.value in failure_counts:
                count = failure_counts[mode.value]
                priority.append(f"[{target.value.upper()}] ({count} failures) {advice}")
                represented.add(target)

        # Give each failing component one tip before warnings. Without warnings,
        # keep all component advice in its original frequency order.
        additional: list[str] = []
        sorted_blame = sorted(blame_counts.items(), key=lambda x: x[1], reverse=True)
        for blame_str, count in sorted_blame:
            try:
                target = BlameTarget(blame_str)
            except ValueError:
                continue

            for advice in _RECOMMENDATIONS.get(target, []):
                prefixed = f"[{blame_str.upper()}] ({count} failures) {advice}"
                if warnings and target not in represented:
                    priority.append(prefixed)
                    represented.add(target)
                else:
                    additional.append(prefixed)

        return (priority + warnings + additional)[: self._max_recommendations]


def _message(value: object) -> str | None:
    """A saved error message, or None if there isn't one."""
    return value if isinstance(value, str) and value else None


def _finite_number(value: object) -> float | None:
    """A saved number as a float, or None if it isn't a finite number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None
