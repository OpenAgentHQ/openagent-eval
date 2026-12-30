"""Build a community benchmark payload from a saved report.

The builder reads only the fields the schema allows. It never copies the
report's config, metadata or results wholesale, so questions, answers,
contexts, per-item scores, paths, run names and settings cannot leak into a
submission.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any, TypeGuard

from pydantic import ValidationError

from openagent_eval.benchmarks.schema import (
    ALLOWED_METRICS,
    METRIC_DECIMALS,
    MIN_SAMPLE_COUNT,
    RETRIEVER_LABELS,
    TASK_LABELS,
    TOP_K_BUCKETS,
    BenchmarkConfig,
    BenchmarkPayload,
)
from openagent_eval.exceptions.benchmark import BenchmarkPayloadError

_VERSION_PATTERN = re.compile(r"^\d+\.\d+\.\d+[0-9A-Za-z.+-]{0,20}$")
_RETRIEVER_ALIASES = {"chromadb": "chroma"}


def build_payload(report: Mapping[str, Any], task: str) -> BenchmarkPayload:
    """Turn one saved report into the aggregate-only submission payload.

    Args:
        report: A report as saved by ``ReportManager``.
        task: A label from ``TASK_LABELS`` chosen by the user.

    Returns:
        The validated payload.

    Raises:
        BenchmarkPayloadError: If the task label is unknown, the report has
            fewer than ``MIN_SAMPLE_COUNT`` successful evaluations with a
            working retriever, holds only
            some of its results (as a limited JSON export does), or no
            allowlisted metric was scored on enough items.
    """
    if task not in TASK_LABELS:
        raise BenchmarkPayloadError(
            message=f"Unknown task label: {task!r}",
            details={"allowed": ", ".join(TASK_LABELS)},
        )
    successful = _sample_count(report)
    unretrieved = _unretrieved_count(report)
    sample_count = successful - unretrieved
    if sample_count < MIN_SAMPLE_COUNT:
        reason = f"; retrieval failed for {unretrieved} items" if unretrieved else ""
        raise BenchmarkPayloadError(
            message=(
                f"The report has {max(sample_count, 0)} successful evaluations; "
                f"at least {MIN_SAMPLE_COUNT} are needed to submit it{reason}"
            ),
        )
    _require_all_results(report, successful)
    metrics = _aggregate_metrics(report.get("results"))
    if not metrics:
        raise BenchmarkPayloadError(
            message=(
                "No built-in quality metric was scored on at least "
                f"{MIN_SAMPLE_COUNT} items, so there is nothing to submit"
            ),
        )
    # Saved reports use "config"; JSON exports use "configuration".
    config = _mapping(report.get("config") or report.get("configuration"))
    pipeline = _pipeline(report, config)
    try:
        return BenchmarkPayload(
            openagent_eval_version=_version(report),
            task=task,
            pipeline=pipeline,
            sample_count=sample_count,
            metrics=metrics,
            config=_benchmark_config(config, pipeline),
        )
    except ValidationError as exc:
        raise BenchmarkPayloadError(
            message="The report does not fit the benchmark schema",
            details={"errors": exc.error_count()},
        ) from exc


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _is_count(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


#: The retrieval depth the pipeline uses when ``retriever.settings.k`` is unset.
_DEFAULT_TOP_K = 5


def _is_failed(result: object) -> bool:
    """Whether a result is the placeholder the pipeline saves for a failed item."""
    return _mapping(_mapping(result).get("metadata")).get("failed") is True


def _retrieval_failed(result: object) -> bool:
    """Whether an item was answered without the configured retriever."""
    metadata = _mapping(_mapping(result).get("metadata"))
    return metadata.get("retrieval_error") is not None


def _unretrieved_count(report: Mapping[str, Any]) -> int:
    """Successful evaluations that say nothing about the named retriever."""
    results = report.get("results")
    return sum(
        1
        for result in (results if isinstance(results, list) else [])
        if _retrieval_failed(result) and not _is_failed(result)
    )


def _sample_count(report: Mapping[str, Any]) -> int:
    """The run's successful evaluations, else the results that did not fail."""
    successful = _mapping(report.get("summary")).get("successful_evaluations")
    if _is_count(successful):
        return successful
    results = report.get("results")
    if not isinstance(results, list):
        return 0
    return sum(1 for result in results if not _is_failed(result))


def _require_all_results(report: Mapping[str, Any], sample_count: int) -> None:
    """Reject a report that keeps only some results, such as a JSON export.

    Means computed from a subset of results would not describe the run.
    """
    results = report.get("results")
    kept = len(results) if isinstance(results, list) else 0
    total = _mapping(report.get("summary")).get("total_items")
    expected = max(total, sample_count) if _is_count(total) else sample_count
    if kept < expected:
        raise BenchmarkPayloadError(
            message=(
                f"This report keeps only {kept} of its {expected} "
                "results, as a limited JSON export does, so its scores would not "
                "describe the run. Submit the full saved report instead, by its "
                "report ID or 'latest' (see 'oaeval list')"
            ),
        )


def _aggregate_metrics(results: object) -> dict[str, float]:
    """Mean of each allowlisted metric scored on at least the minimum items.

    Failed items and metrics that raised are left out: the pipeline gives them
    the worst score as a placeholder, which describes the failure rather than the
    quality of the system. So are items whose retrieval failed, because their
    answers came from the dataset's own context.
    """
    scores: dict[str, list[float]] = {}
    for result in results if isinstance(results, list) else []:
        if _is_failed(result) or _retrieval_failed(result):
            continue
        crashed = _mapping(
            _mapping(_mapping(result).get("metadata")).get("metric_errors")
        )
        item_metrics = _mapping(_mapping(result).get("metrics"))
        for name, value in item_metrics.items():
            if name not in ALLOWED_METRICS or name in crashed:
                continue
            if isinstance(value, bool):
                continue
            if isinstance(value, (int, float)) and math.isfinite(value):
                scores.setdefault(name, []).append(float(value))
    return {
        name: round(sum(values) / len(values), METRIC_DECIMALS)
        for name, values in sorted(scores.items())
        if len(values) >= MIN_SAMPLE_COUNT
    }


def _version(report: Mapping[str, Any]) -> str:
    """The OpenAgent Eval version that produced the scores, if well formed."""
    version = _mapping(report.get("metadata")).get("version")
    if isinstance(version, str) and _VERSION_PATTERN.match(version):
        return version
    return "unknown"


def _pipeline(report: Mapping[str, Any], config: Mapping[str, Any]) -> str:
    for source in (config, _mapping(report.get("metadata"))):
        pipeline = source.get("pipeline")
        if pipeline in ("rag", "agent"):
            return str(pipeline)
    return "rag"


def _benchmark_config(config: Mapping[str, Any], pipeline: str) -> BenchmarkConfig:
    if pipeline == "agent":
        # Agents fetch their own context. The saved config still holds the
        # default retriever, which must not be credited with the scores.
        return BenchmarkConfig(retriever="other", top_k=None)
    retriever = _mapping(config.get("retriever"))
    provider = retriever.get("provider")
    label = provider.strip().lower() if isinstance(provider, str) else ""
    label = _RETRIEVER_ALIASES.get(label, label)
    if label not in RETRIEVER_LABELS:
        label = "other"
    # The pipeline retrieves _DEFAULT_TOP_K documents when k is unset.
    k = _mapping(retriever.get("settings")).get("k", _DEFAULT_TOP_K)
    return BenchmarkConfig(
        retriever=label,
        top_k=_top_k_bucket(k) if _is_count(k) else None,
    )


def _top_k_bucket(k: int) -> str | None:
    for label, low, high in TOP_K_BUCKETS:
        if k >= low and (high is None or k <= high):
            return label
    return None
