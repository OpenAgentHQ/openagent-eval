"""Benchmark payloads from JSON exports made by ``JSONReport``."""

from __future__ import annotations

import json
from typing import Literal

import pytest

from openagent_eval.benchmarks import MIN_SAMPLE_COUNT, BenchmarkConfig, build_payload
from openagent_eval.config.models import (
    Config,
    DatasetConfig,
    LLMConfig,
    MetricsConfig,
    ReportConfig,
    RetrieverConfig,
)
from openagent_eval.core.engine import EvaluationReport
from openagent_eval.core.pipeline import EvaluationResult, PipelineResult
from openagent_eval.exceptions.benchmark import BenchmarkPayloadError
from openagent_eval.reports.json_report import JSONReport


def _exported(
    items: int,
    matched: int,
    max_examples: int,
    *,
    pipeline: Literal["rag", "agent"] = "rag",
) -> dict:
    """Export a run where only the first ``matched`` answers are correct."""
    results = [
        EvaluationResult(
            question=f"q{i}",
            answer="a",
            ground_truth="a",
            contexts=["c"],
            metrics={"exact_match": 1.0 if i < matched else 0.0},
            metadata={},
        )
        for i in range(items)
    ]
    config = Config(
        pipeline=pipeline,
        dataset=DatasetConfig(path="data.json"),
        llm=LLMConfig(provider="mock", model="mock"),
        retriever=RetrieverConfig(provider="bm25", settings={"k": 3}),
        metrics=MetricsConfig(retrieval=[], generation=["exact_match"]),
        report=ReportConfig(max_examples=max_examples),
    )
    summary = {
        "total_items": items,
        "successful_evaluations": items,
        "failed_evaluations": 0,
        "metrics_summary": {"exact_match": matched / items},
    }
    report = EvaluationReport(
        config=config,
        result=PipelineResult(results=results, summary=summary, errors=[]),
        summary=summary,
        metadata={"version": "0.4.11"},
    )
    return json.loads(JSONReport().generate(report))


def test_limited_export_is_rejected_instead_of_misreporting_scores() -> None:
    exported = _exported(items=100, matched=10, max_examples=10)
    assert len(exported["results"]) == 10

    with pytest.raises(BenchmarkPayloadError, match="10 of its 100") as excinfo:
        build_payload(exported, "general_qa")

    assert "full saved report" in str(excinfo.value)


def test_complete_export_reads_its_configuration_section() -> None:
    exported = _exported(items=12, matched=6, max_examples=20)
    assert "config" not in exported

    payload = build_payload(exported, "general_qa")

    assert payload.metrics == {"exact_match": 0.5}
    assert payload.pipeline == "rag"
    assert payload.config.retriever == "bm25"
    assert payload.config.top_k == "1-3"


def test_json_export_preserves_agent_pipeline_in_benchmark_payload() -> None:
    exported = _exported(
        items=MIN_SAMPLE_COUNT,
        matched=MIN_SAMPLE_COUNT,
        max_examples=MIN_SAMPLE_COUNT,
        pipeline="agent",
    )

    payload = build_payload(exported, "customer_support")

    assert payload.pipeline == "agent"
    assert payload.config == BenchmarkConfig(retriever="other", top_k=None)


def test_failed_items_do_not_hide_a_truncated_export() -> None:
    exported = _exported(items=15, matched=10, max_examples=10)
    exported["summary"].update(successful_evaluations=10, failed_evaluations=5)

    with pytest.raises(BenchmarkPayloadError, match="10 of its 15"):
        build_payload(exported, "general_qa")
