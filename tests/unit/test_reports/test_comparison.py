"""Tests for ComparisonReport generator."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, cast

import pytest

from openagent_eval.config.models import (
    Config,
    DatasetConfig,
    LLMConfig,
    ReportConfig,
    RetrieverConfig,
)
from openagent_eval.core.engine import EvaluationReport
from openagent_eval.core.pipeline import EvaluationResult, PipelineResult
from openagent_eval.reports.base import (
    ExperimentComparison,
    MultiExperimentComparison,
)
from openagent_eval.reports.comparison import ComparisonReport
from openagent_eval.reports.json_report import JSONReport
from openagent_eval.reports.manager import ReportManager

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def baseline_result() -> PipelineResult:
    """Create a baseline PipelineResult."""
    results = [
        EvaluationResult(
            question="Q1",
            answer="A1",
            metrics={"precision": 0.70, "recall": 0.65},
        ),
        EvaluationResult(
            question="Q2",
            answer="A2",
            metrics={"precision": 0.80, "recall": 0.75},
        ),
    ]
    return PipelineResult(
        results=results,
        summary={"total": 2, "metrics": {"precision": 0.75, "recall": 0.70}},
        errors=[],
    )


@pytest.fixture
def experiment_result() -> PipelineResult:
    """Create an experiment PipelineResult with improved metrics."""
    results = [
        EvaluationResult(
            question="Q1",
            answer="A1 improved",
            metrics={"precision": 0.85, "recall": 0.80},
        ),
        EvaluationResult(
            question="Q2",
            answer="A2 improved",
            metrics={"precision": 0.90, "recall": 0.85},
        ),
    ]
    return PipelineResult(
        results=results,
        summary={"total": 2, "metrics": {"precision": 0.875, "recall": 0.825}},
        errors=[],
    )


@pytest.fixture
def comparison(
    baseline_result: PipelineResult,
    experiment_result: PipelineResult,
) -> ExperimentComparison:
    """Create an ExperimentComparison."""
    return ExperimentComparison(
        baseline_name="baseline-v1",
        experiment_name="experiment-v2",
        baseline_results=baseline_result,
        experiment_results=experiment_result,
    )


class TestComparisonReport:
    """Tests for ComparisonReport generator."""

    def test_generate_returns_string(self, comparison: Any) -> None:
        """generate() returns a non-empty string."""
        report = ComparisonReport()
        result = report.generate(comparison)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_generate_contains_header(self, comparison: Any) -> None:
        """generate() includes header."""
        report = ComparisonReport()
        result = report.generate(comparison)
        assert "Experiment Comparison Report" in result
        assert "baseline-v1" in result
        assert "experiment-v2" in result

    def test_generate_contains_metric_comparison(self, comparison: Any) -> None:
        """generate() includes metric comparison table."""
        report = ComparisonReport()
        result = report.generate(comparison)
        assert "METRIC COMPARISON" in result
        assert "precision" in result
        assert "recall" in result

    def test_generate_shows_deltas(self, comparison: Any) -> None:
        """generate() shows metric deltas."""
        report = ComparisonReport()
        result = report.generate(comparison)
        # Both metrics improved
        assert "+" in result

    def test_generate_contains_summary(self, comparison: Any) -> None:
        """generate() includes summary."""
        report = ComparisonReport()
        result = report.generate(comparison)
        assert "SUMMARY" in result
        assert "Metrics improved" in result
        assert "Metrics regressed" in result

    def test_generate_shows_winner(self, comparison: Any) -> None:
        """generate() identifies the winner."""
        report = ComparisonReport()
        result = report.generate(comparison)
        assert "WINNER" in result
        assert "experiment-v2" in result

    def test_generate_with_regressed_metrics(self) -> None:
        """generate() handles regressed metrics."""
        baseline = PipelineResult(
            results=[
                EvaluationResult(question="Q1", answer="A1", metrics={"f1": 0.90}),
            ],
            summary={"total": 1},
        )
        experiment = PipelineResult(
            results=[
                EvaluationResult(question="Q1", answer="A1", metrics={"f1": 0.70}),
            ],
            summary={"total": 1},
        )
        comparison = ExperimentComparison(
            baseline_name="v1",
            experiment_name="v2",
            baseline_results=baseline,
            experiment_results=experiment,
        )

        report = ComparisonReport()
        result = report.generate(comparison)
        assert "WINNER" in result
        assert "v1" in result  # baseline wins

    def test_generate_with_errors(self) -> None:
        """generate() includes error comparison."""
        baseline = PipelineResult(
            results=[],
            summary={"total": 0},
            errors=[{"error": "e1", "error_type": "Error"}],
        )
        experiment = PipelineResult(
            results=[],
            summary={"total": 0},
            errors=[
                {"error": "e1", "error_type": "Error"},
                {"error": "e2", "error_type": "Error"},
            ],
        )
        comparison = ExperimentComparison(
            baseline_name="v1",
            experiment_name="v2",
            baseline_results=baseline,
            experiment_results=experiment,
        )

        report = ComparisonReport()
        result = report.generate(comparison)
        assert "ERROR COMPARISON" in result
        assert "Baseline errors:  1" in result
        assert "Experiment errors: 2" in result

    def test_generate_wrong_type_raises(self) -> None:
        """generate() raises TypeError for non-ExperimentComparison."""
        report = ComparisonReport()
        with pytest.raises(TypeError, match="ExperimentComparison"):
            report.generate("not a comparison")

    def test_generate_to_file(self, comparison: Any, tmp_path: Path) -> None:
        """generate_to_file() writes to a file."""
        report = ComparisonReport()
        output_path = tmp_path / "comparison.txt"
        result_path = report.generate_to_file(comparison, output_path)

        assert result_path.exists()
        content = result_path.read_text(encoding="utf-8")
        assert "Experiment Comparison Report" in content

    def test_generate_to_file_replaces_non_txt_extension(
        self, comparison: Any, tmp_path: Path
    ) -> None:
        """generate_to_file() replaces non-.txt suffixes with .txt."""
        report = ComparisonReport()
        output_path = tmp_path / "comparison.log"
        result_path = report.generate_to_file(comparison, output_path)

        assert result_path == tmp_path / "comparison.txt"
        assert result_path.exists()
        content = result_path.read_text(encoding="utf-8")
        assert "Experiment Comparison Report" in content

    def test_generate_to_file_creates_directory(
        self, comparison: Any, tmp_path: Path
    ) -> None:
        """generate_to_file() creates parent directories."""
        report = ComparisonReport()
        output_path = tmp_path / "subdir" / "comparison.txt"
        result_path = report.generate_to_file(comparison, output_path)

        assert result_path.exists()
        assert result_path.parent.exists()


def test_metric_scored_on_one_side_only_is_not_a_regression() -> None:
    """A metric with no score in one run (e.g. a warm cache run) isn't 0.0."""
    baseline = PipelineResult(
        results=[
            EvaluationResult(
                question="Q1", answer="A1", metrics={"f1": 0.8, "latency": 0.9}
            ),
        ],
        summary={"total": 1},
    )
    experiment = PipelineResult(
        results=[EvaluationResult(question="Q1", answer="A1", metrics={"f1": 0.8})],
        summary={"total": 1},
    )
    result = ComparisonReport().generate(
        ExperimentComparison(
            baseline_name="cold",
            experiment_name="warm",
            baseline_results=baseline,
            experiment_results=experiment,
        )
    )

    assert "Metrics regressed: 0" in result
    assert "Not compared:      1" in result
    latency_line = next(line for line in result.splitlines() if "latency" in line)
    assert "n/a" in latency_line
    assert "-0.9000" not in latency_line


def _run(summary: dict[str, Any] | None = None, **metrics: float) -> PipelineResult:
    return PipelineResult(
        results=[EvaluationResult(question="Q", answer="A", metrics=metrics)],
        summary=summary or {},
    )


@pytest.mark.parametrize(
    "summary", [{}, {"lower_is_better_metrics": ["hallucination"]}]
)
def test_less_hallucination_is_an_improvement(summary: dict[str, Any]) -> None:
    """Also for reports saved before the direction was recorded (``{}``)."""
    text = ComparisonReport().generate(
        ExperimentComparison(
            baseline_name="old",
            experiment_name="new",
            baseline_results=_run(summary, hallucination=0.8),
            experiment_results=_run(summary, hallucination=0.1),
        )
    )

    assert "Metrics improved:  1" in text
    assert "Metrics regressed: 0" in text
    assert "-0.7000  (lower is better)" in text
    assert "Baseline overall:    0.2000" in text
    assert ">> WINNER: new" in text


def test_ranking_prefers_less_hallucination() -> None:
    comparison = MultiExperimentComparison(
        names=["bad", "good"],
        results=[_run(hallucination=0.9, f1=0.5), _run(hallucination=0.1, f1=0.5)],
    )

    ranked = ComparisonReport().rank(comparison)
    text = ComparisonReport().generate(comparison)

    assert [r.name for r in ranked] == ["good", "bad"]
    assert ranked[0].overall == pytest.approx(0.7)
    assert "0.1000*" in text
    assert "0.9000*" not in text


def _json_export(
    scores: list[float], *, include_examples: bool = True, max_examples: int = 1
) -> dict[str, Any]:
    config = Config(
        dataset=DatasetConfig(path="d.json"),
        llm=LLMConfig(provider="mock", model="mock"),
        retriever=RetrieverConfig(provider="mock"),
        report=ReportConfig(
            include_examples=include_examples, max_examples=max_examples
        ),
    )
    results = [
        EvaluationResult(
            question=f"q{i}",
            answer=f"a{i}",
            ground_truth=f"g{i}",
            contexts=[],
            metrics={"f1": score},
        )
        for i, score in enumerate(scores)
    ]
    summary = {
        "total_items": len(scores),
        "successful_evaluations": len(scores),
        "failed_evaluations": 0,
        "metrics_summary": {"f1": sum(scores) / len(scores)},
    }
    export = JSONReport().generate(
        EvaluationReport(
            config=config,
            result=PipelineResult(results=results, summary=summary, errors=[]),
            summary=summary,
            metadata={},
        )
    )
    return cast("dict[str, Any]", json.loads(export))


@pytest.mark.parametrize(
    ("include_examples", "max_examples"),
    [(True, 1), (False, 10)],
)
def test_truncated_json_export_uses_summary_metrics_and_counts(
    include_examples: bool, max_examples: int
) -> None:
    data_a = _json_export(
        [1.0, 0.0], include_examples=include_examples, max_examples=max_examples
    )
    data_b = _json_export(
        [0.4, 1.0], include_examples=include_examples, max_examples=max_examples
    )
    report = ExperimentComparison(
        baseline_name="run_a",
        experiment_name="run_b",
        baseline_results=ReportManager.reconstruct(data_a).result,
        experiment_results=ReportManager.reconstruct(data_b).result,
    )

    text = ComparisonReport().generate(report)

    assert "0.5000" in text
    assert "0.7000" in text
    assert ">> WINNER: run_b" in text
    assert "Baseline results:   2" in text
    assert "Experiment results: 2" in text


def test_summary_metrics_take_precedence_without_falling_back_on_empty() -> None:
    result = PipelineResult(
        results=[EvaluationResult(question="Q", answer="A", metrics={"f1": 0.2})],
        summary={
            "metrics_summary": {},
            "metrics": {"f1": 0.9},
            "total_items": 4,
        },
    )
    text = ComparisonReport().generate(ExperimentComparison("a", "b", result, result))
    ranked = ComparisonReport().rank(MultiExperimentComparison(["a"], [result]))

    assert "No metrics available for comparison." in text
    assert "Baseline results:   4" in text
    assert ranked[0].metrics == {}
    assert ranked[0].items == 4


def test_metrics_summary_key_precedes_metrics_and_item_averages() -> None:
    baseline = PipelineResult(
        results=[EvaluationResult(question="Q", answer="A", metrics={"f1": 0.1})],
        summary={"metrics_summary": {"f1": 0.5}, "metrics": {"f1": 0.9}},
    )
    experiment = PipelineResult(
        results=[EvaluationResult(question="Q", answer="A", metrics={"f1": 0.1})],
        summary={"metrics_summary": {"f1": 0.7}, "metrics": {"f1": 0.2}},
    )

    text = ComparisonReport().generate(
        ExperimentComparison("old", "new", baseline, experiment)
    )

    assert "0.5000" in text
    assert "0.7000" in text
    assert ">> WINNER: new" in text


@pytest.mark.parametrize("summary", [None, "bad", []])
def test_odd_summary_types_fall_back_to_item_averages(summary: Any) -> None:
    baseline = PipelineResult(
        results=[EvaluationResult(question="Q", answer="A", metrics={"f1": 0.2})],
        summary=cast("dict[str, Any]", summary),
    )
    experiment = PipelineResult(
        results=[EvaluationResult(question="Q", answer="A", metrics={"f1": 0.8})],
        summary=cast("dict[str, Any]", summary),
    )

    text = ComparisonReport().generate(
        ExperimentComparison("old", "new", baseline, experiment)
    )

    assert "0.2000" in text
    assert "0.8000" in text
    assert ">> WINNER: new" in text
    assert "Baseline results:   1" in text


@pytest.mark.parametrize(
    "summary",
    [
        {"metrics_summary": None},
        {"metrics_summary": None, "metrics": {"f1": 0.9}},
        {"metrics": ["bad"]},
    ],
)
def test_unusable_summary_metrics_do_not_fall_back(summary: dict[str, Any]) -> None:
    result = PipelineResult(
        results=[EvaluationResult(question="Q", answer="A", metrics={"f1": 0.5})],
        summary=summary,
    )

    text = ComparisonReport().generate(
        ExperimentComparison("old", "new", result, result)
    )

    assert "No metrics available for comparison." in text
    assert "Baseline results:   1" in text


def test_non_finite_and_overflowing_summary_metrics_are_skipped() -> None:
    result = PipelineResult(
        results=[EvaluationResult(question="Q", answer="A", metrics={"f1": 0.2})],
        summary={
            "metrics_summary": {
                "ok": 0.5,
                "nan": float("nan"),
                "inf": float("inf"),
                "huge": 10**400,
            }
        },
    )

    text = ComparisonReport().generate(
        ExperimentComparison("old", "new", result, result)
    )

    assert "ok" in text
    assert "0.5000" in text
    assert "nan" not in text
    assert "inf" not in text
    assert "huge" not in text


@pytest.mark.parametrize("total_items", [-1, True, "2", None])
def test_invalid_total_items_falls_back_to_result_count(total_items: Any) -> None:
    result = PipelineResult(
        results=[EvaluationResult(question="Q", answer="A", metrics={"f1": 0.5})],
        summary={"metrics_summary": {"f1": 0.5}, "total_items": total_items},
    )

    text = ComparisonReport().generate(
        ExperimentComparison("old", "new", result, result)
    )
    ranked = ComparisonReport().rank(MultiExperimentComparison(["old"], [result]))

    assert "Baseline results:   1" in text
    assert ranked[0].items == 1


def test_bool_metric_scores_are_skipped() -> None:
    result = PipelineResult(
        results=[EvaluationResult(question="Q", answer="A", metrics={"f1": 0.5})],
        summary={
            "metrics_summary": {"ok": 0.5, "flag_true": True, "flag_false": False}
        },
    )

    text = ComparisonReport().generate(
        ExperimentComparison("old", "new", result, result)
    )

    assert "ok" in text
    assert "0.5000" in text
    assert "flag_true" not in text
    assert "flag_false" not in text


def test_summary_metrics_key_used_when_metrics_summary_absent() -> None:
    baseline = PipelineResult(
        results=[EvaluationResult(question="Q", answer="A", metrics={"f1": 0.1})],
        summary={"metrics": {"f1": 0.4}, "total_items": 3},
    )
    experiment = PipelineResult(
        results=[EvaluationResult(question="Q", answer="A", metrics={"f1": 0.1})],
        summary={"metrics": {"f1": 0.9}, "total_items": 3},
    )

    text = ComparisonReport().generate(
        ExperimentComparison("old", "new", baseline, experiment)
    )

    assert "0.4000" in text
    assert "0.9000" in text
    assert ">> WINNER: new" in text
    assert "Baseline results:   3" in text
