"""Tests for ComparisonReport generator."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from openagent_eval.core.pipeline import EvaluationResult, PipelineResult
from openagent_eval.reports.base import (
    ExperimentComparison,
    MultiExperimentComparison,
)
from openagent_eval.reports.comparison import ComparisonReport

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
