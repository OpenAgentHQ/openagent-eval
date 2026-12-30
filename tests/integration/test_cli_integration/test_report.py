"""Tests for oaeval report command."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

from openagent_eval.cli.main import app
from openagent_eval.cli.utils.helpers import get_report_generator
from openagent_eval.config.models import (
    Config,
    DatasetConfig,
    LLMConfig,
    RetrieverConfig,
)
from openagent_eval.core.engine import EvaluationReport
from openagent_eval.core.pipeline import EvaluationResult, PipelineResult
from openagent_eval.reports.manager import ReportManager

if TYPE_CHECKING:
    from pathlib import Path

    from typer.testing import CliRunner


def _create_sample_report(
    reports_dir: Path, report_id: str = "test_report", question: str = "What is Python?"
) -> Path:
    """Create a sample report JSON file for testing."""
    report_data = {
        "report_id": report_id,
        "created_at": "2026-07-08T00:00:00Z",
        "config": {
            "dataset": {"path": "data/questions.json"},
            "llm": {"provider": "openai", "model": "gpt-4o"},
            "report": {"output": "terminal"},
        },
        "results": [
            {
                "question": question,
                "answer": "Python is a programming language.",
                "ground_truth": "Python is a programming language.",
                "contexts": ["Python is a high-level programming language."],
                "metrics": {"faithfulness": 0.95, "latency": 0.5},
            }
        ],
        "summary": {
            "total_items": 1,
            "successful_evaluations": 1,
            "failed_evaluations": 0,
            "metrics_summary": {"faithfulness": 0.95, "latency": 0.5},
        },
        "errors": [],
        "metadata": {"version": "0.1.0", "engine": "openagent-eval"},
    }

    report_path = reports_dir / f"{report_id}.json"
    report_path.write_text(json.dumps(report_data, indent=2), encoding="utf-8")
    return report_path


def test_report_displays_output(runner: CliRunner, reports_dir: Path) -> None:
    """report command shows results for a valid report ID."""
    _create_sample_report(reports_dir, "test_001")

    result = runner.invoke(
        app,
        [
            "report",
            "test_001",
            "--output",
            "terminal",
            "--output-dir",
            str(reports_dir),
        ],
    )

    assert result.exit_code == 0
    assert "Report Viewer" in result.stdout
    assert "Report ID: test_001" in result.stdout


@pytest.mark.parametrize("output", ["markdown", "html"])
@pytest.mark.parametrize("marker", ["[text]", "[/x]"])
def test_report_stdout_matches_generator(
    runner: CliRunner, reports_dir: Path, output: str, marker: str
) -> None:
    """Redirected reports retain literal brackets and lines wider than the terminal."""
    question = f"What is {marker} in " + "a long section " * 10 + "of the café guide?"
    path = _create_sample_report(reports_dir, question=question)
    report = ReportManager.reconstruct(json.loads(path.read_text(encoding="utf-8")))

    # Each generator includes the current time in its output.
    with patch(f"openagent_eval.reports.{output}.datetime") as clock:
        clock.now.return_value = datetime(2026, 7, 8, tzinfo=UTC)
        expected = get_report_generator(output).generate(report)
        result = runner.invoke(
            app,
            ["report", "latest", "--output", output, "--output-dir", str(reports_dir)],
        )

    assert result.exit_code == 0
    assert question in expected
    assert result.stdout_bytes == expected.encode("utf-8")


def test_report_latest(runner: CliRunner, reports_dir: Path) -> None:
    """report command handles 'latest' keyword."""
    _create_sample_report(reports_dir, "latest_test")

    result = runner.invoke(
        app,
        ["report", "latest", "--output-dir", str(reports_dir)],
    )

    assert result.exit_code == 0


def test_report_missing_report(runner: CliRunner) -> None:
    """report command handles missing report gracefully."""
    result = runner.invoke(app, ["report", "nonexistent_report"])

    # Should fail with error message
    assert result.exit_code != 0


def test_report_json_emits_documented_schema(
    runner: CliRunner, reports_dir: Path
) -> None:
    """--output json includes results, errors, metadata, and configuration."""
    config = Config(
        dataset=DatasetConfig(path="d.json"),
        llm=LLMConfig(provider="mock", model="mock"),
        retriever=RetrieverConfig(
            provider="mock", settings={"api_key": "secret-value", "k": 3}
        ),
    )
    report = EvaluationReport(
        config=config,
        result=PipelineResult(
            results=[
                EvaluationResult(
                    question="q1",
                    answer="a1",
                    ground_truth="gt1",
                    contexts=["ctx1"],
                    metrics={"exact_match": 1.0},
                    metadata={"id": 1},
                )
            ],
            summary={"metrics": {"exact_match": 1.0}},
            errors=[
                {
                    "item": {"question": "q2"},
                    "error": "boom",
                    "error_type": "ProviderExecutionError",
                }
            ],
        ),
        summary={
            "total_items": 2,
            "successful_evaluations": 1,
            "failed_evaluations": 1,
            "metrics_summary": {"exact_match": 1.0},
            "average_latency_ms": 3500.0,
        },
        metadata={"version": "1.1.1", "engine": "openagent-eval", "title": "Test"},
    )
    saved_path = ReportManager().save_report(report, reports_dir, report_id="r1")
    saved = json.loads(saved_path.read_text(encoding="utf-8"))

    result = runner.invoke(
        app,
        ["report", "r1", "--output", "json", "--output-dir", str(reports_dir)],
    )

    assert result.exit_code == 0
    output = json.loads(result.stdout)
    assert output["report_id"] == "r1"
    assert output["created_at"] == saved["created_at"]
    assert output["metadata"]["engine"] == "openagent-eval"
    assert output["metadata"]["title"] == "Test"
    assert output["summary"]["total_items"] == 2
    assert output["summary"].get("average_latency_ms", 0) == 3500.0
    assert output["results"] == saved["results"]
    assert output["errors"] == saved["errors"]
    assert output["configuration"]["dataset"]["path"] == "d.json"
    assert output["configuration"]["llm"]["provider"] == "mock"
    assert output["configuration"]["retriever"]["settings"] == {"k": 3}
    assert output["failure_analysis"] == {
        "total_errors": 1,
        "error_breakdown": {"ProviderExecutionError": 1},
    }
    assert "secret-value" not in result.stdout


def test_report_json_omits_failure_analysis_without_errors(
    runner: CliRunner, reports_dir: Path
) -> None:
    """failure_analysis is present only when the report has errors."""
    _create_sample_report(reports_dir, "clean_report")

    result = runner.invoke(
        app,
        [
            "report",
            "clean_report",
            "--output",
            "json",
            "--output-dir",
            str(reports_dir),
        ],
    )

    assert result.exit_code == 0
    output = json.loads(result.stdout)
    assert output["summary"]["total_items"] == 1
    assert output["summary"]["successful_evaluations"] == 1
    assert output["summary"]["failed_evaluations"] == 0
    assert output["summary"]["metrics_summary"] == {
        "faithfulness": 0.95,
        "latency": 0.5,
    }
    assert output["results"][0]["question"] == "What is Python?"
    assert output["errors"] == []
    assert "failure_analysis" not in output
