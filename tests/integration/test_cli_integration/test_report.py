"""Tests for oaeval report command."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

from openagent_eval.cli.main import app
from openagent_eval.cli.utils.helpers import get_report_generator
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
            "total": 1,
            "errors": 0,
            "metrics": {"faithfulness": 0.95, "latency": 0.5},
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
