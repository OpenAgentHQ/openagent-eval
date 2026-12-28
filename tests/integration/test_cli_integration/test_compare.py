"""Tests for oaeval compare command."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
from rich.text import Text

from openagent_eval.cli.main import app
from openagent_eval.config.models import (
    Config,
    DatasetConfig,
    LLMConfig,
    ReportConfig,
    RetrieverConfig,
)
from openagent_eval.core.engine import EvaluationReport
from openagent_eval.core.pipeline import EvaluationResult, PipelineResult
from openagent_eval.reports.json_report import JSONReport

if TYPE_CHECKING:
    from pathlib import Path

    from typer.testing import CliRunner


def _create_sample_report(
    reports_dir: Path, report_id: str, faithfulness: float = 0.9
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
                "question": "What is Python?",
                "answer": "Python is a programming language.",
                "ground_truth": "Python is a programming language.",
                "contexts": ["Python is a high-level programming language."],
                "metrics": {"faithfulness": faithfulness, "latency": 0.5},
            }
        ],
        "summary": {
            "total": 1,
            "errors": 0,
            "metrics": {"faithfulness": faithfulness, "latency": 0.5},
        },
        "errors": [],
        "metadata": {"version": "0.1.0", "engine": "openagent-eval"},
    }

    report_path = reports_dir / f"{report_id}.json"
    report_path.write_text(json.dumps(report_data, indent=2), encoding="utf-8")
    return report_path


def test_compare_shows_diff(runner: CliRunner, reports_dir: Path) -> None:
    """compare command shows side-by-side comparison."""
    _create_sample_report(reports_dir, "exp_a", faithfulness=0.85)
    _create_sample_report(reports_dir, "exp_b", faithfulness=0.92)

    result = runner.invoke(
        app,
        ["compare", "exp_a", "exp_b", "--output-dir", str(reports_dir)],
    )

    # Should not crash
    assert result.exit_code == 0


def test_compare_missing_report(runner: CliRunner) -> None:
    """compare command handles missing report gracefully."""
    result = runner.invoke(app, ["compare", "nonexistent_a", "nonexistent_b"])

    # Should fail with error message
    assert result.exit_code != 0


def test_compare_with_metrics_filter(runner: CliRunner, reports_dir: Path) -> None:
    """compare command respects --metrics filter."""
    _create_sample_report(reports_dir, "filter_a", faithfulness=0.80)
    _create_sample_report(reports_dir, "filter_b", faithfulness=0.90)

    result = runner.invoke(
        app,
        [
            "compare",
            "filter_a",
            "filter_b",
            "--metrics",
            "faithfulness",
            "--output-dir",
            str(reports_dir),
        ],
    )

    assert result.exit_code == 0
    assert "faithfulness" in result.output
    assert "latency" not in result.output


def test_previous_report_and_json_filter(runner, reports_dir):
    _create_sample_report(reports_dir, "first")
    path = _create_sample_report(reports_dir, "second")
    data = json.loads(path.read_text())
    data["created_at"] = "2026-07-09T00:00:00Z"
    path.write_text(json.dumps(data))
    result = runner.invoke(
        app,
        [
            "--json",
            "compare",
            "latest",
            "latest^",
            "-m",
            "latency",
            "-d",
            str(reports_dir),
        ],
    )
    assert result.exit_code == 0, result.output
    previous = json.loads(result.stdout)["experiment_b"]
    assert previous["report_id"] == "first"
    assert previous["metrics"] == {"latency": 0.5}


def _create_truncated_json_export(
    reports_dir: Path,
    report_id: str,
    scores: list[float],
    *,
    include_examples: bool = True,
) -> None:
    config = Config(
        dataset=DatasetConfig(path="data/questions.json"),
        llm=LLMConfig(provider="mock", model="mock"),
        retriever=RetrieverConfig(provider="mock"),
        report=ReportConfig(include_examples=include_examples, max_examples=1),
    )
    results = [
        EvaluationResult(
            question=f"Q{i}",
            answer=f"A{i}",
            ground_truth=f"G{i}",
            contexts=[],
            metrics={"f1": score, "latency": 0.5},
        )
        for i, score in enumerate(scores)
    ]
    summary = {
        "total_items": len(scores),
        "successful_evaluations": len(scores),
        "failed_evaluations": 0,
        "metrics_summary": {
            "f1": sum(scores) / len(scores),
            "latency": 0.5,
        },
    }
    export = JSONReport().generate(
        EvaluationReport(
            config=config,
            result=PipelineResult(results=results, summary=summary, errors=[]),
            summary=summary,
            metadata={},
        )
    )
    (reports_dir / f"{report_id}.json").write_text(export, encoding="utf-8")


@pytest.mark.parametrize("include_examples", [True, False])
def test_compare_text_and_json_agree_on_truncated_export(
    runner: CliRunner, reports_dir: Path, include_examples: bool
) -> None:
    _create_truncated_json_export(
        reports_dir, "trunc_a", [1.0, 0.0], include_examples=include_examples
    )
    _create_truncated_json_export(
        reports_dir, "trunc_b", [0.4, 1.0], include_examples=include_examples
    )

    text = runner.invoke(app, ["compare", "trunc_a", "trunc_b", "-d", str(reports_dir)])
    json_result = runner.invoke(
        app, ["--json", "compare", "trunc_a", "trunc_b", "-d", str(reports_dir)]
    )

    assert text.exit_code == 0, text.output
    plain = Text.from_ansi(text.output).plain
    assert "0.5000" in plain
    assert "0.7000" in plain
    assert ">> WINNER: trunc_b" in plain
    assert "Baseline results:   2" in plain
    assert "Experiment results: 2" in plain
    assert json_result.exit_code == 0, json_result.output
    payload = json.loads(json_result.stdout)
    assert payload["experiment_a"]["metrics"]["f1"] == 0.5
    assert payload["experiment_b"]["metrics"]["f1"] == 0.7


@pytest.mark.parametrize("include_examples", [True, False])
def test_compare_metrics_filter_applies_to_truncated_summary(
    runner: CliRunner, reports_dir: Path, include_examples: bool
) -> None:
    _create_truncated_json_export(
        reports_dir, "filter_trunc_a", [1.0, 0.0], include_examples=include_examples
    )
    _create_truncated_json_export(
        reports_dir, "filter_trunc_b", [0.4, 1.0], include_examples=include_examples
    )

    result = runner.invoke(
        app,
        [
            "compare",
            "filter_trunc_a",
            "filter_trunc_b",
            "--metrics",
            "f1",
            "-d",
            str(reports_dir),
        ],
    )

    json_result = runner.invoke(
        app,
        [
            "--json",
            "compare",
            "filter_trunc_a",
            "filter_trunc_b",
            "--metrics",
            "f1",
            "-d",
            str(reports_dir),
        ],
    )

    assert result.exit_code == 0, result.output
    plain = Text.from_ansi(result.output).plain
    assert "0.5000" in plain
    assert "0.7000" in plain
    assert "latency" not in plain
    assert json_result.exit_code == 0, json_result.output
    payload = json.loads(json_result.stdout)
    assert payload["experiment_a"]["metrics"] == {"f1": 0.5}
    assert payload["experiment_b"]["metrics"] == {"f1": 0.7}


def test_compare_json_falls_back_to_item_averages(
    runner: CliRunner, reports_dir: Path
) -> None:
    for report_id, score in (("fallback_a", 0.2), ("fallback_b", 0.8)):
        report = {
            "config": {
                "dataset": {"path": "data/questions.json"},
                "llm": {"provider": "mock", "model": "mock"},
            },
            "results": [
                {"question": "Q1", "answer": "A1", "metrics": {"f1": score}},
                {"question": "Q2", "answer": "A2", "metrics": {"f1": score}},
            ],
            "summary": {"total_items": 2},
            "errors": [],
        }
        (reports_dir / f"{report_id}.json").write_text(
            json.dumps(report), encoding="utf-8"
        )

    result = runner.invoke(
        app,
        ["--json", "compare", "fallback_a", "fallback_b", "-d", str(reports_dir)],
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["experiment_a"]["metrics"]["f1"] == 0.2
    assert payload["experiment_b"]["metrics"]["f1"] == 0.8


def test_compare_legacy_top_level_metrics_agree(
    runner: CliRunner, reports_dir: Path
) -> None:
    for report_id, score in (("legacy_a", 0.2), ("legacy_b", 0.8)):
        report = {
            "config": {
                "dataset": {"path": "data/questions.json"},
                "llm": {"provider": "mock", "model": "mock"},
            },
            "results": [],
            "summary": {"total_items": 1},
            "metrics": {"f1": score},
            "errors": [],
        }
        (reports_dir / f"{report_id}.json").write_text(
            json.dumps(report), encoding="utf-8"
        )

    text = runner.invoke(
        app, ["compare", "legacy_a", "legacy_b", "-d", str(reports_dir)]
    )
    json_result = runner.invoke(
        app, ["--json", "compare", "legacy_a", "legacy_b", "-d", str(reports_dir)]
    )

    assert text.exit_code == 0, text.output
    plain = Text.from_ansi(text.output).plain
    assert "0.2000" in plain
    assert "0.8000" in plain
    assert ">> WINNER: legacy_b" in plain
    assert json_result.exit_code == 0, json_result.output
    payload = json.loads(json_result.stdout)
    assert payload["experiment_a"]["metrics"]["f1"] == 0.2
    assert payload["experiment_b"]["metrics"]["f1"] == 0.8
