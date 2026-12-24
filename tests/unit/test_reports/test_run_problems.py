"""Reports must show failed retrievals and the direction of each metric (#460)."""

from __future__ import annotations

import io
import json
import re
from typing import TYPE_CHECKING

import pytest
from rich.console import Console

from openagent_eval.core.engine import EvaluationReport
from openagent_eval.core.pipeline import EvaluationResult, PipelineResult
from openagent_eval.reports.html import HTMLReport
from openagent_eval.reports.json_report import JSONReport
from openagent_eval.reports.manager import ReportManager
from openagent_eval.reports.markdown import MarkdownReport
from openagent_eval.reports.terminal import TerminalReport
from openagent_eval.utils.metric_direction import lower_is_better_metrics

if TYPE_CHECKING:
    from pathlib import Path

    from openagent_eval.config.models import Config


@pytest.fixture
def report(sample_config: Config) -> EvaluationReport:
    return EvaluationReport(
        config=sample_config,
        result=PipelineResult(),
        summary={
            "total_items": 3,
            "metrics_summary": {"hallucination": 0.1, "f1_score": 0.5},
            "retrieval_failures": 2,
            "retrieval_error": "connection\nrefused [db]",
        },
    )


def _printed(report: EvaluationReport, *, color: bool = False) -> str:
    generator = TerminalReport()
    generator.console = Console(file=io.StringIO(), width=200, force_terminal=color)
    generator.print_report(report)
    output: str = generator.console.file.getvalue()  # type: ignore[attr-defined]
    return output


@pytest.mark.parametrize(
    "render",
    [
        TerminalReport().generate,
        MarkdownReport().generate,
        HTMLReport().generate,
        _printed,
    ],
    ids=["terminal-file", "markdown", "html", "terminal"],
)
def test_text_reports_show_failed_retrievals_and_direction(
    render: object, report: EvaluationReport
) -> None:
    text = render(report)  # type: ignore[operator]

    assert "2 items. First reason: connection refused [db]" in text
    assert "(lower is better)" in text


def test_colours_and_overall_follow_the_direction(report: EvaluationReport) -> None:
    markdown = MarkdownReport().generate(report)
    html = HTMLReport().generate(report)

    assert "| hallucination (lower is better) | 🟢 0.1000 |" in markdown
    assert "**Overall Average Score: 0.7000**" in markdown
    assert '<span class="score score-high">0.1000</span>' in html
    assert re.search(r'value">0\.7000</div>\s*<div class="label">Overall Score', html)
    assert "\x1b[32m0.1000" in _printed(report, color=True)


def _html_with_one_item(config: Config, hallucination: float) -> str:
    item = EvaluationResult(
        question="What is RAG?",
        answer="Retrieval-augmented generation.",
        ground_truth="RAG combines retrieval with generation.",
        contexts=["RAG combines retrieval with generation."],
        metrics={"hallucination": hallucination},
        metadata={"id": 1},
    )
    summary = {
        "total_items": 1,
        "metrics_summary": {"hallucination": hallucination},
    }
    result = PipelineResult(results=[item], summary=summary)
    return HTMLReport().generate(
        EvaluationReport(config=config, result=result, summary=summary)
    )


@pytest.mark.parametrize(
    ("score", "css_class"), [(0.0, "score-high"), (1.0, "score-low")]
)
def test_sample_result_colours_follow_the_direction(
    sample_config: Config, score: float, css_class: str
) -> None:
    html = _html_with_one_item(sample_config, score)
    pattern = rf'<span class="score (score-\w+)">\s*hallucination: {score:.4f}'

    match = re.search(pattern, html)

    assert match is not None
    assert match.group(1) == css_class


def test_json_report_keeps_the_first_retrieval_error(report: EvaluationReport) -> None:
    summary = json.loads(JSONReport().generate(report))["summary"]

    assert summary["retrieval_failures"] == 2
    assert summary["retrieval_error"] == "connection\nrefused [db]"


@pytest.mark.parametrize("lower", [[], ["error_rate"]])
def test_json_report_keeps_the_direction(
    report: EvaluationReport, lower: list[str], tmp_path: Path
) -> None:
    report.summary["lower_is_better_metrics"] = lower
    JSONReport().generate_to_file(report, tmp_path / "saved.json")

    saved = ReportManager().load_report("saved", tmp_path)["summary"]

    assert saved["lower_is_better_metrics"] == lower
    assert lower_is_better_metrics(saved) == set(lower)


def test_nothing_is_shown_when_retrieval_worked(report: EvaluationReport) -> None:
    report.summary["retrieval_failures"] = 0

    assert "Retrieval failed" not in MarkdownReport().generate(report)
