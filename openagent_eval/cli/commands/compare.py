"""Compare command for OpenAgent Eval."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import typer
from rich.console import Console  # noqa: B008

from openagent_eval.cli.context import get_context
from openagent_eval.cli.utils.constants import DEFAULT_OUTPUT_DIR
from openagent_eval.cli.utils.helpers import resolve_report_id
from openagent_eval.exceptions.cli import CommandError
from openagent_eval.reports.base import ExperimentComparison
from openagent_eval.reports.comparison import (
    ComparisonReport,
    comparison_metric_averages,
)
from openagent_eval.reports.manager import ReportManager

if TYPE_CHECKING:
    from openagent_eval.core.engine import EvaluationReport

console = Console()


def compare_command(
    experiment_a: str = typer.Argument(
        help="First experiment ID or path.",
    ),
    experiment_b: str = typer.Argument(
        help="Second experiment ID or path.",
    ),
    metrics: list[str] | None = typer.Option(  # noqa: B008
        None,
        "--metrics",
        "-m",
        help="Specific metrics to compare (default: all).",
    ),
    output_dir: str | None = typer.Option(  # noqa: B008
        None,
        "--output-dir",
        "-d",
        help="Directory where reports are stored (default: ./reports).",
    ),
) -> None:
    """Compare two evaluation experiments side by side.

    Args:
        experiment_a (str): First experiment ID (UUID) or name/path.
        experiment_b (str): Second experiment ID (UUID) or name/path.
        metrics (list[str] | None): Specific metrics to compare. If None, compares all.
            Defaults to None.
        output_dir (str | None): Directory where reports are stored. If not specified,
            defaults to the project's standard reports directory (./reports).

    Returns:
        None. Prints a side-by-side terminal comparison report, or outputs JSON
        to standard output if configured.
        Raises typer.Exit(code=1) if either experiment ID or path is invalid.

    Example:
        $ oaeval compare latest "latest^"
    """
    ctx = get_context()

    if not ctx.json_output:
        console.print("[bold blue]OpenAgent Eval[/bold blue] - Experiment Comparison")
        console.print(f"[dim]Comparing: {experiment_a} vs {experiment_b}[/dim]\n")

    manager = ReportManager()
    reports_dir = Path(output_dir) if output_dir else DEFAULT_OUTPUT_DIR

    try:
        data_a = resolve_report_id(experiment_a, reports_dir, manager)
    except CommandError as e:
        console.print(f"[red]Error:[/red] {e.message}")
        raise typer.Exit(code=e.exit_code) from None

    try:
        data_b = resolve_report_id(experiment_b, reports_dir, manager)
    except CommandError as e:
        console.print(f"[red]Error:[/red] {e.message}")
        raise typer.Exit(code=e.exit_code) from None

    selected = set(metrics or [])
    _normalize_legacy_metrics(data_a)
    _normalize_legacy_metrics(data_b)
    if ctx.json_output:
        _output_json_comparison(data_a, data_b, experiment_a, experiment_b, selected)
        return

    # Reconstruct EvaluationReports and extract PipelineResults
    report_a = manager.reconstruct(data_a)
    report_b = manager.reconstruct(data_b)
    if selected:
        for report in (report_a, report_b):
            _filter_metrics(report, selected)

    # Create ExperimentComparison (needs PipelineResult objects)
    comparison = ExperimentComparison(
        baseline_name=experiment_a,
        experiment_name=experiment_b,
        baseline_results=report_a.result,
        experiment_results=report_b.result,
    )

    # Generate comparison
    generator = ComparisonReport()
    comparison_output = generator.generate(comparison)

    # Rows can be wider than the terminal, and wrapping breaks the table
    console.print(comparison_output, soft_wrap=True)


def _output_json_comparison(
    data_a: dict[str, Any],
    data_b: dict[str, Any],
    name_a: str,
    name_b: str,
    selected: set[str] | None = None,
) -> None:
    """Output comparison as JSON.

    Args:
        data_a: First report data.
        data_b: Second report data.
        name_a: First experiment name.
        name_b: Second experiment name.
        selected: Metric names to retain, or all when empty.
    """
    import json

    output_data = {
        "experiment_a": {
            "name": name_a,
            "report_id": data_a.get("report_id", "unknown"),
            "created_at": data_a.get("created_at", "unknown"),
        },
        "experiment_b": {
            "name": name_b,
            "report_id": data_b.get("report_id", "unknown"),
            "created_at": data_b.get("created_at", "unknown"),
        },
    }

    # Add scores if available
    if "scores" in data_a:
        output_data["experiment_a"]["scores"] = data_a["scores"]
    if "scores" in data_b:
        output_data["experiment_b"]["scores"] = data_b["scores"]

    # Add metrics if available
    for key, data in (("experiment_a", data_a), ("experiment_b", data_b)):
        metrics = _json_comparison_metrics(data)
        if metrics is not None:
            output_data[key]["metrics"] = {
                name: value
                for name, value in metrics.items()
                if not selected or name in selected
            }

    typer.echo(json.dumps(output_data, indent=2, default=str))


def _normalize_legacy_metrics(data: dict[str, Any]) -> None:
    """Lift legacy top-level metrics into summary when no items remain."""
    summary = data.get("summary")
    if isinstance(summary, dict) and (
        "metrics_summary" in summary or "metrics" in summary
    ):
        return
    results = data.get("results")
    legacy = data.get("metrics")
    if not isinstance(legacy, dict) or (isinstance(results, list) and results):
        return
    if not isinstance(summary, dict):
        summary = {}
        data["summary"] = summary
    summary["metrics"] = legacy


def _json_comparison_metrics(data: dict[str, Any]) -> dict[str, float] | None:
    """Full-run averages for JSON output, matching ComparisonReport."""
    summary = data.get("summary")
    if isinstance(summary, dict) and (
        "metrics_summary" in summary or "metrics" in summary
    ):
        return comparison_metric_averages(summary, [])
    results = data.get("results")
    if isinstance(results, list) and results:
        return comparison_metric_averages(summary, results)
    return None


def _filter_metrics(report: EvaluationReport, selected: set[str]) -> None:
    """Keep only selected metrics in the report summary and its items."""
    summary = report.result.summary
    if isinstance(summary, dict):
        for key in ("metrics_summary", "metrics"):
            metrics = summary.get(key)
            if isinstance(metrics, dict):
                summary[key] = {
                    name: score for name, score in metrics.items() if name in selected
                }
    for item in report.result.results:
        item.metrics = {
            name: score for name, score in item.metrics.items() if name in selected
        }
