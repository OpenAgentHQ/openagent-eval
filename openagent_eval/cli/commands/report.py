"""Report command for OpenAgent Eval."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import typer
from rich.console import Console

from openagent_eval.cli.context import get_context
from openagent_eval.cli.utils.constants import DEFAULT_OUTPUT_DIR
from openagent_eval.cli.utils.helpers import get_report_generator, resolve_report_id
from openagent_eval.exceptions.cli import CommandError
from openagent_eval.reports._config import report_config
from openagent_eval.reports.manager import ReportManager
from openagent_eval.reports.terminal import TerminalReport

console = Console()


def report_command(
    report_id: str = typer.Argument(
        help="Report ID or 'latest' for the most recent report.",
    ),
    output: str = typer.Option(
        "terminal",
        "--output",
        "-o",
        help="Output format (terminal, markdown, html, json).",
    ),
    output_dir: str | None = typer.Option(
        None,
        "--output-dir",
        "-d",
        help="Directory where reports are stored (default: ./reports).",
    ),
) -> None:
    """View and display evaluation reports in various formats.

    Args:
        report_id (str): Report ID (UUID) or 'latest' to view the most recent report.
        output (str): Output format to render the report. Must be one of:
            'terminal', 'markdown', 'html', or 'json'. Defaults to 'terminal'.
        output_dir (str | None): Directory where reports are stored. If not specified,
            defaults to the project's standard reports directory (./reports).

    Returns:
        None. Renders the report content directly to the console.
        Raises typer.Exit(code=1) if report directory is missing or the ID is invalid.
        Raises typer.Exit(code=2) if the report format requested is not supported.

    Example:
        $ oaeval report latest --output markdown
    """
    ctx = get_context()

    if not ctx.json_output and output == "terminal":
        console.print("[bold blue]OpenAgent Eval[/bold blue] - Report Viewer")
        console.print(f"[dim]Report: {report_id}[/dim]\n")

    manager = ReportManager()
    reports_dir = Path(output_dir) if output_dir else DEFAULT_OUTPUT_DIR

    try:
        data = resolve_report_id(report_id, reports_dir, manager)
    except CommandError as e:
        console.print(f"[red]Error:[/red] {e.message}")
        raise typer.Exit(code=e.exit_code) from None

    evaluation_report = manager.reconstruct(data)

    # Handle JSON output
    if ctx.json_output or output == "json":
        _output_json_report(evaluation_report, data)
        return

    try:
        generator = get_report_generator(output)
    except CommandError as e:
        console.print(f"[red]Error:[/red] {e.message}")
        raise typer.Exit(code=e.exit_code) from None

    if output == "terminal":
        gen = TerminalReport()
        gen.print_report(evaluation_report)
        console.print(f"\n[dim]Report ID: {data.get('report_id', 'unknown')}[/dim]")
    else:
        # Write the document verbatim, without Rich markup, wrapping or newline conversion.
        report_content = generator.generate(evaluation_report)
        typer.echo(report_content.encode("utf-8"), nl=False)


def _output_json_report(report: object, data: dict[str, Any]) -> None:
    """Output report as JSON.

    Args:
        report: Evaluation report object.
        data: Raw report data dict.
    """
    import json

    # Extract useful fields from the report
    output_data = {
        "report_id": data.get("report_id", "unknown"),
        "created_at": data.get("created_at")
        or data.get("metadata", {}).get("timestamp", "unknown"),
    }

    # Add summary if available
    if hasattr(report, "summary"):
        output_data["summary"] = report.summary

    # Add raw data
    if "scores" in data:
        output_data["scores"] = data["scores"]
    if "metrics" in data:
        output_data["metrics"] = data["metrics"]
    if "config" in data or "configuration" in data:
        output_data["config"] = report_config(
            data.get("config") or data.get("configuration") or {}
        )

    typer.echo(json.dumps(output_data, indent=2, default=str))
