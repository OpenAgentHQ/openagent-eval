"""Report command for OpenAgent Eval."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import typer
from rich.console import Console

from openagent_eval.cli.context import get_context
from openagent_eval.cli.utils.constants import DEFAULT_OUTPUT_DIR
from openagent_eval.cli.utils.helpers import get_report_generator, resolve_report_id
from openagent_eval.exceptions.cli import CommandError
from openagent_eval.reports.manager import ReportManager
from openagent_eval.reports.terminal import TerminalReport

if TYPE_CHECKING:
    from openagent_eval.core.engine import EvaluationReport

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


def _output_json_report(report: EvaluationReport, data: dict[str, Any]) -> None:
    """Output report in the documented JSONReport schema.

    Args:
        report: Reconstructed evaluation report.
        data: Raw report data dict.
    """
    import json

    from openagent_eval.reports.json_report import JSONReport

    output_data = json.loads(JSONReport().generate(report))
    output_data["report_id"] = data.get("report_id", "unknown")
    saved_metadata = data.get("metadata")
    saved_timestamp = (
        saved_metadata.get("timestamp") if isinstance(saved_metadata, dict) else None
    )
    output_data["created_at"] = data.get("created_at") or saved_timestamp or "unknown"

    typer.echo(json.dumps(output_data, indent=2, ensure_ascii=False, default=str))
