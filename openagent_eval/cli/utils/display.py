"""CLI display helpers for OpenAgent Eval."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from rich.console import Console
from rich.markup import escape
from rich.table import Table

from openagent_eval.utils.summary import describe_measurement_failures

if TYPE_CHECKING:
    from pathlib import Path

console = Console()


def display_run_result(
    report: Any,
    format_name: str,
    report_path: Path,
    output_dir: Path,
    verbose: bool,
    format_file: Path | None = None,
) -> None:
    """Display the evaluation run result.

    Args:
        report: Evaluation report object.
        format_name: Output format name.
        report_path: Path to saved report.
        output_dir: Output directory.
        verbose: Whether verbose output is enabled.
        format_file: Path to format-specific output file.
    """
    console.print("\n[green]OK[/green] Evaluation complete!")

    if hasattr(report, "summary"):
        summary = report.summary
        total = summary.get("total_items", summary.get("total", 0))
        errors = summary.get("failed_evaluations", summary.get("errors", 0))
        console.print(f"[dim]Items: {total} | Errors: {errors}[/dim]")
        for warning in describe_measurement_failures(summary):
            console.print(f"[yellow]Warning:[/yellow] {escape(warning)}")

    console.print(f"[dim]Report saved to: {report_path}[/dim]")
    if format_file is not None:
        console.print(
            f"[dim]{format_name.capitalize()} report saved to: {format_file}[/dim]"
        )


def display_report_list(
    reports: list[dict[str, str]],
    limit: int,
    output_filter: str | None,
    output_dir: Path,
    manager: Any,
) -> None:
    """Display a table of evaluation reports.

    Args:
        reports: List of report dictionaries.
        limit: Maximum number of reports to show.
        output_filter: Filter by output format.
        output_dir: Reports directory.
        manager: Report manager instance.
    """
    if not reports:
        console.print("[yellow]No evaluations found.[/yellow]")
        return

    if output_filter:
        filtered: list[dict[str, str]] = []
        for r in reports:
            try:
                data = manager.load_report(r["report_id"], output_dir)
                report_format = (
                    data.get("config", {}).get("report", {}).get("output", "terminal")
                )
                if report_format == output_filter:
                    filtered.append(r)
            except (FileNotFoundError, KeyError):
                continue
        reports = filtered

    reports = reports[:limit]

    table = Table(title="Recent Evaluations")
    table.add_column("ID", style="cyan")
    table.add_column("Date", style="green")
    table.add_column("Config", style="yellow")
    table.add_column("Status", style="bold")

    for r in reports:
        report_id = r["report_id"]
        created_at = r.get("created_at", "unknown")
        config_name = "unknown"
        status = "OK"
        try:
            data = manager.load_report(report_id, output_dir)
            config_name = (
                data.get("config", {}).get("dataset", {}).get("path", "unknown")
            )
            errors = data.get("errors", [])
            status = "[green]OK[/green]" if not errors else "[red]FAILED[/red]"
        except (FileNotFoundError, KeyError):
            status = "[yellow]UNKNOWN[/yellow]"

        if created_at and "T" in created_at:
            created_at = created_at.split("T")[0]

        table.add_row(report_id, created_at, config_name, status)

    console.print(table)
    console.print(f"\n[dim]Showing {len(reports)} evaluations[/dim]")
