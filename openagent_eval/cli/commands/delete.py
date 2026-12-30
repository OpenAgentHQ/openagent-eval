"""Delete command for OpenAgent Eval."""

from __future__ import annotations

from pathlib import Path
from stat import S_ISREG
from typing import TYPE_CHECKING

import typer
from rich.console import Console
from rich.markup import escape
from rich.prompt import Confirm

from openagent_eval.cli.utils.constants import DEFAULT_OUTPUT_DIR
from openagent_eval.exceptions import ReportNotFoundError
from openagent_eval.reports.lookup import resolve_saved_id
from openagent_eval.reports.manager import ReportManager, parse_report_created_at

if TYPE_CHECKING:
    from os import stat_result

console = Console()


def delete_command(
    report_id: str = typer.Argument(
        help="Report ID, 'latest' for the newest report, 'latest^' for the previous "
        "report, or 'all'. In Windows cmd.exe, type \"latest^\" with double quotes: "
        "without them it means 'latest'.",
    ),
    output_dir: str | None = typer.Option(
        None,
        "--output-dir",
        "-d",
        help="Directory where reports are stored (default: ./reports).",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        "-f",
        help="Skip confirmation prompt.",
    ),
) -> None:
    """Delete a specific evaluation report or all reports.

    Args:
        report_id (str): Report ID, 'latest' for the newest report, 'latest^' for the previous report, or 'all'.
        output_dir (str | None): Directory where reports are stored. If not specified,
            defaults to the project's standard reports directory (./reports).
        force (bool): Skip confirmation prompt. Defaults to False.

    Returns:
        None. Deletes the report files on the disk.
        Raises typer.Exit(code=1) if report files are missing or OS/permission errors occur.

    Example:
        $ oaeval delete latest --force
    """
    console.print("[bold blue]OpenAgent Eval[/bold blue] - Delete Reports\n")

    manager = ReportManager()
    reports_dir = Path(output_dir) if output_dir else DEFAULT_OUTPUT_DIR

    # Handle 'all' case
    if report_id.lower() == "all":
        _delete_all_reports(manager, reports_dir, force)
        return

    expected_created_at = None
    if report_id in ("latest", "latest^"):
        report_id, expected_created_at = _resolve_position(
            report_id, manager, reports_dir
        )

    # Single report deletion
    _delete_single_report(
        report_id, manager, reports_dir, force, expected_created_at=expected_created_at
    )


def _resolve_position(
    report_id: str, manager: ReportManager, reports_dir: Path
) -> tuple[str, str]:
    unorderable: list[Path] = []
    try:
        reports = manager.list_reports(
            reports_dir, require_dated=True, unorderable=unorderable
        )
    except Exception as exc:
        console.print(f"[red]Error:[/red] Failed to list reports: {_display(exc)}")
        raise typer.Exit(code=1) from exc

    if unorderable:
        names = ", ".join(_display(path.name) for path in sorted(unorderable))
        console.print(
            f"[yellow]Warning:[/yellow] Cannot safely order unreadable or "
            f"undated reports: {names}"
        )
        console.print(
            "[red]Error:[/red] No files deleted. Inspect the files or "
            "specify the report ID explicitly."
        )
        raise typer.Exit(code=1)
    try:
        selected_id = resolve_saved_id(report_id, reports_dir, manager, reports=reports)
    except ReportNotFoundError as exc:
        console.print(f"[red]Error:[/red] {_display(exc)} with valid created_at")
        raise typer.Exit(code=1) from exc

    selected = next(report for report in reports if report["report_id"] == selected_id)
    created_at = selected["created_at"]
    selected_time = parse_report_created_at(created_at)
    tied_ids = [
        report["report_id"]
        for report in reports
        if parse_report_created_at(report["created_at"]) == selected_time
    ]
    if len(tied_ids) > 1:
        names = ", ".join(_display(name) for name in sorted(tied_ids))
        console.print(
            f"[red]Error:[/red] Reports have the same creation time: {names}. "
            "No files deleted. Specify the report ID explicitly."
        )
        raise typer.Exit(code=1)
    return selected_id, created_at


def _display(value: object) -> str:
    """Render positional report identifiers literally in the terminal."""
    text = str(value)
    return escape(text if text.isprintable() else repr(text))


def _fingerprint(stat: stat_result) -> tuple[int, int, int, int, int]:
    """Identify a regular file without depending on access time."""
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _is_saved_report(data: object) -> bool:
    if not isinstance(data, dict):
        return False
    payload_id = data.get("report_id")
    return (
        isinstance(payload_id, str)
        and bool(payload_id.strip())
        and parse_report_created_at(data.get("created_at")) is not None
    )


def _delete_single_report(
    report_id: str,
    manager: ReportManager,
    reports_dir: Path,
    force: bool,
    *,
    expected_created_at: str | None = None,
) -> None:
    """Delete a single report.

    Args:
        report_id: Report ID to delete.
        manager: Report manager instance.
        reports_dir: Reports directory.
        force: Skip confirmation.
        expected_created_at: Timestamp from the positional selection, if any.
    """
    positional = expected_created_at is not None
    display_id = _display(report_id)
    filename = Path(f"{report_id}.json")
    if not report_id or filename.name != f"{report_id}.json" or filename.drive:
        console.print("[red]Error:[/red] Specify a report ID, not a file path.")
        raise typer.Exit(code=1)
    report_path = reports_dir / filename

    # Select a regular file before attempting to read it. An explicit ID may
    # deliberately name a damaged report; a relative position never may.
    try:
        metadata = report_path.lstat()
        if not S_ISREG(metadata.st_mode):
            msg = "Selected report is not a regular file."
            raise OSError(msg)
        snapshot = _fingerprint(metadata)
    except FileNotFoundError as exc:
        console.print(f"[red]Error:[/red] Report not found: {display_id}")
        raise typer.Exit(code=1) from exc
    except (OSError, ValueError) as exc:
        console.print(
            f"[red]Error:[/red] Could not inspect selected report: {_display(exc)}"
        )
        raise typer.Exit(code=1) from exc

    try:
        data = manager.load_report(report_id, reports_dir)
    except FileNotFoundError as exc:
        console.print(f"[red]Error:[/red] Report not found: {display_id}")
        raise typer.Exit(code=1) from exc
    except (OSError, ValueError) as exc:
        if positional:
            console.print(
                f"[red]Error:[/red] Could not read selected report: {_display(exc)}"
            )
            raise typer.Exit(code=1) from exc
        console.print(
            f"[yellow]Warning:[/yellow] Could not read report: {_display(exc)}"
        )
        data = {}

    if positional:
        if not _is_saved_report(data):
            console.print(
                "[red]Error:[/red] Selected file is not a saved report with a valid "
                "created_at. No files deleted."
            )
            raise typer.Exit(code=1)
        if data.get("created_at") != expected_created_at:
            console.print(
                "[red]Error:[/red] Selected report changed. No files deleted."
            )
            raise typer.Exit(code=1)

    # Show report info
    created_at = data.get("created_at") if isinstance(data, dict) else None
    display_created_at = (
        _display(created_at)
        if parse_report_created_at(created_at) is not None
        else "unknown"
    )
    console.print(f"[bold]Report to delete:[/bold] {display_id}")
    console.print(f"[dim]Created: {display_created_at}[/dim]\n")

    # Confirm deletion
    if not force and not Confirm.ask("Are you sure you want to delete this report?"):
        console.print("[yellow]Aborted.[/yellow]")
        return

    # Delete the report
    try:
        if _fingerprint(report_path.lstat()) != snapshot:
            console.print(
                "[red]Error:[/red] Selected report changed. No files deleted."
            )
            raise typer.Exit(code=1)
        report_path.unlink()
        console.print(f"[green]OK[/green] Deleted report: {display_id}")
    except OSError as exc:
        error = _display(exc)
        console.print(f"[red]Error:[/red] Failed to delete report: {error}")
        raise typer.Exit(code=1) from exc


def _delete_all_reports(
    manager: ReportManager,
    reports_dir: Path,
    force: bool,
) -> None:
    """Delete all reports.

    Args:
        manager: Report manager instance.
        reports_dir: Reports directory.
        force: Skip confirmation.
    """
    # List all reports
    try:
        reports = manager.list_reports(reports_dir)
    except Exception as exc:
        console.print(f"[red]Error:[/red] Failed to list reports: {exc}")
        raise typer.Exit(code=1) from exc

    if not reports:
        console.print("[yellow]No reports found to delete.[/yellow]")
        return

    # Show count
    console.print(f"[bold]Found {len(reports)} report(s)[/bold]\n")

    # Confirm deletion
    if not force and not Confirm.ask(
        f"Are you sure you want to delete ALL {len(reports)} reports?"
    ):
        console.print("[yellow]Aborted.[/yellow]")
        return

    # Delete each report
    deleted = 0
    for report in reports:
        report_id = report.get("report_id", "unknown")
        try:
            report_path = reports_dir / f"{report_id}.json"
            if report_path.exists():
                report_path.unlink()
                deleted += 1
        except OSError:
            console.print(f"[yellow]Warning:[/yellow] Failed to delete: {report_id}")

    console.print(f"\n[green]OK[/green] Deleted {deleted} report(s)")
