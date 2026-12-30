"""Find saved reports by ID or by position in the history."""

from __future__ import annotations

from typing import TYPE_CHECKING

from openagent_eval.exceptions.report import ReportNotFoundError

if TYPE_CHECKING:
    from pathlib import Path

    from openagent_eval.reports.manager import ReportManager

_POSITIONS = {"latest": 0, "latest^": 1}


def resolve_saved_id(
    report_id: str,
    output_dir: Path,
    manager: ReportManager,
    *,
    reports: list[dict[str, str]] | None = None,
) -> str:
    """Turn ``latest`` or ``latest^`` into a report ID; return other IDs as they are.

    A caller may supply an already inspected, newest-first report listing
    to avoid initiating a second directory scan.

    Raises:
        ReportNotFoundError: If there are too few saved reports.
    """
    position = _POSITIONS.get(report_id)
    if position is None:
        return report_id
    if reports is None:
        reports = manager.list_reports(output_dir)
    if not reports:
        raise ReportNotFoundError("No reports found")
    if position >= len(reports):
        raise ReportNotFoundError("No previous report found")
    return reports[position]["report_id"]
