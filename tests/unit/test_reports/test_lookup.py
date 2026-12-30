"""Tests for finding saved reports."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from openagent_eval.exceptions import ReportNotFoundError
from openagent_eval.reports.lookup import resolve_saved_id
from openagent_eval.reports.manager import ReportManager

if TYPE_CHECKING:
    from pathlib import Path


def save(folder: Path, name: str, day: int) -> None:
    data = {"created_at": f"2026-12-{day:02}T00:00:00+00:00"}
    (folder / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")


def test_positions_and_plain_ids(tmp_path: Path) -> None:
    save(tmp_path, "old", 1)
    save(tmp_path, "new", 2)
    manager = ReportManager()

    assert resolve_saved_id("latest", tmp_path, manager) == "new"
    assert resolve_saved_id("latest^", tmp_path, manager) == "old"
    assert resolve_saved_id("other", tmp_path, manager) == "other"


def test_too_few_reports(tmp_path: Path) -> None:
    with pytest.raises(ReportNotFoundError, match="No reports found"):
        resolve_saved_id("latest", tmp_path, ReportManager())

    save(tmp_path, "only", 1)
    with pytest.raises(ReportNotFoundError, match="No previous report found"):
        resolve_saved_id("latest^", tmp_path, ReportManager())


def test_position_uses_inspected_listing_without_reading_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = ReportManager()

    def unexpected_scan(*args: object, **kwargs: object) -> list[dict[str, str]]:
        pytest.fail("Selecting from a supplied listing must not rescan the directory")

    monkeypatch.setattr(manager, "list_reports", unexpected_scan)
    reports = [
        {"report_id": "new", "created_at": "2026-12-02"},
        {"report_id": "old", "created_at": "2026-12-01"},
    ]

    assert resolve_saved_id("latest", tmp_path, manager, reports=reports) == "new"
    assert resolve_saved_id("latest^", tmp_path, manager, reports=reports) == "old"
    with pytest.raises(ReportNotFoundError, match="No reports found"):
        resolve_saved_id("latest", tmp_path, manager, reports=[])


def save_export(folder: Path, name: str, month: int) -> None:
    """Write a report that keeps its time where the export format does."""
    data = {"metadata": {"timestamp": f"2025-{month:02}-01T00:00:00+00:00"}}
    (folder / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")


def test_uses_metadata_timestamp_without_created_at(tmp_path: Path) -> None:
    save_export(tmp_path, "january", 1)
    save_export(tmp_path, "june", 6)
    save_export(tmp_path, "march", 3)
    manager = ReportManager()

    listed = [r["report_id"] for r in manager.list_reports(tmp_path)]

    assert listed == ["june", "march", "january"]
    assert resolve_saved_id("latest^", tmp_path, manager) == "march"
    assert manager.get_latest_report(tmp_path)["metadata"]["timestamp"].startswith(
        "2025-06"
    )


def test_saved_reports_rank_ahead_of_newer_exports(tmp_path: Path) -> None:
    """`latest` must open the report that `oaeval delete latest` removes."""
    for name, day in (("run-A", 1), ("run-B", 2)):
        data = {"report_id": name, "created_at": f"2024-12-{day:02}T00:00:00+00:00"}
        (tmp_path / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
    save_export(tmp_path, "rag_eval_report", 6)
    manager = ReportManager()

    listed = [r["report_id"] for r in manager.list_reports(tmp_path)]
    deletable = manager.list_reports(tmp_path, require_dated=True)

    assert listed == ["run-B", "run-A", "rag_eval_report"]
    assert [r["report_id"] for r in deletable] == ["run-B", "run-A"]
    assert resolve_saved_id("latest", tmp_path, manager) == "run-B"
    assert resolve_saved_id("latest^", tmp_path, manager) == "run-A"
    assert manager.get_latest_report(tmp_path)["report_id"] == "run-B"


def test_report_id_breaks_ties_between_equal_times(tmp_path: Path) -> None:
    for name in ("m", "z", "a"):
        save(tmp_path, name, 1)
    manager = ReportManager()

    listed = [r["report_id"] for r in manager.list_reports(tmp_path)]

    assert listed == ["z", "m", "a"]
    assert resolve_saved_id("latest", tmp_path, manager) == "z"
