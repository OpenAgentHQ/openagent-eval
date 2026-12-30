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
