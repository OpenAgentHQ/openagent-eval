"""Regression tests for the delete CLI command."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from typer.testing import CliRunner

from openagent_eval.cli.main import app

if TYPE_CHECKING:
    from pathlib import Path

runner = CliRunner()


def _write_report(
    directory: Path,
    report_id: str,
    created_at: str,
) -> Path:
    path = directory / f"{report_id}.json"
    path.write_text(
        json.dumps(
            {
                "report_id": report_id,
                "created_at": created_at,
            }
        ),
        encoding="utf-8",
    )
    return path


def test_delete_latest_removes_only_newest_report(
    tmp_path: Path,
) -> None:
    older = _write_report(tmp_path, "older", "2026-01-01T10:00:00+00:00")
    newer = _write_report(tmp_path, "newer", "2026-01-02T10:00:00+00:00")

    result = runner.invoke(
        app,
        ["delete", "latest", "--force", "--output-dir", str(tmp_path)],
    )

    assert result.exit_code == 0, result.output
    assert older.exists()
    assert not newer.exists()


def test_delete_latest_without_reports(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        ["delete", "latest", "--force", "--output-dir", str(tmp_path)],
    )

    assert result.exit_code == 1
    assert "No reports found" in result.output


def test_delete_latest_preserves_confirmation(tmp_path: Path) -> None:
    report = _write_report(tmp_path, "newest", "2026-01-02T10:00:00+00:00")

    result = runner.invoke(
        app,
        ["delete", "latest", "--output-dir", str(tmp_path)],
        input="n\n",
    )

    assert result.exit_code == 0, result.output
    assert report.exists()
    assert "Aborted" in result.output


def test_delete_explicit_report_id(tmp_path: Path) -> None:
    report = _write_report(tmp_path, "specific", "2026-01-01T10:00:00+00:00")

    result = runner.invoke(
        app,
        ["delete", "specific", "--force", "--output-dir", str(tmp_path)],
    )

    assert result.exit_code == 0, result.output
    assert not report.exists()


def test_delete_all_reports(tmp_path: Path) -> None:
    first = _write_report(tmp_path, "first", "2026-01-01T10:00:00+00:00")
    second = _write_report(tmp_path, "second", "2026-01-02T10:00:00+00:00")

    result = runner.invoke(
        app,
        ["delete", "all", "--force", "--output-dir", str(tmp_path)],
    )

    assert result.exit_code == 0, result.output
    assert not first.exists()
    assert not second.exists()


def test_delete_latest_uses_actual_filename(tmp_path: Path) -> None:
    older = _write_report(tmp_path, "older", "2026-01-01T10:00:00+00:00")
    newer = tmp_path / "newer.json"
    newer.write_text(
        json.dumps(
            {
                "report_id": "older",
                "created_at": "2026-01-02T10:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )

    result = runner.invoke(
        app,
        ["delete", "latest", "--force", "--output-dir", str(tmp_path)],
    )

    assert result.exit_code == 0, result.output
    assert older.exists()
    assert not newer.exists()


def test_delete_latest_invalid_output_dir(tmp_path: Path) -> None:
    report_file = tmp_path / "not-a-directory"
    report_file.write_text("preserve me", encoding="utf-8")

    result = runner.invoke(
        app,
        ["delete", "latest", "--force", "--output-dir", str(report_file)],
    )

    assert result.exit_code == 1
    assert "Failed to list reports" in result.output
    assert report_file.read_text(encoding="utf-8") == "preserve me"
