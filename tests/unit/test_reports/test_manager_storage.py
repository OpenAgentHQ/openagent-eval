"""Edge cases in ReportManager's saving, listing, history and loading.

Every test writes to ``tmp_path`` only, never to ``./reports``.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from openagent_eval.exceptions import ConfigurationError
from openagent_eval.reports.manager import ReportManager

if TYPE_CHECKING:
    from openagent_eval.core.engine import EvaluationReport


def _write(directory: Path, name: str, data: Any) -> None:
    (directory / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")


def _run(report_id: str, created_at: Any, value: Any) -> dict[str, Any]:
    return {
        "report_id": report_id,
        "created_at": created_at,
        "summary": {"metrics_summary": {"faithfulness": value}},
    }


class TestSaveAndLoad:
    def test_save_without_id_generates_one(
        self, evaluation_report: EvaluationReport, tmp_path: Path
    ) -> None:
        manager = ReportManager()

        path = manager.save_report(evaluation_report, tmp_path / "nested")

        data = manager.load_report(path.stem, tmp_path / "nested")
        assert data["report_id"] == path.stem
        assert len(path.stem) == 36

    def test_load_missing_report_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="Report not found: nope"):
            ReportManager().load_report("nope", tmp_path)


class TestListReports:
    def test_lists_newest_first_and_skips_unreadable_files(
        self, tmp_path: Path
    ) -> None:
        _write(
            tmp_path, "old", {"report_id": "old", "created_at": "2026-01-01T00:00:00"}
        )
        _write(
            tmp_path, "new", {"report_id": "new", "created_at": "2026-02-01T00:00:00"}
        )
        _write(tmp_path, "no-id", {"created_at": "2026-01-15T00:00:00"})
        _write(tmp_path, "array", [1, 2, 3])
        (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")
        (tmp_path / "folder.json").mkdir()

        reports = ReportManager().list_reports(tmp_path)

        assert [r["report_id"] for r in reports] == ["new", "no-id", "old"]

    def test_missing_directory_is_created_and_empty(self, tmp_path: Path) -> None:
        assert ReportManager().list_reports(tmp_path / "fresh") == []
        assert (tmp_path / "fresh").is_dir()


class TestMetricHistory:
    def test_history_is_chronological_in_utc(self, tmp_path: Path) -> None:
        _write(tmp_path, "a", _run("a", "2026-03-01T20:00:00", 0.5))
        _write(tmp_path, "b", _run("b", "2026-03-02T01:00:00+05:30", 0.6))

        history = ReportManager().metric_history("faithfulness", tmp_path)

        assert [(p.report_id, p.value) for p in history] == [("b", 0.6), ("a", 0.5)]
        assert history[0].created_at.tzinfo is UTC
        assert history[0].created_at == datetime(2026, 3, 1, 19, 30, tzinfo=UTC)
        assert history[1].created_at == datetime(2026, 3, 1, 20, tzinfo=UTC)

    def test_timestamp_without_time_zone_is_read_as_utc(self, tmp_path: Path) -> None:
        _write(tmp_path, "naive", _run("naive", "2026-03-01T10:00:00", 0.5))

        (point,) = ReportManager().metric_history("faithfulness", tmp_path)

        assert point.created_at.tzinfo is UTC
        assert point.created_at.hour == 10

    def test_json_export_timestamp_and_file_name_are_used(self, tmp_path: Path) -> None:
        _write(
            tmp_path,
            "export",
            {
                "metadata": {"timestamp": "2026-03-01T10:00:00+00:00"},
                "summary": {"metrics_summary": {"faithfulness": 1}},
            },
        )

        (point,) = ReportManager().metric_history("faithfulness", tmp_path)

        assert (point.report_id, point.value) == ("export", 1.0)

    def test_score_that_overflows_a_float_is_skipped(self, tmp_path: Path) -> None:
        _write(tmp_path, "huge", _run("huge", "2026-03-01T10:00:00", 10**400))
        _write(tmp_path, "ok", _run("ok", "2026-03-02T10:00:00", 0.7))

        history = ReportManager().metric_history("faithfulness", tmp_path)

        assert [p.report_id for p in history] == ["ok"]

    @pytest.mark.parametrize(
        "data",
        [
            _run("bool", "2026-03-01T10:00:00", True),
            _run("text", "2026-03-01T10:00:00", "0.5"),
            _run("no-time", None, 0.5),
            _run("bad-time", "yesterday", 0.5),
            {"report_id": "no-summary", "created_at": "2026-03-01T10:00:00"},
            {"summary": {"metrics_summary": "oops"}, "created_at": "2026-03-01"},
        ],
    )
    def test_unusable_runs_are_skipped(self, tmp_path: Path, data: dict) -> None:
        _write(tmp_path, "run", data)

        assert ReportManager().metric_history("faithfulness", tmp_path) == []

    def test_non_finite_scores_are_skipped(self, tmp_path: Path) -> None:
        (tmp_path / "nan.json").write_text(
            '{"report_id": "nan", "created_at": "2026-03-01T10:00:00",'
            ' "summary": {"metrics_summary": {"faithfulness": NaN}}}',
            encoding="utf-8",
        )

        assert ReportManager().metric_history("faithfulness", tmp_path) == []


class TestGetLatestReport:
    def test_empty_directory_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="No reports found"):
            ReportManager().get_latest_report(tmp_path)

    def test_returns_the_newest_report(self, tmp_path: Path) -> None:
        _write(
            tmp_path, "old", {"report_id": "old", "created_at": "2026-01-01T00:00:00"}
        )
        _write(
            tmp_path, "new", {"report_id": "new", "created_at": "2026-02-01T00:00:00"}
        )

        assert ReportManager().get_latest_report(tmp_path)["report_id"] == "new"


class TestUncreatableDirectory:
    def test_directory_under_a_file_raises_configuration_error(
        self, tmp_path: Path, evaluation_report: EvaluationReport
    ) -> None:
        blocker = tmp_path / "not-a-dir"
        blocker.write_text("x", encoding="utf-8")

        with pytest.raises(ConfigurationError, match="Cannot create output directory"):
            ReportManager().save_report(evaluation_report, blocker / "reports")
        with pytest.raises(ConfigurationError):
            ReportManager().list_reports(blocker / "reports")


class TestReviewFindings:
    def test_null_created_at_does_not_break_listing(self, tmp_path: Path) -> None:
        _write(tmp_path, "ok", {"report_id": "ok", "created_at": "2026-02-01T00:00:00"})
        _write(tmp_path, "null", {"report_id": "null", "created_at": None})
        _write(tmp_path, "number", {"report_id": "number", "created_at": 12345})

        reports = ReportManager().list_reports(tmp_path)

        assert reports[0] == {"report_id": "ok", "created_at": "2026-02-01T00:00:00"}
        assert {r["report_id"] for r in reports[1:]} == {"null", "number"}
        assert all(isinstance(r["created_at"], str) for r in reports)

    def test_listing_orders_by_moment_not_by_string(self, tmp_path: Path) -> None:
        # A is 19:30 UTC on Mar 1; B is 20:00 UTC, so B is newer.
        _write(
            tmp_path, "a", {"report_id": "a", "created_at": "2026-03-02T01:00:00+05:30"}
        )
        _write(
            tmp_path, "b", {"report_id": "b", "created_at": "2026-03-01T20:00:00+00:00"}
        )

        manager = ReportManager()

        assert [r["report_id"] for r in manager.list_reports(tmp_path)] == ["b", "a"]
        assert manager.get_latest_report(tmp_path)["report_id"] == "b"

    def test_latest_report_is_read_from_its_own_file(self, tmp_path: Path) -> None:
        # A copied report keeps its old report_id, whose file no longer exists.
        _write(
            tmp_path, "copy", {"report_id": "gone", "created_at": "2026-03-01T00:00:00"}
        )

        manager = ReportManager()
        assert manager.get_latest_report(tmp_path)["report_id"] == "gone"
        # Listings name the file, because load_report opens reports by file name.
        assert [r["report_id"] for r in manager.list_reports(tmp_path)] == ["copy"]
        assert manager.load_report("copy", tmp_path)["report_id"] == "gone"

    def test_invalid_timestamp_string_sorts_oldest(self, tmp_path: Path) -> None:
        _write(tmp_path, "ok", {"report_id": "ok", "created_at": "2026-02-01T00:00:00"})
        _write(tmp_path, "bad", {"report_id": "bad", "created_at": "not a date"})
        manager = ReportManager()

        assert [r["report_id"] for r in manager.list_reports(tmp_path)] == ["ok", "bad"]
        assert manager.get_latest_report(tmp_path)["report_id"] == "ok"

    @pytest.mark.parametrize(
        "boundary",
        ["0001-01-01T00:00:00+01:00", "9999-12-31T23:59:59-01:00"],
    )
    def test_timestamp_that_overflows_in_utc_sorts_oldest(
        self, tmp_path: Path, boundary: str
    ) -> None:
        _write(tmp_path, "ok", {"report_id": "ok", "created_at": "2026-02-01T00:00:00"})
        _write(tmp_path, "edge", {"report_id": "edge", "created_at": boundary})
        manager = ReportManager()

        assert [r["report_id"] for r in manager.list_reports(tmp_path)] == [
            "ok",
            "edge",
        ]
        assert manager.get_latest_report(tmp_path)["report_id"] == "ok"

    def test_unreadable_file_is_skipped(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _write(tmp_path, "ok", {"report_id": "ok", "created_at": "2026-02-01T00:00:00"})
        _write(tmp_path, "locked", {"report_id": "locked", "created_at": "2026-03-01"})
        real_open = Path.open

        def guarded_open(self: Path, *args: Any, **kwargs: Any) -> Any:
            if self.name == "locked.json":
                raise PermissionError("denied")
            return real_open(self, *args, **kwargs)

        monkeypatch.setattr(Path, "open", guarded_open)

        assert [r["report_id"] for r in ReportManager().list_reports(tmp_path)] == [
            "ok"
        ]
