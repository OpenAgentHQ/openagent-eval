"""Regression tests for the delete CLI command."""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING

import pytest
from rich.prompt import Confirm
from rich.text import Text
from typer.testing import CliRunner

from openagent_eval.cli.main import app
from openagent_eval.reports.manager import ReportManager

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


@pytest.mark.parametrize(
    "payload",
    [
        {"name": "not a run"},
        {"created_at": "2026-01-01T00:00:00+00:00"},
        {"report_id": "export"},
        {"report_id": "export", "created_at": None},
        {"report_id": "export", "created_at": 123},
        {"report_id": "export", "created_at": ""},
        {"report_id": "export", "created_at": "   "},
        {"report_id": "export", "created_at": "not a date"},
        {"report_id": "export", "created_at": "0001-01-01T00:00:00+01:00"},
        {"report_id": "export", "created_at": "9999-12-31T23:59:59-01:00"},
        {"report_id": "", "created_at": "2026-01-01T00:00:00+00:00"},
        [],
    ],
)
def test_delete_latest_refuses_non_report_or_invalid_date(
    tmp_path: Path, payload: object
) -> None:
    candidate = tmp_path / "export.json"
    candidate.write_text(json.dumps(payload), encoding="utf-8")
    before = candidate.read_bytes()

    result = runner.invoke(
        app, ["delete", "latest", "--force", "--output-dir", str(tmp_path)]
    )

    assert result.exit_code == 1
    assert "Error" in result.output
    assert "Deleted report" not in result.output
    assert candidate.read_bytes() == before


@pytest.mark.parametrize(
    "selector, deleted_id", [("latest", "newer"), ("latest^", "older")]
)
def test_positional_delete_ignores_unrelated_json_and_uses_utc_order(
    tmp_path: Path, selector: str, deleted_id: str
) -> None:
    older = _write_report(tmp_path, "older", "2026-03-02T01:00:00+05:30")
    newer = _write_report(tmp_path, "newer", "2026-03-01T20:00:00+00:00")
    export = tmp_path / "export.json"
    export.write_text(
        json.dumps({"name": "export", "created_at": "2099-01-01T00:00:00Z"}),
        encoding="utf-8",
    )
    unmarked = tmp_path / "metadata.json"
    unmarked.write_text('{"name":"metadata"}', encoding="utf-8")
    (tmp_path / "directory.json").mkdir()

    result = runner.invoke(
        app, ["delete", selector, "--force", "--output-dir", str(tmp_path)]
    )

    assert result.exit_code == 0, result.output
    assert older.exists() == (deleted_id != "older")
    assert newer.exists() == (deleted_id != "newer")
    assert export.exists() and unmarked.exists()
    assert (tmp_path / "directory.json").is_dir()


@pytest.mark.parametrize("selector", ["latest", "latest^"])
@pytest.mark.parametrize("contents", [b'{"report_id":"interrupted",', b"\xff"])
def test_positional_delete_refuses_unreadable_candidate(
    tmp_path: Path, selector: str, contents: bytes
) -> None:
    older = _write_report(tmp_path, "older", "2026-01-01T10:00:00+00:00")
    newer = _write_report(tmp_path, "newer", "2026-01-02T10:00:00+00:00")
    bad = tmp_path / "interrupted.json"
    bad.write_bytes(contents)
    before = {p: p.read_bytes() for p in (older, newer, bad)}

    result = runner.invoke(
        app, ["delete", selector, "--force", "--output-dir", str(tmp_path)]
    )

    assert result.exit_code == 1
    assert "interrupted.json" in result.output
    assert "unreadable" in result.output
    assert "No files deleted" in result.output
    assert all(p.read_bytes() == data for p, data in before.items())


def test_delete_latest_warns_when_only_corrupt_file_exists(tmp_path: Path) -> None:
    bad = tmp_path / "interrupted.json"
    bad.write_text("{", encoding="utf-8")
    result = runner.invoke(
        app, ["delete", "latest", "--force", "--output-dir", str(tmp_path)]
    )
    assert result.exit_code == 1
    assert "interrupted.json" in result.output
    assert bad.read_text(encoding="utf-8") == "{"


def test_delete_latest_warns_unreadable_saved_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    older = _write_report(tmp_path, "older", "2026-01-01T10:00:00+00:00")
    locked = _write_report(tmp_path, "locked", "2026-01-02T10:00:00+00:00")
    real_open = type(locked).open

    def guarded_open(path: Path, *args: object, **kwargs: object):
        if path == locked:
            raise PermissionError("denied")
        return real_open(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(type(locked), "open", guarded_open)
        result = runner.invoke(
            app, ["delete", "latest", "--force", "--output-dir", str(tmp_path)]
        )

    assert result.exit_code == 1
    assert "locked.json" in result.output and "No files deleted" in result.output
    assert older.exists() and locked.exists()


def test_delete_latest_refuses_undated_saved_report_with_valid_older(
    tmp_path: Path,
) -> None:
    older = _write_report(tmp_path, "older", "2026-01-01T10:00:00+00:00")
    undated = tmp_path / "undated.json"
    undated.write_text('{"report_id":"undated"}', encoding="utf-8")

    result = runner.invoke(
        app, ["delete", "latest", "--force", "--output-dir", str(tmp_path)]
    )

    assert result.exit_code == 1
    assert "undated.json" in result.output
    assert older.exists() and undated.exists()


@pytest.mark.parametrize("selector", ["latest", "latest^"])
def test_positional_delete_refuses_equal_creation_times(
    tmp_path: Path, selector: str
) -> None:
    a = _write_report(tmp_path, "a", "2026-01-01T10:00:00+00:00")
    b = _write_report(tmp_path, "b", "2026-01-01T11:00:00+01:00")

    result = runner.invoke(
        app, ["delete", selector, "--force", "--output-dir", str(tmp_path)]
    )

    assert result.exit_code == 1
    assert "same creation time" in result.output
    assert a.exists() and b.exists()


def test_delete_previous_without_previous_report(tmp_path: Path) -> None:
    only = _write_report(tmp_path, "only", "2026-01-01T10:00:00+00:00")
    result = runner.invoke(
        app, ["delete", "latest^", "--force", "--output-dir", str(tmp_path)]
    )
    assert result.exit_code == 1
    assert "No previous report found" in result.output
    assert only.exists()


def test_positional_delete_refuses_changed_report_during_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    candidate = _write_report(tmp_path, "newest", "2026-01-02T10:00:00+00:00")
    replacement = '{"name":"keep this replacement"}'

    def confirm(*args: object, **kwargs: object) -> bool:
        candidate.write_text(replacement, encoding="utf-8")
        return True

    monkeypatch.setattr(Confirm, "ask", confirm)
    result = runner.invoke(app, ["delete", "latest", "--output-dir", str(tmp_path)])

    assert result.exit_code == 1
    assert "Selected report changed" in result.output
    assert candidate.read_text(encoding="utf-8") == replacement


def test_positional_delete_refuses_changed_timestamp_between_list_and_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    candidate = _write_report(tmp_path, "newest", "2026-01-02T10:00:00+00:00")
    real_list = ReportManager.list_reports
    replacement = {"report_id": "newest", "created_at": "2026-01-01T00:00:00Z"}

    def changed_listing(self: ReportManager, directory: Path, **kwargs: object):
        reports = real_list(self, directory, **kwargs)
        candidate.write_text(json.dumps(replacement), encoding="utf-8")
        return reports

    monkeypatch.setattr(ReportManager, "list_reports", changed_listing)
    result = runner.invoke(
        app, ["delete", "latest", "--force", "--output-dir", str(tmp_path)]
    )

    assert result.exit_code == 1
    assert "Selected report changed" in result.output
    assert json.loads(candidate.read_text(encoding="utf-8")) == replacement


def test_positional_delete_refuses_symlink_before_read(
    tmp_path: Path,
) -> None:
    target = _write_report(tmp_path, "target", "2026-01-02T10:00:00+00:00")
    link = tmp_path / "link.json"
    try:
        link.symlink_to(target)
    except (NotImplementedError, OSError):
        pytest.skip("Creating symlinks is not permitted")
    result = runner.invoke(
        app, ["delete", "latest", "--force", "--output-dir", str(tmp_path)]
    )
    assert result.exit_code == 1
    assert "link.json" in result.output
    assert target.exists() and link.is_symlink()


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX named pipes only")
def test_positional_delete_refuses_named_pipe_without_opening(tmp_path: Path) -> None:
    good = _write_report(tmp_path, "good", "2026-01-02T10:00:00+00:00")
    pipe = tmp_path / "pending.json"
    os.mkfifo(pipe)
    result = runner.invoke(
        app, ["delete", "latest", "--force", "--output-dir", str(tmp_path)]
    )
    assert result.exit_code == 1
    assert "pending.json" in result.output
    assert good.exists() and pipe.exists()


def test_explicit_id_and_all_still_delete_undated_json(tmp_path: Path) -> None:
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    first.write_text('{"report_id":"first"}', encoding="utf-8")
    second.write_text('{"report_id":"second"}', encoding="utf-8")
    result = runner.invoke(
        app, ["delete", "first", "--force", "--output-dir", str(tmp_path)]
    )
    assert result.exit_code == 0
    assert not first.exists() and second.exists()
    result = runner.invoke(
        app,
        ["delete", "all", "--force", "--output-dir", str(tmp_path)],
    )
    assert result.exit_code == 0
    assert not second.exists()


def test_positional_delete_displays_literal_filename(tmp_path: Path) -> None:
    candidate = _write_report(tmp_path, "[red]literal", "2026-01-02T10:00:00Z")
    result = runner.invoke(
        app, ["delete", "latest", "--output-dir", str(tmp_path)], input="y\n"
    )
    assert result.exit_code == 0
    plain = Text.from_ansi(result.output).plain
    assert "Report to delete: [red]literal" in plain
    assert "Deleted report: [red]literal" in plain
    assert not candidate.exists()


def test_uppercase_latest_remains_an_explicit_id(tmp_path: Path) -> None:
    literal = _write_report(tmp_path, "LATEST", "2026-01-01T00:00:00Z")
    newest = _write_report(tmp_path, "newest", "2026-02-01T00:00:00Z")
    result = runner.invoke(
        app, ["delete", "LATEST", "--force", "--output-dir", str(tmp_path)]
    )
    assert result.exit_code == 0
    assert not literal.exists() and newest.exists()


@pytest.mark.parametrize(
    "payload", [b"{", b"\xff", b"[]", b"null", b'{"created_at":null}']
)
@pytest.mark.parametrize(
    ("force", "answer", "deleted"),
    [(True, "", True), (False, "y\n", True), (False, "n\n", False)],
)
def test_explicit_delete_damaged_report(
    tmp_path: Path, payload: bytes, force: bool, answer: str, deleted: bool
) -> None:
    damaged = tmp_path / "abc.json"
    damaged.write_bytes(payload)
    unrelated = _write_report(tmp_path, "older", "2026-01-01T00:00:00Z")
    args = ["delete", "abc", "--output-dir", str(tmp_path)]
    if force:
        args.append("--force")
    result = runner.invoke(app, args, input=answer)
    assert result.exit_code == 0, result.output
    assert "Created: unknown" in Text.from_ansi(result.output).plain
    assert damaged.exists() is not deleted
    assert unrelated.exists()
    if not deleted:
        assert damaged.read_bytes() == payload
        assert "Aborted" in result.output


def test_explicit_delete_unblocks_relative_selection(tmp_path: Path) -> None:
    older = _write_report(tmp_path, "older", "2026-01-01T00:00:00Z")
    damaged = tmp_path / "abc.json"
    damaged.write_text("{", encoding="utf-8")
    args = ["--force", "--output-dir", str(tmp_path)]
    blocked = runner.invoke(app, ["delete", "latest", *args])
    assert blocked.exit_code == 1 and older.exists() and damaged.exists()
    assert "abc.json" in blocked.output
    recovered = runner.invoke(app, ["delete", "abc", *args])
    assert recovered.exit_code == 0 and older.exists() and not damaged.exists()
    assert "Created: unknown" in Text.from_ansi(recovered.output).plain
    relative = runner.invoke(app, ["delete", "latest", *args])
    assert relative.exit_code == 0 and not older.exists()


def test_explicit_delete_read_permission_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    damaged = tmp_path / "denied.json"
    damaged.write_text("{", encoding="utf-8")

    def denied(*args: object, **kwargs: object):
        raise PermissionError("read denied")

    monkeypatch.setattr(ReportManager, "load_report", denied)
    result = runner.invoke(
        app, ["delete", "denied", "--force", "--output-dir", str(tmp_path)]
    )
    assert result.exit_code == 0, result.output
    assert "Created: unknown" in Text.from_ansi(result.output).plain
    assert "Could not read report" in result.output
    assert not damaged.exists()


def test_explicit_delete_refuses_file_changed_during_confirmation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    damaged = tmp_path / "abc.json"
    damaged.write_text("{", encoding="utf-8")
    repaired = '{"report_id":"abc","created_at":"2026-01-01T00:00:00Z"}'

    def confirm(*args: object, **kwargs: object) -> bool:
        damaged.write_text(repaired, encoding="utf-8")
        return True

    monkeypatch.setattr(Confirm, "ask", confirm)
    result = runner.invoke(app, ["delete", "abc", "--output-dir", str(tmp_path)])
    assert result.exit_code == 1 and "Selected report changed" in result.output
    assert damaged.read_text(encoding="utf-8") == repaired


@pytest.mark.parametrize("identifier", ["../outside", "nested/target", "./target"])
def test_explicit_delete_refuses_path_not_id(tmp_path: Path, identifier: str) -> None:
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "nested").mkdir()
    outside = tmp_path / "outside.json"
    nested = reports / "nested" / "target.json"
    inside = reports / "target.json"
    for path in (outside, nested, inside):
        path.write_text("{", encoding="utf-8")
    result = runner.invoke(
        app, ["delete", identifier, "--force", "--output-dir", str(reports)]
    )
    assert result.exit_code == 1 and "not a file path" in result.output
    assert all(path.exists() for path in (outside, nested, inside))


def test_explicit_delete_refuses_absolute_path(tmp_path: Path) -> None:
    reports = tmp_path / "reports"
    reports.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text("{", encoding="utf-8")
    result = runner.invoke(
        app,
        [
            "delete",
            str(outside.with_suffix("")),
            "--force",
            "--output-dir",
            str(reports),
        ],
    )
    assert result.exit_code == 1 and outside.exists()


def test_explicit_delete_refuses_directory(tmp_path: Path) -> None:
    directory = tmp_path / "abc.json"
    directory.mkdir()
    result = runner.invoke(
        app, ["delete", "abc", "--force", "--output-dir", str(tmp_path)]
    )
    assert result.exit_code == 1 and "not a regular file" in " ".join(
        Text.from_ansi(result.output).plain.split()
    )
    assert directory.is_dir()


def test_explicit_delete_refuses_symlink(tmp_path: Path) -> None:
    target = tmp_path / "target.json"
    target.write_text("{", encoding="utf-8")
    link = tmp_path / "link.json"
    try:
        link.symlink_to(target)
    except (NotImplementedError, OSError):
        pytest.skip("Creating symlinks is not permitted")
    result = runner.invoke(
        app, ["delete", "link", "--force", "--output-dir", str(tmp_path)]
    )
    assert result.exit_code == 1 and "not a regular file" in " ".join(
        Text.from_ansi(result.output).plain.split()
    )
    assert link.is_symlink() and target.exists()


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX named pipes only")
def test_explicit_delete_refuses_named_pipe(tmp_path: Path) -> None:
    pipe = tmp_path / "abc.json"
    os.mkfifo(pipe)
    result = runner.invoke(
        app, ["delete", "abc", "--force", "--output-dir", str(tmp_path)]
    )
    assert result.exit_code == 1 and "not a regular file" in " ".join(
        Text.from_ansi(result.output).plain.split()
    )
    assert pipe.exists()


def test_explicit_delete_displays_literal_id_and_known_time(tmp_path: Path) -> None:
    report = _write_report(tmp_path, "[red]literal", "2026-01-02T10:00:00Z")
    result = runner.invoke(
        app, ["delete", "[red]literal", "--force", "--output-dir", str(tmp_path)]
    )
    plain = Text.from_ansi(result.output).plain
    assert result.exit_code == 0 and not report.exists()
    assert "Report to delete: [red]literal" in plain
    assert "Created: 2026-01-02T10:00:00Z" in plain
