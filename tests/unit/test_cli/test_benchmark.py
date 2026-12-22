"""Tests for ``oaeval benchmark preview`` and ``oaeval benchmark submit``."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

from openagent_eval.cli.commands import benchmark as benchmark_cli
from openagent_eval.cli.main import app
from openagent_eval.exceptions.benchmark import BenchmarkSubmissionError
from tests.unit.test_benchmarks.helpers import SECRETS, make_report

if TYPE_CHECKING:
    from pathlib import Path

runner = CliRunner()


@pytest.fixture
def reports_dir(tmp_path: Path) -> Path:
    report = make_report()
    report["report_id"] = "run-1"
    (tmp_path / "run-1.json").write_text(json.dumps(report), encoding="utf-8")
    small = make_report(items=3)
    small["report_id"] = "small"
    (tmp_path / "small.json").write_text(json.dumps(small), encoding="utf-8")
    return tmp_path


@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Replace the browser so no test can reach the network."""
    mock = MagicMock(return_value="https://example.invalid")
    monkeypatch.setattr(benchmark_cli, "submit", mock)
    return mock


def _invoke(*args: str, stdin: str | None = None) -> Any:
    return runner.invoke(app, ["benchmark", *args], input=stdin)


def test_preview_prints_exact_payload_without_opening_anything(
    reports_dir: Path, opened: MagicMock
) -> None:
    result = _invoke("preview", "run-1", "--task", "general_qa", "-d", str(reports_dir))

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["sample_count"] == 12
    assert payload["task"] == "general_qa"
    for secret in SECRETS:
        assert secret not in result.output
    opened.assert_not_called()


def test_preview_rejects_small_report(reports_dir: Path) -> None:
    result = _invoke("preview", "small", "--task", "general_qa", "-d", str(reports_dir))

    assert result.exit_code == 1
    assert "at least 10" in result.output


def test_submit_below_minimum_never_opens_browser(
    reports_dir: Path, opened: MagicMock
) -> None:
    result = _invoke(
        "submit", "small", "--task", "general_qa", "-d", str(reports_dir), "--yes"
    )

    assert result.exit_code == 1
    opened.assert_not_called()


def test_submit_shows_destination_payload_and_public_notice(
    reports_dir: Path, opened: MagicMock
) -> None:
    result = _invoke(
        "submit", "run-1", "--task", "general_qa", "-d", str(reports_dir), stdin="n\n"
    )

    assert result.exit_code == 0
    assert "https://github.com/OpenAgentHQ/openagent-eval-benchmarks" in result.output
    assert '"sample_count": 12' in result.output
    assert "public" in result.output
    assert "IP address" in " ".join(result.output.split())
    assert "Opening this form sends the displayed payload to GitHub" in result.output


def test_submit_declined_sends_nothing(reports_dir: Path, opened: MagicMock) -> None:
    result = _invoke(
        "submit", "run-1", "--task", "general_qa", "-d", str(reports_dir), stdin="n\n"
    )

    assert result.exit_code == 0
    assert "Nothing was submitted" in result.output
    opened.assert_not_called()


def test_submit_default_answer_is_no(reports_dir: Path, opened: MagicMock) -> None:
    result = _invoke(
        "submit", "run-1", "--task", "general_qa", "-d", str(reports_dir), stdin="\n"
    )

    assert result.exit_code == 0
    opened.assert_not_called()


def test_submit_confirmed_opens_form_once(reports_dir: Path, opened: MagicMock) -> None:
    result = _invoke(
        "submit", "run-1", "--task", "general_qa", "-d", str(reports_dir), stdin="y\n"
    )

    assert result.exit_code == 0, result.output
    opened.assert_called_once()
    assert opened.call_args.args[0].sample_count == 12
    assert "GitHub has received the payload" in result.output


def test_submit_yes_skips_prompt(reports_dir: Path, opened: MagicMock) -> None:
    result = _invoke(
        "submit", "run-1", "--task", "general_qa", "-d", str(reports_dir), "--yes"
    )

    assert result.exit_code == 0, result.output
    assert "Opening this form sends the displayed payload to GitHub" in result.output
    assert "[y/N]" not in result.output
    opened.assert_called_once()


def test_yes_is_not_remembered(reports_dir: Path, opened: MagicMock) -> None:
    _invoke("submit", "run-1", "--task", "general_qa", "-d", str(reports_dir), "--yes")
    result = _invoke(
        "submit", "run-1", "--task", "general_qa", "-d", str(reports_dir), stdin="n\n"
    )

    assert "[y/N]" in result.output
    assert opened.call_count == 1


def test_failed_submission_says_local_evaluation_is_unaffected(
    reports_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    error = BenchmarkSubmissionError(
        message="Could not open a browser", details={"url": "https://example.invalid/x"}
    )
    monkeypatch.setattr(benchmark_cli, "submit", MagicMock(side_effect=error))

    result = _invoke(
        "submit", "run-1", "--task", "general_qa", "-d", str(reports_dir), "--yes"
    )

    assert result.exit_code == 1
    assert "local evaluation and report are unaffected" in result.output
    assert "retry" in result.output
    assert "https://example.invalid/x" in result.output
    assert (reports_dir / "run-1.json").exists()


def test_unknown_report_fails_cleanly(reports_dir: Path, opened: MagicMock) -> None:
    result = _invoke(
        "preview", "missing", "--task", "general_qa", "-d", str(reports_dir)
    )

    assert result.exit_code == 1
    assert "Report not found" in result.output


def test_benchmark_appears_in_help() -> None:
    result = runner.invoke(app, ["benchmark", "--help"])

    assert result.exit_code == 0
    assert "preview" in result.output
    assert "submit" in result.output


def test_markup_in_user_input_is_printed_not_parsed(reports_dir: Path) -> None:
    result = _invoke("preview", "run-1", "--task", "[/red]", "-d", str(reports_dir))

    assert result.exit_code == 1
    assert "[/red]" in result.output
    assert result.exception is None or isinstance(result.exception, SystemExit)
