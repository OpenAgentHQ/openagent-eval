"""Tests for the audit CLI command."""

from __future__ import annotations

import io
import json
import re
from unittest.mock import ANY, AsyncMock, patch

import pytest
from rich.console import Console
from typer.testing import CliRunner

from openagent_eval.cli.commands import audit
from openagent_eval.cli.context import get_context, reset_context
from openagent_eval.cli.main import app
from openagent_eval.corpus.models import (
    AuditReport,
    CorpusIssue,
    IssueSeverity,
    IssueType,
)
from openagent_eval.exceptions.corpus import (
    CorpusAuditError,
    CorpusNotFoundError,
    CorpusValidationError,
)

runner = CliRunner()


def strip_ansi(text: str) -> str:
    """Strip ANSI escape codes from text.

    Rich emits color codes even when CliRunner's output isn't a real
    terminal, which can split option names like ``--checks`` across
    escape sequences (``-`` + reset + ``-checks``). Assertions on raw
    CLI output should strip these first, matching the helper already
    used in test_cli_improvements.py.
    """
    ansi_escape = re.compile(r"\x1b\[[0-9;]*m")
    return ansi_escape.sub("", text)


@pytest.fixture(autouse=True)
def _reset_cli_context():
    """Reset the global CLI context before and after every test.

    The CLI context (quiet/json/verbose flags) lives in a module-level
    global, so leaving it dirty between tests can make later tests pass
    or fail depending on run order.
    """
    reset_context()
    yield
    reset_context()


def make_issue(
    severity: IssueSeverity = IssueSeverity.MEDIUM,
    issue_type: IssueType = IssueType.DUPLICATE,
    title: str = "Sample issue",
    document_ids: list[str] | None = None,
    metadata: dict | None = None,
    description: str = "A sample issue description.",
) -> CorpusIssue:
    """Build a real CorpusIssue for use in test fixtures."""
    return CorpusIssue(
        issue_type=issue_type,
        severity=severity,
        title=title,
        description=description,
        document_ids=document_ids if document_ids is not None else ["doc1", "doc2"],
        metadata=metadata if metadata is not None else {},
    )


def make_report(
    health_score: float = 0.95,
    summary: str = "Corpus looks healthy.",
    issues: list[CorpusIssue] | None = None,
    checks_performed: list[str] | None = None,
    total_documents: int = 10,
    corpus_path: str = "corpus",
) -> AuditReport:
    """Build a real AuditReport for use in test fixtures.

    Grouping (``issues_by_type``, ``issues_by_severity``, etc.) is a
    computed property on the real model, so we don't need to duplicate
    that logic here — if the model's grouping logic changes, these
    tests will actually notice.
    """
    return AuditReport(
        corpus_path=corpus_path,
        total_documents=total_documents,
        issues=issues if issues is not None else [],
        health_score=health_score,
        checks_performed=checks_performed
        if checks_performed is not None
        else ["contradiction", "staleness"],
        summary=summary,
    )


@pytest.fixture
def corpus_dir(tmp_path):
    """A temporary directory standing in for a corpus path."""
    path = tmp_path / "corpus"
    path.mkdir()
    (path / "doc1.md").write_text("Some content.", encoding="utf-8")
    return path


class TestAuditHelp:
    """Tests for --help output of the audit command."""

    def test_audit_help(self):
        result = runner.invoke(app, ["audit", "--help"])
        assert result.exit_code == 0
        assert "audit" in result.output.lower()

    def test_audit_help_shows_checks_option(self):
        result = runner.invoke(app, ["audit", "--help"])
        assert result.exit_code == 0
        assert "--checks" in strip_ansi(result.output)

    def test_audit_help_shows_output_option(self):
        result = runner.invoke(app, ["audit", "--help"])
        assert result.exit_code == 0
        assert "--output" in strip_ansi(result.output)


class TestAuditArgumentParsing:
    """Tests for command-line argument parsing."""

    def test_audit_missing_corpus_path(self):
        result = runner.invoke(app, ["audit"])
        assert result.exit_code != 0

    def test_audit_nonexistent_path(self, tmp_path):
        missing = tmp_path / "does_not_exist"
        result = runner.invoke(app, ["audit", str(missing)])
        assert result.exit_code == 2
        assert "does not exist" in result.output.lower()

    def test_audit_unknown_check_rejected(self, corpus_dir):
        result = runner.invoke(app, ["audit", str(corpus_dir), "--checks", "bogus"])
        assert result.exit_code == 2
        assert "unknown check" in result.output.lower()

    def test_audit_rejects_unknown_output_before_auditing(self, corpus_dir) -> None:
        with patch("openagent_eval.cli.commands.audit.CorpusAuditor") as auditor:
            auditor.return_value.audit = AsyncMock(return_value=make_report())
            result = runner.invoke(app, ["audit", str(corpus_dir), "--output", "bogus"])

        assert result.exit_code == 2
        error = strip_ansi(result.output)
        assert "--output" in error
        assert "json" in error
        auditor.assert_not_called()

    def test_audit_partial_unknown_check_rejected(self, corpus_dir):
        result = runner.invoke(
            app, ["audit", str(corpus_dir), "--checks", "contradiction,bogus"]
        )
        assert result.exit_code == 2

    @patch("openagent_eval.cli.commands.audit.CorpusAuditor")
    def test_audit_valid_checks_parsed(self, mock_auditor_cls, corpus_dir):
        mock_auditor = mock_auditor_cls.return_value
        mock_auditor.audit = AsyncMock(return_value=make_report())

        result = runner.invoke(
            app, ["audit", str(corpus_dir), "--checks", "contradiction, staleness"]
        )

        assert result.exit_code == 0
        _, kwargs = mock_auditor_cls.call_args
        assert kwargs["checks"] == ["contradiction", "staleness"]

    @patch("openagent_eval.cli.commands.audit.CorpusAuditor")
    def test_audit_default_options(self, mock_auditor_cls, corpus_dir):
        mock_auditor = mock_auditor_cls.return_value
        mock_auditor.audit = AsyncMock(return_value=make_report())

        result = runner.invoke(app, ["audit", str(corpus_dir)])

        assert result.exit_code == 0
        _, kwargs = mock_auditor_cls.call_args
        assert kwargs["checks"] is None
        assert kwargs["staleness_days"] == 365
        assert kwargs["similarity_threshold"] == pytest.approx(0.92)
        assert kwargs["max_documents"] == 1000

    @patch("openagent_eval.cli.commands.audit.CorpusAuditor")
    def test_audit_custom_options(self, mock_auditor_cls, corpus_dir):
        mock_auditor = mock_auditor_cls.return_value
        mock_auditor.audit = AsyncMock(return_value=make_report())

        result = runner.invoke(
            app,
            [
                "audit",
                str(corpus_dir),
                "--staleness-days",
                "30",
                "--similarity-threshold",
                "0.5",
                "--max-documents",
                "50",
            ],
        )

        assert result.exit_code == 0
        _, kwargs = mock_auditor_cls.call_args
        assert kwargs["staleness_days"] == 30
        assert kwargs["similarity_threshold"] == pytest.approx(0.5)
        assert kwargs["max_documents"] == 50


class TestAuditIntegration:
    """Tests for integration with the corpus audit module."""

    @patch("openagent_eval.cli.commands.audit.CorpusAuditor")
    def test_audit_calls_auditor_with_corpus_path(self, mock_auditor_cls, corpus_dir):
        mock_auditor = mock_auditor_cls.return_value
        mock_auditor.audit = AsyncMock(return_value=make_report())

        result = runner.invoke(app, ["audit", str(corpus_dir)])

        assert result.exit_code == 0
        mock_auditor.audit.assert_awaited_once_with(
            str(corpus_dir), progress_callback=ANY
        )

    @patch("openagent_eval.cli.commands.audit.CorpusAuditor")
    def test_audit_corpus_not_found_error(self, mock_auditor_cls, corpus_dir):
        mock_auditor = mock_auditor_cls.return_value
        mock_auditor.audit = AsyncMock(
            side_effect=CorpusNotFoundError(corpus_path=str(corpus_dir))
        )

        result = runner.invoke(app, ["audit", str(corpus_dir)])

        assert result.exit_code == 2
        assert "error" in result.output.lower()

    @patch("openagent_eval.cli.commands.audit.CorpusAuditor")
    def test_audit_corpus_audit_error(self, mock_auditor_cls, corpus_dir):
        mock_auditor = mock_auditor_cls.return_value
        mock_auditor.audit = AsyncMock(
            side_effect=CorpusAuditError(
                message="audit failed", corpus_path=str(corpus_dir)
            )
        )

        result = runner.invoke(app, ["audit", str(corpus_dir)])

        assert result.exit_code == 6
        assert "error" in result.output.lower()

    @patch("openagent_eval.cli.commands.audit.CorpusAuditor")
    def test_audit_empty_corpus_validation_error(self, mock_auditor_cls, corpus_dir):
        """Treat an empty corpus as invalid input, rather than an audit failure."""
        mock_auditor = mock_auditor_cls.return_value
        mock_auditor.audit = AsyncMock(
            side_effect=CorpusValidationError(
                message="No readable documents found",
                corpus_path=str(corpus_dir),
            )
        )

        result = runner.invoke(app, ["audit", str(corpus_dir)])

        assert result.exit_code == 2
        assert "Error: No readable documents found" in strip_ansi(result.stderr)


class TestAuditErrorHandling:
    """Tests for error handling on non-existent or invalid corpus paths."""

    @pytest.mark.parametrize("suffix", [".pdf", ".PDF", ".[red]"])
    @pytest.mark.parametrize("output_options", [[], ["--output", "json"]])
    def test_audit_unsupported_single_file(self, tmp_path, suffix, output_options):
        path = tmp_path / f"unsupported{suffix}"
        path.write_text("Not a supported corpus file.", encoding="utf-8")

        result = runner.invoke(
            app,
            ["audit", str(path), "--checks", "staleness", *output_options],
            terminal_width=160,
        )

        assert result.exit_code == 2
        stderr = strip_ansi(result.stderr)
        assert f"Error: Unsupported file type: {suffix.lower()}." in stderr
        assert "Supported file types:" in stderr
        assert "Traceback" not in stderr
        if output_options:
            assert result.stdout == ""

    def test_audit_empty_directory_json(self, tmp_path):
        result = runner.invoke(
            app, ["audit", str(tmp_path), "--checks", "staleness", "--output", "json"]
        )

        assert result.exit_code == 2
        assert result.stdout == ""
        assert "Error: No readable documents found" in strip_ansi(result.stderr)
        assert "Traceback" not in result.stderr

    def test_audit_supported_single_file_json(self, tmp_path):
        path = tmp_path / "supported.MD"
        path.write_text("# A supported document\n", encoding="utf-8")

        result = runner.invoke(
            app, ["audit", str(path), "--checks", "staleness", "--output", "json"]
        )

        assert result.exit_code == 0
        assert result.stderr == ""
        assert json.loads(result.stdout)["total_documents"] == 1

    def test_audit_error_message_includes_path(self, tmp_path):
        missing = tmp_path / ("missing_corpus_" + "x" * 64)
        with patch(
            "openagent_eval.cli.commands.audit.console",
            Console(width=40, force_terminal=False),
        ):
            result = runner.invoke(app, ["audit", str(missing)], terminal_width=40)
        output = strip_ansi(result.output)
        assert str(missing) not in output
        path_pattern = r"(?:\r?\n)?".join(
            re.escape(character) for character in str(missing)
        )
        error_path_pattern = (
            re.escape("Error: Path does not exist: ") + r"(?:\r?\n)?" + path_pattern
        )
        assert re.search(error_path_pattern, output) is not None

    def test_audit_unknown_check_lists_valid_checks(self, corpus_dir):
        result = runner.invoke(app, ["audit", str(corpus_dir), "--checks", "bogus"])
        output_lower = result.output.lower()
        assert "contradiction" in output_lower
        assert "staleness" in output_lower
        assert "duplicate" in output_lower
        assert "coverage" in output_lower


class TestAuditOutputFormatting:
    """Tests for terminal and JSON output formatting."""

    @patch("openagent_eval.cli.commands.audit.CorpusAuditor")
    def test_audit_terminal_output_healthy(self, mock_auditor_cls, corpus_dir):
        mock_auditor = mock_auditor_cls.return_value
        mock_auditor.audit = AsyncMock(return_value=make_report(health_score=0.9))

        result = runner.invoke(app, ["audit", str(corpus_dir)])

        assert result.exit_code == 0
        assert "Healthy" in result.output

    @patch("openagent_eval.cli.commands.audit.CorpusAuditor")
    def test_audit_terminal_output_needs_attention(self, mock_auditor_cls, corpus_dir):
        mock_auditor = mock_auditor_cls.return_value
        mock_auditor.audit = AsyncMock(return_value=make_report(health_score=0.6))

        result = runner.invoke(app, ["audit", str(corpus_dir)])

        assert result.exit_code == 0
        assert "Needs Attention" in result.output

    @patch("openagent_eval.cli.commands.audit.CorpusAuditor")
    def test_audit_terminal_output_unhealthy(self, mock_auditor_cls, corpus_dir):
        mock_auditor = mock_auditor_cls.return_value
        mock_auditor.audit = AsyncMock(return_value=make_report(health_score=0.2))

        result = runner.invoke(app, ["audit", str(corpus_dir)])

        assert result.exit_code == 0
        assert "Unhealthy" in result.output

    @patch("openagent_eval.cli.commands.audit.CorpusAuditor")
    def test_audit_no_issues_found(self, mock_auditor_cls, corpus_dir):
        mock_auditor = mock_auditor_cls.return_value
        mock_auditor.audit = AsyncMock(return_value=make_report(issues=[]))

        result = runner.invoke(app, ["audit", str(corpus_dir)])

        assert result.exit_code == 0
        assert "No issues found" in result.output

    @patch("openagent_eval.cli.commands.audit.CorpusAuditor")
    def test_audit_issues_listed_in_table(self, mock_auditor_cls, corpus_dir):
        issue = make_issue(
            severity=IssueSeverity.HIGH, title="Duplicate content detected"
        )
        mock_auditor = mock_auditor_cls.return_value
        mock_auditor.audit = AsyncMock(return_value=make_report(issues=[issue]))

        result = runner.invoke(app, ["audit", str(corpus_dir)])

        assert result.exit_code == 0
        assert "Duplicate content detected" in result.output

    @patch("openagent_eval.cli.commands.audit.CorpusAuditor")
    def test_audit_verbose_shows_checks_and_documents(
        self, mock_auditor_cls, corpus_dir
    ):
        mock_auditor = mock_auditor_cls.return_value
        mock_auditor.audit = AsyncMock(
            return_value=make_report(
                checks_performed=["contradiction", "duplicate"],
                total_documents=42,
            )
        )

        result = runner.invoke(app, ["audit", str(corpus_dir), "--verbose"])

        assert result.exit_code == 0
        assert "contradiction" in result.output.lower()
        assert "42" in result.output
        # The command sets ctx.verbose = True when --verbose is passed;
        # confirm that actually happens rather than just checking the
        # downstream output it enables.
        assert get_context().verbose is True

    @patch("openagent_eval.cli.commands.audit.CorpusAuditor")
    def test_audit_json_output_structure(self, mock_auditor_cls, corpus_dir):
        issue = make_issue(
            severity=IssueSeverity.LOW,
            issue_type=IssueType.STALENESS,
            title="Stale document",
            document_ids=["docA"],
        )
        mock_auditor = mock_auditor_cls.return_value
        mock_auditor.audit = AsyncMock(
            return_value=make_report(health_score=0.75, issues=[issue])
        )

        result = runner.invoke(
            app, ["--quiet", "audit", str(corpus_dir), "--output", "json"]
        )

        assert result.exit_code == 0, f"Command failed: {result.output}"
        payload = json.loads(strip_ansi(result.output))
        assert payload["status"] == "success"
        assert payload["health_score"] == pytest.approx(0.75)
        assert payload["issues_count"] == 1
        assert payload["issues"][0]["title"] == "Stale document"
        assert payload["issues"][0]["type"] == "staleness"
        assert "elapsed_seconds" in payload

    @pytest.mark.parametrize(
        ("global_args", "audit_args"),
        [(["--json"], []), ([], ["--output", "json"])],
        ids=["global-json", "audit-output-json"],
    )
    @patch("openagent_eval.cli.commands.audit.CorpusAuditor")
    def test_audit_json_output_without_quiet(
        self, mock_auditor_cls, corpus_dir, global_args, audit_args
    ):
        """Both JSON flags must produce parseable stdout without --quiet."""
        mock_auditor = mock_auditor_cls.return_value
        mock_auditor.audit = AsyncMock(return_value=make_report(health_score=0.75))

        result = runner.invoke(
            app, [*global_args, "audit", str(corpus_dir), *audit_args]
        )

        assert result.exit_code == 0
        payload = json.loads(result.stdout)
        assert payload["status"] == "success"
        assert payload["health_score"] == pytest.approx(0.75)


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--staleness-days", "-10"),
        ("--similarity-threshold", "2.5"),
        ("--max-documents", "0"),
    ],
)
def test_audit_rejects_out_of_range_options(tmp_path, option, value):
    """Out-of-range tuning options exit with code 2."""
    result = runner.invoke(app, ["audit", str(tmp_path), option, value])

    assert result.exit_code == 2
    assert option in strip_ansi(result.output)


def test_audit_rejects_nan_similarity_threshold(tmp_path):
    """NaN passes Typer's range check, so the auditor's own error must exit 2."""
    result = runner.invoke(
        app, ["audit", str(tmp_path), "--similarity-threshold", "nan"]
    )

    assert result.exit_code == 2
    assert "similarity_threshold" in strip_ansi(result.output)


@pytest.mark.parametrize("encoding", ["ascii", "cp437"])
@pytest.mark.parametrize("width", [20, 30, 40, 50, 80])
def test_issue_table_fits_narrow_output_without_unicode(monkeypatch, encoding, width):
    """Rich shortens cells with an ellipsis, which these encodings don't have."""
    stream = io.TextIOWrapper(io.BytesIO(), encoding=encoding)
    monkeypatch.setattr(audit, "console", Console(file=stream, width=width))
    issue = CorpusIssue(
        issue_type=IssueType.CONTRADICTION,
        severity=IssueSeverity.CRITICAL,
        title="Two documents disagree",
        description="They give different dates",
        document_ids=["a.md", "b.md"],
    )
    report = AuditReport(corpus_path="docs", total_documents=2, issues=[issue])
    audit._display_report(report, elapsed=0.1, verbose=True)
    stream.flush()
