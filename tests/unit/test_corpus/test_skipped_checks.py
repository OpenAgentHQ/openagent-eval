"""An audit must not call a corpus healthy on the strength of skipped checks."""

from __future__ import annotations

import json
import re
import sys

import pytest
from typer.testing import CliRunner

from openagent_eval.cli.main import app
from openagent_eval.corpus.auditor import CorpusAuditor
from openagent_eval.exceptions.corpus import CorpusAuditError

runner = CliRunner()


def _plain(text: str) -> str:
    """Drop colour codes, which CI forces on."""
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


TEXT = "The notice period for enterprise contracts is {} days in every region."


class _LLM:
    def __init__(self, *responses: str | Exception) -> None:
        self._responses = list(responses)

    async def generate(self, prompt: str) -> str:
        response = self._responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


@pytest.fixture
def corpus(tmp_path):
    path = tmp_path / "kb"
    path.mkdir()
    for index, days in enumerate((30, 60)):
        (path / f"{index}.txt").write_text(TEXT.format(days), encoding="utf-8")
    return path


@pytest.fixture
def no_embeddings(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)


async def test_skipped_checks_are_reported_with_reasons(corpus, no_embeddings):
    report = await CorpusAuditor().audit(str(corpus))

    assert report.checks_performed == ["staleness"]
    assert set(report.skipped_checks) == {"contradiction", "duplicate", "coverage"}
    assert "LLM" in report.skipped_checks["contradiction"]
    assert "openagent-eval[corpus]" in report.skipped_checks["duplicate"]
    assert "across 1 check." in report.summary


async def test_audit_fails_when_no_check_could_run(corpus, no_embeddings):
    auditor = CorpusAuditor(checks=["contradiction", "duplicate"])

    with pytest.raises(CorpusAuditError, match="No checks could run"):
        await auditor.audit(str(corpus))


async def test_failed_llm_comparisons_are_not_a_clean_result(corpus):
    auditor = CorpusAuditor(
        llm_provider=_LLM(ConnectionError("api down")),
        checks=["contradiction", "staleness"],
    )

    report = await auditor.audit(str(corpus))

    assert "contradiction" not in report.checks_performed
    assert "api down" in report.skipped_checks["contradiction"]


async def test_partly_failed_comparisons_add_a_warning(corpus):
    (corpus / "2.txt").write_text(TEXT.format(90), encoding="utf-8")
    clean = '{"contradicts": false, "confidence": 0.1}'
    auditor = CorpusAuditor(
        llm_provider=_LLM(clean, "not json", clean), checks=["contradiction"]
    )

    report = await auditor.audit(str(corpus))

    assert report.checks_performed == ["contradiction"]
    assert "1 of 3" in report.warnings[0]


def test_cli_does_not_claim_a_clean_corpus(corpus, no_embeddings):
    result = runner.invoke(app, ["audit", str(corpus)])
    output = " ".join(_plain(result.output).split())

    assert result.exit_code == 0
    assert "3 checks skipped" in output
    assert "No issues found in the checks that ran" in output
    assert "openagent-eval[corpus]" in output


def test_cli_json_lists_skipped_checks(corpus, no_embeddings):
    result = runner.invoke(app, ["--quiet", "audit", str(corpus), "--output", "json"])

    payload = json.loads(result.output)
    assert set(payload["skipped_checks"]) == {"contradiction", "duplicate", "coverage"}


def test_cli_llm_option_enables_contradiction_check(corpus, monkeypatch):
    seen = []

    def fake_provider(config):
        seen.append((config.provider, config.model))
        return _LLM(
            '{"contradicts": true, "confidence": 0.95, "topic": "notice period"}'
        )

    monkeypatch.setattr(
        "openagent_eval.cli.commands.audit.get_llm_provider", fake_provider
    )

    result = runner.invoke(
        app,
        [
            "audit",
            str(corpus),
            "--checks",
            "contradiction",
            "--llm-provider",
            "openai",
            "--llm-model",
            "gpt-4o-mini",
            "--output",
            "json",
        ],
    )

    assert seen == [("openai", "gpt-4o-mini")]
    assert "notice period" in result.output


def test_cli_reports_a_provider_that_cannot_be_created(corpus, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    result = runner.invoke(
        app,
        ["audit", str(corpus), "--llm-provider", "openai", "--llm-model", "gpt-4o"],
    )

    assert result.exit_code == 2
    assert "Error:" in _plain(result.output)


@pytest.mark.parametrize("option", ["--llm-provider", "--llm-model"])
def test_cli_needs_both_llm_options(corpus, option):
    result = runner.invoke(app, ["audit", str(corpus), option, "x"])

    assert result.exit_code == 2


@pytest.mark.parametrize(
    "verdict",
    [
        "{}",
        '{"contradicts": "false", "confidence": 0.95}',
        '{"contradicts": 1, "confidence": 0.95}',
        '{"contradicts": false}',
        '{"contradicts": true, "confidence": "0.95"}',
        '{"contradicts": true, "confidence": true}',
        '{"contradicts": true, "confidence": NaN}',
        '{"contradicts": true, "confidence": 95}',
        '{"contradicts": true, "confidence": -1}',
    ],
)
async def test_malformed_verdict_is_a_failed_comparison(corpus, verdict):
    """It is neither a contradiction nor a clean pair."""
    auditor = CorpusAuditor(
        llm_provider=_LLM(verdict), checks=["contradiction", "staleness"]
    )

    report = await auditor.audit(str(corpus))

    assert report.issues == []
    assert "contradiction" in report.skipped_checks


def test_cli_json_is_parseable_without_quiet(corpus):
    result = runner.invoke(
        app, ["audit", str(corpus), "--checks", "staleness", "--output", "json"]
    )

    assert result.exit_code == 0
    assert json.loads(result.stdout)["checks_performed"] == ["staleness"]


@pytest.mark.parametrize(
    ("options", "exit_code"),
    [
        (["--checks", "contradiction"], 3),
        (["--llm-provider", "openai"], 2),
        (["--checks", "nonsense"], 2),
    ],
)
def test_cli_errors_stay_off_json_stdout(corpus, options, exit_code):
    result = runner.invoke(app, ["audit", str(corpus), "--output", "json", *options])

    assert result.exit_code == exit_code
    assert result.stdout == ""
    assert "Error:" in _plain(result.stderr)


async def test_single_document_skips_pair_checks_without_diluting_staleness(
    tmp_path, no_embeddings
):
    (tmp_path / "only.txt").write_text("Last updated: 2001-01-01", encoding="utf-8")
    auditor = CorpusAuditor(checks=["duplicate", "coverage", "staleness"])

    report = await auditor.audit(str(tmp_path))

    assert report.checks_performed == ["staleness"]
    assert set(report.skipped_checks) == {"duplicate", "coverage"}
    assert report.health_score == 0.0


async def test_single_document_has_no_score_when_all_checks_skip(
    tmp_path, no_embeddings
):
    (tmp_path / "only.txt").write_text("hello world", encoding="utf-8")
    auditor = CorpusAuditor(checks=["duplicate", "coverage"])

    with pytest.raises(CorpusAuditError, match="No checks could run") as error:
        await auditor.audit(str(tmp_path))

    assert "duplicate" in str(error.value)
    assert "coverage" in str(error.value)


def test_single_document_cli_does_not_emit_a_perfect_score(tmp_path, no_embeddings):
    (tmp_path / "only.txt").write_text("hello world", encoding="utf-8")
    result = runner.invoke(
        app,
        ["audit", str(tmp_path), "--checks", "duplicate,coverage", "--output", "json"],
    )

    assert result.exit_code == 3
    assert result.stdout == ""
    assert "No checks could run" in _plain(result.stderr)
