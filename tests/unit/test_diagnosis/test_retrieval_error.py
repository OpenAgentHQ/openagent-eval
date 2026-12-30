"""Tests for diagnosing items whose retriever failed (#460)."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any

import pytest
from typer.testing import CliRunner

from openagent_eval.cli.main import app
from openagent_eval.config.models import Config
from openagent_eval.core.engine import Engine
from openagent_eval.diagnosis import DiagnosisAnalyzer
from openagent_eval.diagnosis.models import BlameTarget, FailureMode
from openagent_eval.providers.base.retriever import Retriever
from openagent_eval.reports.manager import ReportManager

if TYPE_CHECKING:
    from pathlib import Path

    from openagent_eval.providers.base.retriever import Document

ERROR = "ConnectionError: [/db] unreachable"
LOOKUP = {"name": "lookup_order", "arguments": {"order_id": "A100"}}
REFUND = {"name": "refund", "arguments": {"order_id": "A100"}}


def _strip_ansi(text: str) -> str:
    """Remove colour codes, which CI forces on."""
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def _item(**overrides: Any) -> dict[str, Any]:
    """A result whose retriever failed, so it holds the dataset's contexts."""
    item: dict[str, Any] = {
        "question": "What is Python?",
        "answer": "Python is a programming language.",
        "contexts": ["Python is a programming language."],
        "metrics": {"faithfulness": 0.95, "answer_relevancy": 0.9},
        "metadata": {"retrieval_error": ERROR},
    }
    item.update(overrides)
    return item


def _traced(actual: list[dict[str, Any]], **overrides: Any) -> dict[str, Any]:
    metadata = {
        "retrieval_error": ERROR,
        "expected_tool_calls": [LOOKUP],
        "actual_tool_calls": actual,
    }
    return _item(metadata=metadata, **overrides)


def _modes(report: Any) -> list[FailureMode]:
    return [failure.mode for failure in report.failures]


class TestRetrievalError:
    def test_fallback_contexts_do_not_make_the_item_healthy(self) -> None:
        report = DiagnosisAnalyzer().analyze([_item()])

        assert report.overall_health == 0.0
        assert _modes(report) == [FailureMode.RETRIEVAL_ERROR]
        failure = report.failures[0]
        assert failure.blame == BlameTarget.RETRIEVAL
        assert failure.confidence == 0.95
        assert failure.reason == f"Retrieval failed: {ERROR}"

    def test_replaces_the_other_retrieval_checks(self) -> None:
        item = _item(contexts=[], metrics={"context_precision": 0.0})

        report = DiagnosisAnalyzer().analyze([item])

        assert _modes(report) == [FailureMode.RETRIEVAL_ERROR]

    def test_skips_chunking_checks(self) -> None:
        item = _item(contexts=["ab", "word " * 100, "ends mid sen"])

        report = DiagnosisAnalyzer().analyze([item])

        assert _modes(report) == [FailureMode.RETRIEVAL_ERROR]
        assert report.chunking_issues == []

    def test_is_primary_blame_over_several_generation_failures(self) -> None:
        item = _item(metrics={"faithfulness": 0.0, "answer_relevancy": 0.0})
        analyzer = DiagnosisAnalyzer()

        result = analyzer._blamer.analyze(analyzer._extract_scores(item))

        assert len(result.failure_modes) == 3
        assert result.target == BlameTarget.RETRIEVAL
        assert result.confidence == 0.95
        assert result.reason == f"Retrieval failed: {ERROR}"

    @pytest.mark.parametrize("value", [None, "", 3, ["boom"]])
    def test_ignores_values_that_are_not_a_message(self, value: object) -> None:
        item = _item(metadata={"retrieval_error": value})

        report = DiagnosisAnalyzer().analyze([item])

        assert report.overall_health == 1.0

    def test_recommends_checking_the_retriever_first(self) -> None:
        item = _item(metrics={"faithfulness": 0.0, "answer_relevancy": 0.0})

        report = DiagnosisAnalyzer().analyze([item])

        assert report.recommendations[0] == (
            "[RETRIEVAL] (1 failures) Check that the retriever is configured "
            "correctly and reachable."
        )

    @pytest.mark.parametrize("limit", [1, 2, 5])
    def test_missing_generation_warning_follows_retriever_advice(
        self, limit: int
    ) -> None:
        """Keep the retrieval error first and use the next slot for the warning (#565)."""
        analyzer = DiagnosisAnalyzer(max_recommendations=limit)
        # The same retriever error with generation scores gives us the usual advice.
        usual_advice = analyzer.analyze([_item()]).recommendations

        report = analyzer.analyze([_item(metrics={})])

        assert report.overall_health == 0.0
        assert report.blame_summary == {"retrieval": 1}
        assert report.failure_summary == {"retrieval_error": 1}
        recommendations = report.recommendations
        assert 1 <= len(recommendations) <= limit
        assert recommendations[0] == usual_advice[0]

        if limit > 1:
            assert len(recommendations) >= 2
            warning = recommendations[1].lower()
            assert "generation" in warning
            assert "limited" in warning

    @pytest.mark.parametrize("contexts", [[], ["Orders can be refunded."]])
    def test_traced_item_with_matching_calls(self, contexts: list[str]) -> None:
        report = DiagnosisAnalyzer().analyze([_traced([LOOKUP], contexts=contexts)])

        assert report.overall_health == 0.0
        assert _modes(report) == [FailureMode.RETRIEVAL_ERROR]
        assert report.blame_summary == {"retrieval": 1}

    def test_trajectory_failure_keeps_precedence(self) -> None:
        analyzer = DiagnosisAnalyzer()
        item = _traced([REFUND])

        result = analyzer._analyze_trace(item, analyzer._extract_scores(item))

        assert result.target == BlameTarget.TOOL_CALL
        assert FailureMode.RETRIEVAL_ERROR in [f.mode for f in result.failure_modes]


class _BrokenRetriever(Retriever):
    async def retrieve(self, query: str, k: int = 5) -> list[Document]:
        raise ConnectionError("vector store is down")


@pytest.fixture
async def failed_run_report(tmp_path: Path) -> Path:
    config = Config(
        dataset={"path": "unused.json"},
        llm={"provider": "mock", "model": "mock"},
        retriever={"provider": "mock"},
        metrics={"retrieval": ["context_precision"], "generation": ["exact_match"]},
    )
    engine = Engine(config, retriever=_BrokenRetriever())
    dataset = [
        {"question": q, "ground_truth": "A", "context": "A dataset context."}
        for q in ("First?", "Second?")
    ]
    try:
        report = await engine.run(dataset)
    finally:
        engine.shutdown()
    return ReportManager().save_report(report, tmp_path)


class TestEndToEnd:
    async def test_diagnosing_a_failed_run_blames_retrieval(
        self, failed_run_report: Path
    ) -> None:
        results = json.loads(failed_run_report.read_text(encoding="utf-8"))["results"]

        report = DiagnosisAnalyzer().analyze(results)

        assert report.overall_health == 0.0
        assert report.failure_summary["retrieval_error"] == 2
        assert report.blame_summary["retrieval"] == 2
        assert "vector store is down" in report.failures[0].reason

    def test_cli_labels_the_failure_and_escapes_markup(self, tmp_path: Path) -> None:
        path = tmp_path / "report.json"
        path.write_text(json.dumps({"results": [_item()]}), encoding="utf-8")

        result = CliRunner().invoke(app, ["diagnose", str(path), "--verbose"])

        assert result.exit_code == 0, result.output
        output = _strip_ansi(result.output)
        assert "Retrieval Error" in output
        assert "[/db]" in output

    @pytest.mark.parametrize("flags", [[], ["--verbose"]])
    def test_cli_shows_the_first_reason_once(
        self, tmp_path: Path, flags: list[str]
    ) -> None:
        later = _item(metadata={"retrieval_error": "TimeoutError: too slow"})
        path = tmp_path / "report.json"
        path.write_text(json.dumps({"results": [_item(), later]}), encoding="utf-8")

        result = CliRunner().invoke(app, ["diagnose", str(path), *flags])

        assert result.exit_code == 0, result.output
        output = _strip_ansi(result.output)
        assert output.count("[/db]") == 1
        assert output.count("too slow") == len(flags)

    def test_cli_verbose_shows_a_reason_past_the_detailed_failures(
        self, tmp_path: Path
    ) -> None:
        healthy_retriever = _item(contexts=[], metadata={})
        path = tmp_path / "report.json"
        path.write_text(
            json.dumps({"results": [healthy_retriever] * 25 + [_item()]}),
            encoding="utf-8",
        )

        result = CliRunner().invoke(app, ["diagnose", str(path), "--verbose"])

        assert result.exit_code == 0, result.output
        output = _strip_ansi(result.output)
        assert output.count("[/db]") == 1
