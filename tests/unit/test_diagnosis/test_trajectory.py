"""Tests for step-level blame attribution on agent trajectories (#351)."""

from __future__ import annotations

import json
from typing import Any

import pytest

from openagent_eval.diagnosis import DiagnosisAnalyzer
from openagent_eval.diagnosis.models import BlameTarget, FailureMode
from openagent_eval.diagnosis.trajectory import (
    TrajectoryBlame,
    extract_trace,
    has_trace,
)

LOOKUP = {"name": "lookup_order", "arguments": {"order_id": "A100"}}
REFUND = {"name": "refund", "arguments": {"order_id": "A100", "amount": 40.0}}


def _recorded(actual: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    """A result from the RAG pipeline with a recorded trace."""
    return {
        "question": "My order A100 arrived broken.",
        "answer": "Order A100 has been refunded.",
        "contexts": [],
        "metrics": {"tool_call_correctness": 0.5},
        "metadata": {
            "expected_tool_calls": [LOOKUP, REFUND],
            "actual_tool_calls": actual,
            **extra,
        },
    }


def _agent_result(steps: list[dict[str, Any]], **meta: Any) -> dict[str, Any]:
    """A result from the agent pipeline, with its saved trajectory."""
    return {
        "question": "My order A100 arrived broken.",
        "answer": "",
        "contexts": [],
        "metrics": {"tool_call_correctness": 0.5},
        "metadata": {
            "pipeline": "agent",
            "expected_tool_calls": [LOOKUP, REFUND],
            "trajectory": steps,
            "stop_reason": "answer",
            **meta,
        },
    }


def _blame(item: dict[str, Any]) -> Any:
    return TrajectoryBlame().analyze(item["question"], extract_trace(item))


class TestTrajectoryBlame:
    def test_matching_trajectory_is_healthy(self) -> None:
        result = _blame(_recorded([LOOKUP, REFUND]))

        assert result.target == BlameTarget.NONE
        assert result.step is None

    def test_wrong_tool_is_blamed_on_its_step(self) -> None:
        wrong = {"name": "cancel_order", "arguments": {"order_id": "A100"}}
        result = _blame(_recorded([LOOKUP, wrong]))

        assert result.target == BlameTarget.TOOL_CALL
        assert result.step == 2
        assert result.failure_modes[0].mode == FailureMode.WRONG_TOOL
        assert (
            "Step 2: the agent called cancel_order instead of refund" in result.reason
        )

    def test_wrong_arguments_name_the_differing_keys(self) -> None:
        wrong = {"name": "refund", "arguments": {"order_id": "A100", "amount": 4.0}}
        result = _blame(_recorded([LOOKUP, wrong]))

        assert result.step == 2
        assert result.failure_modes[0].mode == FailureMode.WRONG_TOOL_ARGUMENTS
        assert "differs in: amount" in result.reason

    def test_json_types_are_compared_like_the_metric(self) -> None:
        expected = {"name": "flag", "arguments": {"on": True}}
        item = _recorded([{"name": "flag", "arguments": {"on": 1}}])
        item["metadata"]["expected_tool_calls"] = [expected]

        assert _blame(item).failure_modes[0].mode == FailureMode.WRONG_TOOL_ARGUMENTS

    def test_earliest_step_is_the_cause(self) -> None:
        wrong_first = {"name": "lookup_order", "arguments": {"order_id": "B200"}}
        wrong_second = {"name": "cancel_order", "arguments": {}}
        result = _blame(_recorded([wrong_first, wrong_second]))

        assert result.step == 1
        assert [f.step for f in result.failure_modes] == [1, 2]

    def test_missing_and_extra_calls(self) -> None:
        missing = _blame(_recorded([LOOKUP]))
        assert missing.step == 2
        assert missing.failure_modes[0].mode == FailureMode.MISSING_TOOL_CALL
        assert "stopped after 1 call." in missing.reason

        extra_call = {"name": "send_email", "arguments": {}}
        extra = _blame(_recorded([LOOKUP, REFUND, extra_call]))
        assert extra.step == 3
        assert extra.failure_modes[0].mode == FailureMode.EXTRA_TOOL_CALL

    def test_tool_errors_from_the_agent_pipeline(self) -> None:
        wrong_order = {"name": "lookup_order", "arguments": {"order_id": "A101"}}
        steps = [
            {"tool_call": wrong_order, "tool_error": "KeyError: 'No order A101'"},
            {"answer": "I couldn't find it.", "tool_call": None},
        ]
        result = _blame(_agent_result(steps))

        assert result.step == 1
        modes = [f.mode for f in result.failure_modes]
        assert FailureMode.WRONG_TOOL_ARGUMENTS in modes
        assert FailureMode.TOOL_ERROR in modes
        assert FailureMode.MISSING_TOOL_CALL in modes

    def test_error_from_an_expected_call_is_not_blamed(self) -> None:
        # The dataset expects the lookup to fail: the order doesn't exist.
        lookup = {"name": "lookup_order", "arguments": {"order_id": "Z999"}}
        steps = [
            {"tool_call": lookup, "tool_error": "KeyError: 'No order Z999'"},
            {"answer": "No order Z999 exists.", "tool_call": None},
        ]
        item = _agent_result(steps)
        item["metadata"]["expected_tool_calls"] = [lookup]

        result = _blame(item)
        assert result.target == BlameTarget.NONE
        assert result.failure_modes == []

    def test_no_actual_calls_wording(self) -> None:
        result = _blame(_recorded([]))

        assert result.step == 1
        assert result.failure_modes[0].mode == FailureMode.MISSING_TOOL_CALL
        assert "no tool calls were recorded" in result.reason
        assert "stopped after 0" not in result.reason

    def test_unnamed_tool_is_rendered_by_description(self) -> None:
        item = _recorded([{"name": None, "arguments": {}}])
        item["metadata"]["expected_tool_calls"] = [LOOKUP]

        result = _blame(item)
        assert result.failure_modes[0].mode == FailureMode.WRONG_TOOL
        assert "called an unnamed tool instead of lookup_order" in result.reason
        assert "None" not in result.reason

    def test_tool_errors_without_expected_calls(self) -> None:
        steps = [{"tool_call": LOOKUP, "tool_error": "TimeoutError: slow"}]
        item = _agent_result(steps)
        del item["metadata"]["expected_tool_calls"]

        result = _blame(item)
        assert result.step == 1
        assert [f.mode for f in result.failure_modes] == [FailureMode.TOOL_ERROR]

    def test_step_limit(self) -> None:
        steps = [{"tool_call": LOOKUP}, {"tool_call": LOOKUP}]
        item = _agent_result(steps, stop_reason="max_steps")
        item["metadata"]["expected_tool_calls"] = [LOOKUP, LOOKUP]

        result = _blame(item)
        assert result.failure_modes[0].mode == FailureMode.STEP_LIMIT_REACHED
        assert result.step == 2

    def test_top_level_trajectory_is_read_like_has_trace(self) -> None:
        item = {
            "question": "q",
            "trajectory": [{"tool_call": LOOKUP, "tool_error": "boom"}],
        }

        assert has_trace(item)
        trace = extract_trace(item)
        assert [step.tool for step in trace.actual] == ["lookup_order"]
        assert _blame(item).failure_modes[0].mode == FailureMode.TOOL_ERROR

    def test_has_trace(self) -> None:
        assert has_trace(_recorded([LOOKUP]))
        assert has_trace({"expected_tool_calls": [], "metadata": {}})
        assert not has_trace({"question": "q", "metadata": {"latency_ms": 3}})
        assert not has_trace({"question": "q", "metadata": None})

    def test_malformed_entries_do_not_crash(self) -> None:
        item = _agent_result(
            ["junk", {"tool_call": "not a dict"}, {"tool_call": REFUND}]
        )
        item["metadata"]["expected_tool_calls"] = ["lookup_order", {"name": "refund"}]

        result = _blame(item)
        assert result.target == BlameTarget.TOOL_CALL


class TestAnalyzerWithTrajectories:
    def test_agent_item_is_blamed_on_a_step_not_on_retrieval(self) -> None:
        wrong = {"name": "cancel_order", "arguments": {"order_id": "A100"}}
        report = DiagnosisAnalyzer().analyze([_recorded([LOOKUP, wrong])])

        assert report.blame_summary == {"tool_call": 1}
        assert report.failure_summary == {"wrong_tool_call": 1}
        assert report.failures[0].step == 2
        assert report.recommendations[0].startswith("[TOOL_CALL] (1 failures)")
        assert report.overall_health == 0.0
        payload = report.to_dict()
        assert payload["failures"][0]["step"] == 2
        json.dumps(payload)

    def test_healthy_agent_item(self) -> None:
        report = DiagnosisAnalyzer().analyze([_recorded([LOOKUP, REFUND])])

        assert report.overall_health == 1.0
        assert report.blame_summary == {}

    @pytest.mark.parametrize(
        "item",
        [
            pytest.param(
                _agent_result([{"tool_call": LOOKUP}, {"tool_call": REFUND}]),
                id="agent-trajectory",
            ),
            pytest.param(_recorded([LOOKUP, REFUND]), id="recorded-calls-only"),
        ],
    )
    def test_matching_trajectory_does_not_warn_about_missing_metrics(
        self, item: dict[str, Any]
    ) -> None:
        """Tool calls can be checked directly without RAG metrics (issue #565)."""
        report = DiagnosisAnalyzer().analyze([{**item, "metrics": {}}])

        assert report.overall_health == 1.0
        assert report.blame_summary == {}
        recommendations = " ".join(report.recommendations).lower().replace("_", " ")
        assert "retrieval" not in recommendations
        assert "generation" not in recommendations
        assert "context precision" not in recommendations
        assert "context recall" not in recommendations
        assert "answer relevancy" not in recommendations
        assert "faithfulness" not in recommendations

    def test_traced_retrieval_timeout_warns_only_about_missing_generation(self) -> None:
        """A timeout proves retrieval was attempted even without passages (#565)."""
        item = _recorded([LOOKUP, REFUND], retrieval_error="TimeoutError: timed out")
        item["metrics"] = {}

        report = DiagnosisAnalyzer().analyze([item])

        assert report.overall_health == 0.0
        assert report.blame_summary == {"retrieval": 1}
        assert report.failure_summary == {"retrieval_error": 1}
        recommendations = " ".join(report.recommendations).lower()
        assert "retrieval diagnosis was limited" not in recommendations
        assert "generation diagnosis was limited" in recommendations

    def test_correct_trajectory_with_a_bad_answer_blames_generation(self) -> None:
        item = _recorded([LOOKUP, REFUND])
        item["answer"] = "The weather is lovely today in the city."
        item["metrics"] = {"answer_relevancy": 0.1}

        report = DiagnosisAnalyzer().analyze([item])
        assert report.blame_summary == {"generation": 1}
        assert report.failures[0].step is None

    def test_rag_items_are_unchanged(self) -> None:
        rag_item = {
            "question": "What is RAG?",
            "answer": "x",
            "contexts": [],
            "metrics": {"context_precision": 0.9},
            "metadata": {},
        }
        report = DiagnosisAnalyzer().analyze([rag_item])

        assert report.failure_summary == {"empty_retrieval": 1}
        assert "step" not in report.to_dict()["failures"][0]

    @pytest.mark.parametrize("contexts", [[], ["ctx one", "ctx two"]])
    def test_mixed_run(self, contexts: list[str]) -> None:
        wrong = {"name": "refund", "arguments": {"order_id": "A100"}}
        agent_item = _recorded([LOOKUP, wrong])
        agent_item["contexts"] = contexts
        rag_item = {
            "question": "q",
            "answer": "an answer long enough",
            "contexts": ["context"],
            "metrics": {"context_precision": 0.1},
            "metadata": {},
        }

        report = DiagnosisAnalyzer().analyze([agent_item, rag_item])
        assert report.blame_summary["tool_call"] == 1
        assert report.blame_summary["retrieval"] >= 1


class TestReviewFollowUps:
    def test_short_low_relevancy_answer_without_contexts_is_flagged(self) -> None:
        item = _recorded([LOOKUP, REFUND])
        item["answer"] = "x"
        item["metrics"] = {"answer_relevancy": 0.1}

        report = DiagnosisAnalyzer().analyze([item])
        assert report.blame_summary == {"generation": 1}
        assert report.failure_summary == {"off_topic_answer": 1}

    def test_short_relevant_answer_without_contexts_is_fine(self) -> None:
        item = _recorded([LOOKUP, REFUND])
        item["answer"] = "Done."
        item["metrics"] = {"answer_relevancy": 0.9}

        assert DiagnosisAnalyzer().analyze([item]).overall_health == 1.0

    def test_recorded_calls_win_over_a_different_trajectory(self) -> None:
        wrong = {"name": "cancel_order", "arguments": {"order_id": "A100"}}
        item = _recorded([LOOKUP, wrong])
        item["metadata"]["trajectory"] = [{"tool_call": LOOKUP}, {"tool_call": REFUND}]

        result = _blame(item)
        assert result.step == 2
        assert result.failure_modes[0].mode == FailureMode.WRONG_TOOL

    def test_matching_trajectory_adds_its_tool_errors(self) -> None:
        item = _recorded([LOOKUP, REFUND])
        del item["metadata"]["expected_tool_calls"]
        item["metadata"]["trajectory"] = [
            {"tool_call": LOOKUP},
            {"tool_call": REFUND, "tool_error": "TimeoutError: slow"},
        ]

        result = _blame(item)
        assert [f.mode for f in result.failure_modes] == [FailureMode.TOOL_ERROR]
        assert result.step == 2

    def test_actual_only_trace_is_not_counted_as_a_match(self) -> None:
        item = _recorded([LOOKUP])
        del item["metadata"]["expected_tool_calls"]

        report = DiagnosisAnalyzer().analyze([item])
        assert report.overall_health == 0.0
        assert report.failure_summary == {}
        assert report.blame_summary == {}

    def test_clean_agent_run_without_expected_calls_is_unknown(self) -> None:
        item = _agent_result([{"tool_call": LOOKUP}, {"answer": "Order A100 found."}])
        del item["metadata"]["expected_tool_calls"]
        item["answer"] = "Order A100 was found and is on its way."
        item["metrics"] = {"answer_relevancy": 0.9}
        analyzer = DiagnosisAnalyzer()

        result = analyzer._analyze_trace(item, analyzer._extract_scores(item))
        assert result.target == BlameTarget.UNKNOWN
        assert "no expected tool calls" in result.reason.lower()
        report = analyzer.analyze([item])
        assert report.overall_health == 0.0
        assert "retrieval" not in report.blame_summary
        assert "empty_retrieval" not in report.failure_summary

    def test_agent_run_without_expected_calls_still_checks_its_answer(self) -> None:
        item = _agent_result([{"tool_call": LOOKUP}])
        del item["metadata"]["expected_tool_calls"]
        item["answer"] = "The weather is lovely today in the city."
        item["metrics"] = {"answer_relevancy": 0.1}

        report = DiagnosisAnalyzer().analyze([item])
        assert report.blame_summary == {"generation": 1}

    def test_rag_item_without_contexts_is_still_blamed_on_retrieval(self) -> None:
        rag_item = {
            "question": "q?",
            "answer": "A long enough answer here.",
            "contexts": [],
            "metrics": {"answer_relevancy": 0.9},
            "metadata": {"latency_ms": 12},
        }

        report = DiagnosisAnalyzer().analyze([rag_item])
        assert report.failure_summary == {"empty_retrieval": 1}
        assert report.blame_summary == {"retrieval": 1}
