"""Tests for the short results the MCP tools return."""

from __future__ import annotations

import pytest

from openagent_eval.exceptions.mcp import MCPRequestError
from openagent_eval.mcp import results
from tests.unit.test_mcp.conftest import make_item, make_report


def test_overview_reports_measurement_problems() -> None:
    report = make_report(
        [make_item("q", {"mrr": 0.0})],
        retrieval_failures=1,
        retrieval_error="refused",
        metric_errors={"mrr": 1},
    )

    problems = results.overview(report).measurement_problems

    assert problems == [
        "Retrieval failed for 1 item(s): refused",
        "mrr failed on 1 item, counted as the worst score",
    ]


def test_overview_reads_json_generator_reports_without_a_summary() -> None:
    found = results.overview(
        {"configuration": {"llm": {"provider": "openai"}}, "results": [{}]}
    )

    assert (found.provider, found.items, found.metrics) == ("openai", 1, {})
    # Reports from before 1.1.0 don't record metric direction.
    assert found.lower_is_better == ["hallucination"]


def test_details_ranks_lower_is_better_metrics_the_right_way_up() -> None:
    report = make_report(
        [
            make_item("honest", {"hallucination": 0.1}),
            make_item("made up", {"hallucination": 0.9}),
            make_item("perfect", {"hallucination": 0.0}),
        ],
        lower_is_better_metrics=["hallucination"],
    )

    found = results.details(report, worst=1)

    assert [item.question for item in found.worst_items] == ["made up"]
    assert found.more_items == 1  # "perfect" isn't counted


def test_details_ignores_speed_and_cost_when_ranking() -> None:
    report = make_report([make_item("q", {"exact_match": 1.0, "latency": 0.1})])

    assert results.details(report, worst=5).worst_items == []
    assert len(results.details(report, 5, metric="latency").worst_items) == 1


@pytest.mark.parametrize(
    ("metadata", "problem"),
    [
        ({"failed": True, "error": "boom"}, "item failed: boom"),
        ({"retrieval_error": "refused"}, "retrieval failed: refused"),
        ({"metric_errors": {"mrr": "x"}}, "metrics failed: mrr"),
    ],
)
def test_details_shows_items_whose_scores_were_not_measured(
    metadata: dict[str, object], problem: str
) -> None:
    report = make_report([make_item("q", {"exact_match": 1.0}, metadata=metadata)])

    assert results.details(report, worst=5).worst_items[0].problem == problem


def test_details_cuts_long_text() -> None:
    item = make_item("q", {"mrr": 0.0}, answer="x" * 501, contexts=["y" * 600] * 6)

    shown = results.details(make_report([item]), worst=1).worst_items[0]

    assert shown.answer == "x" * 500 + "…"
    assert (len(shown.contexts), shown.truncated) == (5, True)


def test_details_rejects_a_metric_nobody_scored() -> None:
    with pytest.raises(MCPRequestError, match="Scored metrics: mrr"):
        results.details(make_report([make_item("q", {"mrr": 1.0})]), 5, metric="bleu")


def test_compare_uses_only_shared_items() -> None:
    before = make_report(
        [make_item("same", {"mrr": 0.5}), make_item("old", {"mrr": 0.0})]
    )
    after = make_report(
        [make_item("same", {"mrr": 0.5}), make_item("new", {"mrr": 1.0, "ndcg": 1.0})]
    )

    found = results.compare(before, after)

    assert [(m.name, m.result, m.items_compared) for m in found.metrics] == [
        ("mrr", "same", 1)
    ]
    assert found.not_compared == [
        "1 item(s) are only in the baseline run",
        "1 item(s) are only in the candidate run",
        "Not scored by both runs on any item: ndcg",
    ]


def test_compare_knows_which_direction_is_better() -> None:
    before = make_report([make_item("q", {"hallucination": 0.8, "mrr": 0.5})])
    after = make_report([make_item("q", {"hallucination": 0.2, "mrr": 0.5})])

    found = results.compare(before, after)

    assert {m.name: m.result for m in found.metrics} == {
        "hallucination": "better",
        "mrr": "same",
    }
    assert (found.improved_count, found.regressed_count) == (1, 0)


def test_compare_matches_repeated_questions_in_order() -> None:
    before = make_report([make_item("q", {"mrr": 0.0}), make_item("q", {"mrr": 1.0})])
    after = make_report([make_item("q", {"mrr": 1.0}), make_item("q", {"mrr": 0.0})])

    found = results.compare(before, after)

    assert (found.improved_count, found.regressed_count) == (1, 1)


def test_diagnose_limits_failures_and_keeps_counts() -> None:
    items = [
        make_item(f"q{i}", {"mrr": 0.0}, metadata={"retrieval_error": "refused"})
        for i in range(3)
    ]

    found = results.diagnose(make_report(items), limit=1)

    assert len(found.failures) == 1
    assert found.more_failures == sum(found.failure_modes.values()) - 1
    assert found.blame.get("retrieval", 0) >= 3


def test_overview_reads_the_time_of_an_exported_report() -> None:
    found = results.overview({"metadata": {"timestamp": "2026-12-27T00:00:00+00:00"}})

    assert found.created_at == "2026-12-27T00:00:00+00:00"


def test_diagnose_refuses_a_report_without_items() -> None:
    with pytest.raises(MCPRequestError, match="no items"):
        results.diagnose(make_report([], total_items=5), limit=10)


def test_reports_that_leave_out_items_say_so() -> None:
    report = make_report([make_item("q", {"exact_match": 1.0})], total_items=5)

    problems = results.diagnose(report, limit=10).measurement_problems

    assert problems == ["Only 1 of 5 items are in this report; the rest aren't shown"]
