"""Tests for the short results the MCP tools return."""

from __future__ import annotations

import pytest

from openagent_eval.exceptions.mcp import MCPRequestError
from openagent_eval.mcp import results
from openagent_eval.mcp.saved import clean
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


def test_details_shows_all_problems_on_a_ranked_item() -> None:
    item = make_item(
        "q",
        {"exact_match": 0.5, "mrr": 0.0, "bleu": 0.0},
        metadata={
            "retrieval_error": "refused",
            "metric_errors": {"mrr": "x", "bleu": "y"},
        },
    )

    shown = results.details(make_report([item]), worst=1, metric="exact_match")

    problem = shown.worst_items[0].problem
    assert problem is not None
    assert "retrieval failed: refused" in problem
    assert "metrics failed: bleu, mrr" in problem


def test_long_retrieval_error_does_not_hide_metric_failures() -> None:
    item = make_item(
        "q",
        {"mrr": 0.0},
        metadata={"retrieval_error": "x" * 600, "metric_errors": {"mrr": "x"}},
    )

    problem = results.details(make_report([item]), worst=1).worst_items[0].problem

    assert problem is not None
    assert "retrieval failed" in problem and "metrics failed: mrr" in problem
    assert len(problem) <= results.MAX_TEXT + 1


def test_details_counts_only_relevant_failures_for_the_selected_metric() -> None:
    report = make_report(
        [
            make_item(
                "unrelated",
                {"exact_match": 1.0, "mrr": 0.0},
                metadata={"metric_errors": {"mrr": "error"}},
            ),
            make_item("low", {"exact_match": 0.5}),
        ]
    )

    assert results.details(report, worst=0, metric="exact_match").more_items == 1
    shown = results.details(report, worst=5, metric="exact_match")
    assert [item.question for item in shown.worst_items] == ["low"]
    assert results.details(report, worst=0).more_items == 2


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


@pytest.mark.parametrize(
    ("metadata", "reason"),
    [
        ({"failed": True, "error": "boom"}, "Evaluation failed"),
        ({"retrieval_error": "refused"}, "Retrieval failed"),
        ({"metric_errors": {"exact_match": "boom"}}, "exact_match failed"),
    ],
)
@pytest.mark.parametrize("broken_side", ["baseline", "candidate"])
def test_compare_leaves_out_scores_that_were_not_measured(
    metadata: dict[str, object], reason: str, broken_side: str
) -> None:
    good = make_report([make_item("q", {"exact_match": 1.0})])
    broken = make_report([make_item("q", {"exact_match": 0.0}, metadata=metadata)])
    pair = (broken, good) if broken_side == "baseline" else (good, broken)

    found = results.compare(*pair)

    assert found.metrics == []
    assert (found.improved_count, found.regressed_count) == (0, 0)
    assert any(
        reason in note and broken_side in note and "1 item(s)" in note
        for note in found.not_compared
    ), found.not_compared


def test_compare_keeps_items_that_both_used_the_dataset_context() -> None:
    # A config without a retriever gets a default one, which may not be installed.
    metadata = {"retrieval_error": "No module named 'chromadb'"}
    before = make_report([make_item("q", {"exact_match": 0.0}, metadata=metadata)])
    after = make_report([make_item("q", {"exact_match": 1.0}, metadata=metadata)])

    assert results.compare(before, after).improved_count == 1


def test_compare_keeps_the_other_metrics_of_an_item() -> None:
    metadata = {"metric_errors": {"rouge": "boom"}}
    before = make_report([make_item("q", {"exact_match": 0.0, "rouge": 0.5})])
    after = make_report(
        [make_item("q", {"exact_match": 1.0, "rouge": 0.0}, metadata=metadata)]
    )

    found = results.compare(before, after)

    assert [m.name for m in found.metrics] == ["exact_match"]
    assert found.improved_count == 1


def test_compare_matches_repeated_questions_by_ground_truth() -> None:
    items = [
        make_item("Summarize", {"mrr": score}, ground_truth=truth)
        for truth, score in (("alpha", 1.0), ("beta", 0.0), ("gamma", 1.0))
    ]
    reordered = [items[2], items[0], items[1]]

    for candidate in (reordered, items[1:]):
        found = results.compare(make_report(items), make_report(candidate))
        assert (found.improved_count, found.regressed_count) == (0, 0)


def test_compare_points_out_changed_ground_truth() -> None:
    before = make_report([make_item("q", {"mrr": 0.0}, ground_truth="old")])
    after = make_report([make_item("q", {"mrr": 1.0}, ground_truth="new")])

    found = results.compare(before, after)

    assert found.improved_count == 1
    assert found.not_compared == [
        "1 item(s) have a different ground truth in the two runs, "
        "so their scores can change even if the answers didn't"
    ]


def test_compare_leaves_out_metrics_scored_by_another_method() -> None:
    def report(score: float, method: str) -> dict[str, object]:
        metadata = {"metric_methods": {"faithfulness": method}}
        return make_report([make_item("q", {"faithfulness": score}, metadata=metadata)])

    found = results.compare(report(0.0, "nli"), report(1.0, "word_overlap"))

    assert (found.metrics, found.improved_count) == ([], 0)
    assert (
        "faithfulness was scored by nli in the baseline run and by word_overlap in "
        "the candidate run on 1 item(s)"
    ) in found.not_compared


def test_long_errors_are_cut() -> None:
    report = make_report(
        [make_item("q", {"mrr": 0.0})], retrieval_failures=1, retrieval_error="x" * 9999
    )

    assert len(results.overview(report).measurement_problems[0]) <= 501


def test_clean_replaces_text_that_cannot_be_sent() -> None:
    report = make_report([make_item("bad \udce9 name", {"mrr": 0.0})])

    question = results.details(clean(report), 1).worst_items[0].question

    assert question.encode("utf-8") == b"bad ? name"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 10**400])
def test_clean_drops_numbers_that_cannot_be_sent(value: float) -> None:
    report = make_report(
        [make_item("q", {"mrr": value, "ndcg": 0.5})],
        metrics_summary={"mrr": value, "ndcg": 0.5},
    )

    found = results.details(clean(report), 1)

    assert found.metrics == {"ndcg": 0.5}
    assert found.worst_items[0].metrics == {"ndcg": 0.5}


@pytest.mark.parametrize(
    "broken",
    [
        {"summary": [1]},
        {"results": {"a": 1}},
        {"config": {"llm": "openai"}},
        {"results": [{"metrics": [1]}]},
        {"results": [{"metadata": "x"}]},
        {"summary": {"metric_errors": 3}},
    ],
)
def test_clean_refuses_malformed_reports(broken: dict[str, object]) -> None:
    with pytest.raises(MCPRequestError, match="isn't a readable"):
        clean({**make_report([]), **broken})
