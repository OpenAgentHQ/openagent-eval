"""Tests for the DiagnosisAnalyzer orchestrator."""

from __future__ import annotations

import pytest

from openagent_eval.diagnosis.analyzer import DiagnosisAnalyzer
from openagent_eval.diagnosis.models import DiagnosisReport


def _runbook_item(metrics: dict[str, float]) -> dict[str, object]:
    """Keep the question, answer and retrieved passage fixed across metric cases."""
    return {
        "question": "What must I attach before rerunning a timed-out CI job?",
        "answer": (
            "Attach a copy of the original Playwright trace to the investigation ticket."
        ),
        "contexts": [
            "Before rerunning a timed-out CI job, attach a copy of the original "
            "Playwright trace to the investigation ticket."
        ],
        "metrics": metrics,
    }


def _mixed_rag_items() -> list[dict[str, object]]:
    """Three RAG results, only the last of which lacks generation metrics."""
    retrieval = {"context_precision": 0.90, "context_recall": 0.85}
    generation = {"faithfulness": 0.95, "answer_relevancy": 0.90}
    return [
        _runbook_item(retrieval | generation),
        _runbook_item({"hit_rate": 1.0, "hallucination": 0.0}),
        _runbook_item(retrieval),
    ]


_QUESTION_ORDERS = [
    pytest.param(True, id="timeout-first"),
    pytest.param(False, id="wrong-answer-first"),
]


def _mixed_failure_items(
    timeout_first: bool, wrong_answer_metrics: dict[str, float]
) -> list[dict[str, object]]:
    """Pair a retrieval timeout with an answer that contradicts the runbook."""
    timeout: dict[str, object] = {
        "question": "What should I record if the retry passes?",
        "answer": "Record both the timeout and the successful retry on the ticket.",
        # The dataset supplies a fallback passage when retrieval times out.
        "contexts": [
            "If the retry passes, record both the initial timeout and the "
            "successful retry on the investigation ticket."
        ],
        "metadata": {"retrieval_error": "TimeoutError: retriever timed out"},
        "metrics": {"faithfulness": 0.95},
    }
    wrong_answer = _runbook_item(wrong_answer_metrics)
    wrong_answer["answer"] = "Pasting a link to the trace is enough."
    return [timeout, wrong_answer] if timeout_first else [wrong_answer, timeout]


class TestDiagnosisAnalyzer:
    """Tests for DiagnosisAnalyzer."""

    def setup_method(self) -> None:
        """Set up test fixtures."""
        self.analyzer = DiagnosisAnalyzer()

    def test_empty_results(self) -> None:
        """Empty results should produce a valid but empty report."""
        report = self.analyzer.analyze([])
        assert isinstance(report, DiagnosisReport)
        assert report.total_items == 0
        assert report.overall_health == 1.0
        assert report.blame_summary == {}
        assert report.failure_summary == {}
        assert report.failures == []
        assert report.diagnostic_coverage == {
            "retrieval": {"eligible_items": 0, "items_without_usable_scores": 0},
            "generation": {"eligible_items": 0, "items_without_usable_scores": 0},
        }

    def test_healthy_items(self) -> None:
        """Items with good scores should produce healthy report."""
        results = [
            {
                "question": f"Question {i}?",
                "answer": "A good answer.",
                "contexts": ["Context 1", "Context 2"],
                "metrics": {
                    "context_precision": 0.9,
                    "context_recall": 0.85,
                    "faithfulness": 0.92,
                    "answer_relevancy": 0.88,
                },
                "metadata": {"latency_ms": 100.0},
            }
            for i in range(5)
        ]
        report = self.analyzer.analyze(results)
        assert report.total_items == 5
        assert report.overall_health == 1.0  # All healthy
        assert report.blame_summary == {}

    def test_generation_error_without_answer_relevancy(self) -> None:
        report = self.analyzer.analyze(
            [
                {
                    "question": "q",
                    "answer": "",
                    "contexts": ["ctx text"],
                    "metrics": {"faithfulness": 0.0, "exact_match": 0.0},
                    "metadata": {"error": "HTTP 500"},
                }
            ]
        )

        assert report.overall_health == 0.0
        assert report.blame_summary == {"generation": 1}
        assert report.failure_summary == {"generation_error": 1}
        assert "HTTP 500" in report.failures[0].reason
        assert report.recommendations[0].startswith("[GENERATION] (1 failures)")

    def test_failed_item_without_error_message_uses_error_type(self) -> None:
        report = self.analyzer.analyze(
            [
                {
                    "contexts": [],
                    "metadata": {
                        "failed": True,
                        "error": "",
                        "error_type": "TimeoutError",
                    },
                }
            ]
        )

        assert report.failure_summary == {"generation_error": 1}
        assert report.failures[0].reason == "Generation failed: TimeoutError"

    def test_failed_item_without_error_details_still_blames_generation(self) -> None:
        report = self.analyzer.analyze([{"metadata": {"failed": True}}])

        assert report.failure_summary == {"generation_error": 1}
        assert report.failures[0].reason == "Generation failed: Unknown error"

    def test_error_type_alone_does_not_mark_a_call_as_failed(self) -> None:
        report = self.analyzer.analyze(
            [
                {
                    "contexts": ["ctx"],
                    "metadata": {"failed": False, "error_type": "TimeoutError"},
                }
            ]
        )

        assert "generation_error" not in report.failure_summary

    def test_failed_item_placeholders_do_not_trigger_score_checks(self) -> None:
        for extra in ({}, {"pipeline": "agent", "trajectory": []}):
            report = self.analyzer.analyze(
                [
                    {
                        "question": "q",
                        "answer": "",
                        "contexts": [],
                        "metrics": {"answer_relevancy": 0.0},
                        "metadata": {"failed": True, "error": "Timed out", **extra},
                    }
                ]
            )

            assert report.failure_summary == {"generation_error": 1}
            assert report.overall_health == 0.0
            assert "Timed out" in report.failures[0].reason

    def test_failed_call_is_left_out_of_diagnostic_coverage(self) -> None:
        """A failed call has no usable scores, which isn't a missing metric."""
        measured = _runbook_item({"hit_rate": 1.0, "faithfulness": 0.95})
        failed = _runbook_item({})
        failed["metadata"] = {"failed": True, "error": "HTTP 500"}

        report = self.analyzer.analyze([measured, failed])

        assert report.failure_summary == {"generation_error": 1}
        assert report.diagnostic_coverage == {
            "retrieval": {"eligible_items": 1, "items_without_usable_scores": 0},
            "generation": {"eligible_items": 1, "items_without_usable_scores": 0},
        }
        assert report.recommendations[0].startswith("[GENERATION] (1 failures) Check")
        assert not any("limited" in advice for advice in report.recommendations)

    def test_retrieval_failure_blamed(self) -> None:
        """Items with empty retrieval should blame retrieval."""
        results = [
            {
                "question": "What is AI?",
                "answer": "",  # No answer because no context
                "contexts": [],  # Empty retrieval
                "metrics": {},
                "metadata": {},
            }
        ]
        report = self.analyzer.analyze(results)
        assert report.blame_summary.get("retrieval", 0) == 1
        assert report.overall_health == 0.0

    def test_generation_failure_blamed(self) -> None:
        """Items with low faithfulness should blame generation."""
        results = [
            {
                "question": "What is AI?",
                "answer": "Some answer that is wrong.",
                "contexts": ["Good context."],
                "metrics": {
                    "context_precision": 0.9,
                    "faithfulness": 0.2,  # Very low
                },
                "metadata": {},
            }
        ]
        report = self.analyzer.analyze(results)
        assert report.blame_summary.get("generation", 0) == 1

    def test_mixed_results(self) -> None:
        """Mixed results should produce correct blame distribution."""
        results = [
            # Healthy item
            {
                "question": "Good question?",
                "answer": "Good answer.",
                "contexts": ["Context 1", "Context 2"],
                "metrics": {
                    "context_precision": 0.9,
                    "faithfulness": 0.9,
                },
                "metadata": {},
            },
            # Retrieval failure
            {
                "question": "Bad retrieval?",
                "answer": "",
                "contexts": [],
                "metrics": {},
                "metadata": {},
            },
            # Generation failure
            {
                "question": "Bad generation?",
                "answer": "Wrong answer.",
                "contexts": ["Good context."],
                "metrics": {
                    "context_precision": 0.9,
                    "faithfulness": 0.1,  # Very low
                },
                "metadata": {},
            },
        ]
        report = self.analyzer.analyze(results)
        assert report.total_items == 3
        assert report.blame_summary.get("retrieval", 0) == 1
        assert report.blame_summary.get("generation", 0) == 1
        assert report.overall_health == 1 / 3  # Only 1 healthy out of 3

    def test_recommendations_generated(self) -> None:
        """Report should include recommendations when failures exist."""
        results = [
            {
                "question": "What is AI?",
                "answer": "",
                "contexts": [],
                "metrics": {},
                "metadata": {},
            }
        ]
        report = self.analyzer.analyze(results)
        assert len(report.recommendations) > 0
        # Should contain retrieval-specific recommendation
        assert any(
            "retrieval" in r.lower() or "RETRIEVAL" in r for r in report.recommendations
        )

    def test_no_recommendations_when_healthy(self) -> None:
        """Healthy report should have generic recommendation."""
        results = [
            {
                "question": "Explain Python programming",
                "answer": "Python is a popular programming language for many applications.",
                "contexts": [
                    "Python is a high-level programming language.",
                    "Python is used for web development and data science.",
                ],
                "metrics": {"context_precision": 0.9, "faithfulness": 0.9},
                "metadata": {},
            }
        ]
        report = self.analyzer.analyze(results)
        assert len(report.recommendations) == 1
        assert "healthy" in report.recommendations[0].lower()

    @pytest.mark.parametrize(
        "metadata",
        [
            pytest.param({}, id="no-trace"),
            pytest.param({"actual_tool_calls": []}, id="empty-tool-list"),
            pytest.param(
                {
                    "expected_tool_calls": [{"name": "calculate"}],
                    "actual_tool_calls": [{"name": "calculate"}],
                },
                id="matching-tool-call",
            ),
        ],
    )
    def test_warns_when_generation_metrics_are_missing(
        self, metadata: dict[str, object]
    ) -> None:
        """Exact match alone cannot diagnose generation, even with a tool trace (#565)."""
        item: dict[str, object] = {
            "question": "What is 2 + 2?",
            "answer": "5",
            "ground_truth": "4",
            "contexts": ["2 + 2 = 4"],
            "metrics": {"context_precision": 1.0, "exact_match": 0.0},
            "metadata": metadata,
        }

        report = self.analyzer.analyze([item])

        assert report.overall_health == 1.0
        assert report.blame_summary == {}
        recommendations = " ".join(report.recommendations).lower().replace("_", " ")
        assert "generation diagnosis was limited" in recommendations
        assert "system appears healthy" not in recommendations
        assert "answer relevancy" in recommendations
        assert "faithfulness" in recommendations
        # Context precision was enough to check retrieval.
        assert "context recall" not in recommendations

    def test_warns_when_retrieval_metrics_are_missing(self) -> None:
        """A retrieved passage alone cannot establish retrieval quality (issue #565)."""
        item = _runbook_item({"faithfulness": 0.95, "answer_relevancy": 0.90})

        report = self.analyzer.analyze([item])

        assert report.overall_health == 1.0
        assert report.blame_summary == {}
        recommendations = " ".join(report.recommendations).lower().replace("_", " ")
        assert "system appears healthy" not in recommendations
        assert "retrieval" in recommendations
        assert "context precision" in recommendations
        assert "context recall" in recommendations

    @pytest.mark.parametrize("limit", [1, 2, 5])
    def test_missing_retrieval_warning_follows_generation_advice(
        self, limit: int
    ) -> None:
        """Keep the first generation recommendation when retrieval is unmeasured."""
        analyzer = DiagnosisAnalyzer(max_recommendations=limit)
        metrics = {"faithfulness": 0.1}
        item = _runbook_item(metrics)
        item["answer"] = "Pasting a link to the trace is enough."
        measured = {**item, "metrics": {**metrics, "context_precision": 1.0}}
        usual_advice = analyzer.analyze([measured]).recommendations

        report = analyzer.analyze([item])

        assert report.overall_health == 0.0
        assert report.blame_summary == {"generation": 1}
        assert report.failure_summary == {"hallucination": 1}
        recommendations = report.recommendations
        assert 1 <= len(recommendations) <= limit
        assert usual_advice[0].startswith("[GENERATION]")
        assert recommendations[0] == usual_advice[0]

        if limit > 1:
            assert len(recommendations) >= 2
            warning = recommendations[1].lower()
            assert "retrieval" in warning
            assert "limited" in warning

    @pytest.mark.parametrize("timeout_first", _QUESTION_ORDERS)
    def test_both_failing_components_get_advice_before_coverage_warning(
        self, timeout_first: bool
    ) -> None:
        """Give each failing component one slot regardless of question order."""
        items = _mixed_failure_items(timeout_first, {"faithfulness": 0.1})

        report = DiagnosisAnalyzer(max_recommendations=2).analyze(items)

        assert report.overall_health == 0.0
        assert report.blame_summary == {"retrieval": 1, "generation": 1}
        assert report.failure_summary == {"retrieval_error": 1, "hallucination": 1}
        assert len(report.recommendations) == 2
        assert report.recommendations[0].startswith("[RETRIEVAL]")
        assert report.recommendations[1].startswith("[GENERATION]")

    @pytest.mark.parametrize("timeout_first", _QUESTION_ORDERS)
    def test_complete_coverage_preserves_advice_when_limit_increases(
        self, timeout_first: bool
    ) -> None:
        """A larger limit should reveal more advice without reordering earlier tips."""
        items = _mixed_failure_items(
            timeout_first, {"faithfulness": 0.1, "context_precision": 1.0}
        )

        small = DiagnosisAnalyzer(max_recommendations=2).analyze(items)
        large = DiagnosisAnalyzer(max_recommendations=5).analyze(items)

        for report in (small, large):
            assert report.overall_health == 0.0
            assert report.blame_summary == {"retrieval": 1, "generation": 1}
            assert report.diagnostic_coverage == {
                "retrieval": {"eligible_items": 1, "items_without_usable_scores": 0},
                "generation": {"eligible_items": 2, "items_without_usable_scores": 0},
            }
            assert all(
                rec.startswith(("[RETRIEVAL]", "[GENERATION]"))
                for rec in report.recommendations
            )

        assert len(small.recommendations) == 2
        assert len(large.recommendations) == 5
        assert small.recommendations == large.recommendations[:2]

    @pytest.mark.parametrize(
        ("metric", "score", "missing_component"),
        [
            ("hit_rate", 1.0, "generation"),
            ("mrr", 1.0, "generation"),
            ("recall_at_k", 1.0, "generation"),
            ("precision_at_k", 1.0, "generation"),
            ("ndcg", 1.0, "generation"),
            ("hallucination", 0.0, "retrieval"),
        ],
    )
    def test_warns_only_for_the_unmeasured_component(
        self, metric: str, score: float, missing_component: str
    ) -> None:
        """A single ranking or hallucination score covers its own component (#565)."""
        item = _runbook_item({metric: score})

        report = self.analyzer.analyze([item])

        assert report.overall_health == 1.0
        assert report.blame_summary == {}
        recommendations = " ".join(report.recommendations).lower()
        assert "system appears healthy" not in recommendations
        warned_components = {
            component
            for component in ("retrieval", "generation")
            if component in recommendations
        }
        assert warned_components == {missing_component}

    @pytest.mark.parametrize(
        "metrics",
        [
            pytest.param({}, id="no-metrics"),
            pytest.param({"latency": 250.0}, id="latency-only"),
            pytest.param(
                {"mrr": float("nan"), "hallucination": float("inf")},
                id="non-finite-scores",
            ),
        ],
    )
    def test_warns_when_neither_component_has_usable_metrics(
        self, metrics: dict[str, float]
    ) -> None:
        """Each warning should name the metrics that would enable its check (#565)."""
        item = _runbook_item(metrics)

        report = self.analyzer.analyze([item])

        assert report.overall_health == 1.0
        assert report.blame_summary == {}
        recommendations = [
            rec.lower().replace("_", " ") for rec in report.recommendations
        ]
        assert "system appears healthy" not in " ".join(recommendations)

        expected_metrics = {
            "retrieval": (
                "context precision",
                "context recall",
                "hit rate",
                "mrr",
                "recall at k",
                "precision at k",
                "ndcg",
            ),
            "generation": ("answer relevancy", "faithfulness", "hallucination"),
        }
        for component, names in expected_metrics.items():
            prefix = f"{component} diagnosis was limited"
            warning = next((rec for rec in recommendations if prefix in rec), "")
            assert warning, report.recommendations
            for name in names:
                assert name in warning

    def test_counts_rag_items_missing_generation_metrics(self) -> None:
        """Report how many items lacked generation checks in a mixed run (#565)."""
        report = self.analyzer.analyze(_mixed_rag_items())

        assert report.total_items == 3
        assert report.overall_health == 1.0
        assert report.blame_summary == {}
        recommendations = " ".join(report.recommendations).lower().replace("_", " ")
        assert "1 of 3" in recommendations
        assert "generation" in recommendations
        assert "answer relevancy" in recommendations
        assert "faithfulness" in recommendations
        assert "retrieval" not in recommendations
        assert "system appears healthy" not in recommendations

    def test_retrieval_coverage_excludes_empty_and_failed_retrievals(self) -> None:
        """Only results with retrieved passages need retrieval quality scores (#565)."""
        measured = _runbook_item({"hit_rate": 1.0, "answer_relevancy": 0.95})
        missing_score = _runbook_item({"answer_relevancy": 0.95})
        empty = _runbook_item({"answer_relevancy": 0.95})
        empty["contexts"] = []
        # On timeout the saved passage comes from the dataset as a fallback.
        timeout = _runbook_item({"answer_relevancy": 0.95})
        timeout["metadata"] = {"retrieval_error": "TimeoutError: timed out"}

        report = self.analyzer.analyze([measured, missing_score, empty, timeout])

        assert report.total_items == 4
        assert report.overall_health == 0.5
        assert report.failure_summary == {"empty_retrieval": 1, "retrieval_error": 1}
        assert report.diagnostic_coverage == {
            "retrieval": {"eligible_items": 2, "items_without_usable_scores": 1},
            "generation": {"eligible_items": 4, "items_without_usable_scores": 0},
        }
        assert any(
            "retrieval" in rec.lower() and "1 of 2 items" in rec
            for rec in report.recommendations
        ), report.recommendations
        assert not any(
            "generation" in rec.lower() and "limited" in rec.lower()
            for rec in report.recommendations
        )

    def test_reusing_analyzer_does_not_carry_over_missing_metrics(self) -> None:
        """A fully scored run should be unaffected by missing metrics in a prior run."""
        complete_metrics = {
            "context_precision": 0.90,
            "context_recall": 0.85,
            "faithfulness": 0.95,
            "answer_relevancy": 0.90,
        }
        expected = DiagnosisAnalyzer().analyze([_runbook_item(complete_metrics.copy())])

        first = self.analyzer.analyze(_mixed_rag_items())
        second = self.analyzer.analyze([_runbook_item(complete_metrics)])

        assert (
            first.diagnostic_coverage["generation"]["items_without_usable_scores"] == 1
        )
        assert (
            second.diagnostic_coverage["generation"]["items_without_usable_scores"] == 0
        )
        assert second == expected

    def test_excludes_agent_trajectory_from_generation_metric_counts(self) -> None:
        """The agent counts toward report size but is evaluated by its tool calls."""
        lookup = {"name": "lookup_order", "arguments": {"order_id": "A100"}}
        refund = {"name": "refund", "arguments": {"order_id": "A100", "amount": 40.0}}
        agent: dict[str, object] = {
            "question": "My order A100 arrived broken.",
            "answer": "Order A100 has been refunded.",
            "contexts": [],
            "metrics": {},
            "metadata": {
                "pipeline": "agent",
                "expected_tool_calls": [lookup, refund],
                "trajectory": [{"tool_call": lookup}, {"tool_call": refund}],
                "stop_reason": "answer",
            },
        }
        results = _mixed_rag_items()
        results.append(agent)

        report = self.analyzer.analyze(results)

        assert report.total_items == 4
        assert report.overall_health == 1.0
        assert report.blame_summary == {}
        assert report.diagnostic_coverage == {
            "retrieval": {"eligible_items": 3, "items_without_usable_scores": 0},
            "generation": {"eligible_items": 3, "items_without_usable_scores": 1},
        }
        assert any(
            "generation" in rec.lower() and "1 of 3" in rec
            for rec in report.recommendations
        ), report.recommendations

    def test_max_recommendations_limit(self) -> None:
        """Recommendations should respect max_recommendations limit."""
        analyzer = DiagnosisAnalyzer(max_recommendations=2)
        results = [
            {
                "question": "What is AI?",
                "answer": "",
                "contexts": [],
                "metrics": {},
                "metadata": {},
            }
        ]
        report = analyzer.analyze(results)
        assert len(report.recommendations) <= 2

    def test_custom_blame_threshold(self) -> None:
        """Custom threshold should filter low-confidence failures."""
        # With high threshold, borderline failures should be excluded
        high_threshold_analyzer = DiagnosisAnalyzer(blame_threshold=0.95)
        results = [
            {
                "question": "Question?",
                "answer": "Answer.",
                "contexts": ["Context."],
                "metrics": {
                    "context_precision": 0.35,  # Just above LOW_CONTEXT_PRECISION (0.3)
                    "faithfulness": 0.9,
                },
                "metadata": {},
            }
        ]
        report = high_threshold_analyzer.analyze(results)
        # With 0.95 threshold, the 0.8 confidence failure should be excluded
        assert len(report.failures) == 0

    def test_to_dict_is_json_serializable(self) -> None:
        """Report.to_dict() should produce JSON-serializable output."""
        import json

        results = [
            {
                "question": "Test?",
                "answer": "Answer.",
                "contexts": ["Context"],
                "metrics": {"context_precision": 0.9, "faithfulness": 0.9},
                "metadata": {},
            },
            {
                "question": "Bad?",
                "answer": "",
                "contexts": [],
                "metrics": {},
                "metadata": {},
            },
        ]
        report = self.analyzer.analyze(results)
        d = report.to_dict()
        # Should not raise
        json.dumps(d)

    def test_extract_scores_from_pipeline_format(self) -> None:
        """Should handle Pipeline-style evaluation result dicts."""
        results = [
            {
                "question": "What is Python?",
                "answer": "Python is a popular programming language used for many applications.",
                "contexts": [
                    "Python is a high-level programming language.",
                    "Python was created by Guido van Rossum.",
                ],
                "metrics": {
                    "context_precision": 0.85,
                    "context_recall": 0.7,
                    "mrr": 0.9,
                    "faithfulness": 0.95,
                    "answer_relevancy": 0.88,
                },
                "metadata": {
                    "latency_ms": 150.0,
                    "prompt_tokens": 100,
                    "completion_tokens": 50,
                },
            }
        ]
        report = self.analyzer.analyze(results)
        assert report.total_items == 1
        # Should be healthy
        assert report.overall_health == 1.0


def test_failures_in_ranking_metrics_and_hallucination_are_not_healthy() -> None:
    """A run without context precision or faithfulness can still fail."""
    item = {
        "question": "q",
        "answer": "a long enough answer",
        "contexts": ["some context"],
        "metrics": {
            "hallucination": 1.0,
            "hit_rate": 0.0,
            "mrr": 0.0,
            "recall_at_k": 0.0,
        },
    }
    report = DiagnosisAnalyzer().analyze([item])
    assert report.overall_health == 0.0
    assert report.blame_summary == {"retrieval": 1, "generation": 1}
    recommendations = " ".join(report.recommendations).lower()
    assert "system appears healthy" not in recommendations
    # Both components were measured, even though both failed.
    assert "retrieval diagnosis was limited" not in recommendations
    assert "generation diagnosis was limited" not in recommendations


_WEAK_FAILURE = {
    "question": "q",
    "answer": "a",
    "contexts": ["unrelated weather report"],
    "metrics": {
        "context_precision": 0.1,
        "context_recall": 0.9,
        "faithfulness": 0.9,
    },
}
_UNCHECKED_AGENT_ITEM = {
    "question": "q",
    "answer": "short",
    "contexts": [],
    "metrics": {},
    "metadata": {"actual_tool_calls": []},
}


def test_failures_below_the_threshold_are_not_called_healthy() -> None:
    """A hidden failure still lowers the health score, so say so (#606)."""
    report = DiagnosisAnalyzer(blame_threshold=0.9).analyze([_WEAK_FAILURE])

    assert report.overall_health == 0.0
    assert report.blame_summary == {}
    (advice,) = report.recommendations
    assert "1 of 1 items" in advice
    assert "below the blame threshold of 0.9" in advice


def test_unchecked_agent_items_are_not_called_healthy() -> None:
    """Nothing could be compared, which is neither a pass nor a failure (#606)."""
    report = DiagnosisAnalyzer().analyze([_UNCHECKED_AGENT_ITEM])

    assert report.overall_health == 0.0
    assert report.blame_summary == {}
    (advice,) = report.recommendations
    assert "1 of 1 items could not be checked" in advice
    assert "expected_tool_calls" in advice


def test_uncounted_items_are_explained_after_advice_for_real_failures() -> None:
    timeout = {**_runbook_item({"faithfulness": 0.95})}
    timeout["metadata"] = {"retrieval_error": "TimeoutError"}
    items = [timeout, _WEAK_FAILURE, _UNCHECKED_AGENT_ITEM]

    report = DiagnosisAnalyzer(blame_threshold=0.9).analyze(items)

    assert report.failure_summary == {"retrieval_error": 1}
    first, *rest = report.recommendations
    assert first.startswith("[RETRIEVAL]")
    assert "1 of 3 items" in rest[0] and "blame threshold" in rest[0]
    assert "1 of 3 items could not be checked" in rest[1]


def test_healthy_items_keep_the_healthy_message() -> None:
    item = _runbook_item({"hit_rate": 1.0, "faithfulness": 0.95})

    report = DiagnosisAnalyzer(blame_threshold=0.9).analyze([item])

    assert report.overall_health == 1.0
    assert report.recommendations == [
        "No significant failures detected. System appears healthy."
    ]
