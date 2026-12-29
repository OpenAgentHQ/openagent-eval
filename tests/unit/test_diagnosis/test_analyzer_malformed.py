"""DiagnosisAnalyzer falls back instead of crashing on malformed report items.

Saved reports are read back from JSON, so any field can hold the wrong type.
Each test feeds one malformed field and checks the fallback.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest

from openagent_eval.diagnosis.analyzer import DiagnosisAnalyzer


def _item(**fields: Any) -> dict[str, object]:
    item: dict[str, object] = {
        "question": "What is the capital of France?",
        "answer": "Paris.",
        "contexts": ["Paris is the capital of France."],
        "metrics": {"context_precision": 0.9, "faithfulness": 0.9},
        "metadata": {"latency_ms": 120.0},
    }
    item.update(fields)
    return item


def test_non_dict_metadata_is_passed_to_chunking_as_none() -> None:
    analyzer = DiagnosisAnalyzer()

    with patch.object(
        analyzer._chunking_analyzer, "analyze", return_value=[]
    ) as chunking:
        report = analyzer.analyze([_item(metadata="not a dict")])

    assert report.total_items == 1
    question, contexts, metadata = chunking.call_args.args
    assert question == "What is the capital of France?"
    assert contexts == ["Paris is the capital of France."]
    assert metadata is None


def test_non_dict_metrics_are_treated_as_empty() -> None:
    scores = DiagnosisAnalyzer()._extract_scores(_item(metrics=["faithfulness", 0.9]))

    assert scores.retrieval_scores == {}
    assert scores.generation_scores == {}

    report = DiagnosisAnalyzer().analyze([_item(metrics=["faithfulness", 0.9])])

    assert report.total_items == 1
    assert report.failure_summary == {}


def test_non_dict_metadata_gives_no_latency() -> None:
    scores = DiagnosisAnalyzer()._extract_scores(_item(metadata=[1, 2, 3]))

    assert scores.latency_ms is None


def test_non_numeric_scores_are_skipped() -> None:
    scores = DiagnosisAnalyzer()._extract_scores(
        _item(
            metrics={
                "context_precision": "high",
                "context_recall": None,
                "faithfulness": [0.5],
                "mrr": 1,
            }
        )
    )

    assert scores.retrieval_scores == {"mrr": 1.0}
    assert scores.generation_scores == {}


def test_numeric_string_scores_are_coerced() -> None:
    scores = DiagnosisAnalyzer()._extract_scores(
        _item(metrics={"answer_relevancy": "0.75"})
    )

    assert scores.generation_scores == {"answer_relevancy": 0.75}


def test_non_finite_scores_are_skipped() -> None:
    nan_item = _item(
        metrics={
            "context_precision": float("nan"),
            "faithfulness": "inf",
            "answer_relevancy": float("-inf"),
            "context_recall": 0.2,
        }
    )

    scores = DiagnosisAnalyzer()._extract_scores(nan_item)

    assert scores.retrieval_scores == {"context_recall": 0.2}
    assert scores.generation_scores == {}


@pytest.mark.parametrize("latency", ["slow", [120], True, float("nan")])
def test_non_numeric_latency_is_dropped(latency: object) -> None:
    scores = DiagnosisAnalyzer()._extract_scores(
        _item(metadata={"latency_ms": latency})
    )

    assert scores.latency_ms is None


def test_numeric_latency_is_kept() -> None:
    scores = DiagnosisAnalyzer()._extract_scores(_item(metadata={"latency_ms": 250}))

    assert scores.latency_ms == 250.0


def test_non_list_contexts_count_as_none() -> None:
    item = _item(contexts="Paris is the capital of France.")

    scores = DiagnosisAnalyzer()._extract_scores(item)

    assert scores.context_count == 0
    assert scores.context_lengths == []


def test_non_string_contexts_are_dropped() -> None:
    scores = DiagnosisAnalyzer()._extract_scores(
        _item(contexts=["kept", 42, None, {"text": "x"}])
    )

    assert scores.context_count == 1
    assert scores.context_lengths == [4]


def test_validated_contexts_are_empty_for_non_list() -> None:
    analyzer = DiagnosisAnalyzer()

    assert analyzer._extract_validated_contexts(_item(contexts={"a": "b"})) == []
    assert analyzer._extract_validated_contexts(_item(contexts=None)) == []


def test_non_list_contexts_skip_chunking_without_crashing() -> None:
    analyzer = DiagnosisAnalyzer()

    with patch.object(analyzer._chunking_analyzer, "analyze") as chunking:
        report = analyzer.analyze([_item(contexts=12345)])

    assert report.total_items == 1
    chunking.assert_not_called()


def test_unknown_blame_target_is_skipped_in_recommendations() -> None:
    analyzer = DiagnosisAnalyzer()

    recommendations = analyzer._build_recommendations(
        {"not_a_target": 5, "retrieval": 1}, {}, []
    )

    assert recommendations
    assert all(rec.startswith("[RETRIEVAL]") for rec in recommendations)
    assert not any("NOT_A_TARGET" in rec for rec in recommendations)
