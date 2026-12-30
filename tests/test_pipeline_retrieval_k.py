"""Regression test for passing retriever cutoff k to retrieval metrics (#714)."""

from __future__ import annotations

import math

import pytest

from openagent_eval.config.schema import EvalConfig
from openagent_eval.core.pipeline import Pipeline


def test_run_metrics_uses_retriever_cutoff_k_for_short_results():
    config = EvalConfig(
        dataset={"path": "data.json"},
        llm={"provider": "mock", "model": "mock"},
        retriever={"provider": "bm25", "settings": {"documents_path": "docs.json", "k": 5}},
        metrics={"retrieval": ["precision_at_k", "ndcg"]},
        cache=False,
        parallel=False,
    )
    pipeline = Pipeline(config)
    pipeline._k = 5
    scores, errors, _, _ = pipeline._run_metrics(
        item={
            "question": "evidence",
            "ground_truth_contexts": ["evidence", "second"],
        },
        answer="answer",
        contexts=["evidence"],
        latency_ms=1.0,
        token_usage=None,
    )
    assert errors == {}
    assert scores["precision_at_k"] == pytest.approx(0.2)
    expected_ndcg = 1.0 / (1.0 + 1.0 / math.log2(3))
    assert scores["ndcg"] == pytest.approx(expected_ndcg)


def test_run_metrics_uses_k_1_when_configured():
    config = EvalConfig(
        dataset={"path": "data.json"},
        llm={"provider": "mock", "model": "mock"},
        retriever={"provider": "bm25", "settings": {"documents_path": "docs.json", "k": 1}},
        metrics={"retrieval": ["precision_at_k", "ndcg"]},
        cache=False,
        parallel=False,
    )
    pipeline = Pipeline(config)
    pipeline._k = 1
    scores, errors, _, _ = pipeline._run_metrics(
        item={
            "question": "evidence",
            "ground_truth_contexts": ["evidence", "second"],
        },
        answer="answer",
        contexts=["evidence"],
        latency_ms=1.0,
        token_usage=None,
    )
    assert errors == {}
    assert scores["precision_at_k"] == pytest.approx(1.0)
    assert scores["ndcg"] == pytest.approx(1.0)
