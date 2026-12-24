"""Tests for metric direction: which scores count as better when lower."""

from __future__ import annotations

from typing import Any

import pytest

from openagent_eval.config.models import Config, DatasetConfig, LLMConfig
from openagent_eval.core.engine import Engine
from openagent_eval.metrics import METRIC_REGISTRY
from openagent_eval.metrics.base import BaseMetric, MetricResult
from openagent_eval.utils.metric_direction import (
    average_quality,
    lower_is_better_metrics,
    quality,
)


class _ErrorRate(BaseMetric):
    name = "error_rate"
    description = "Lower is better"
    higher_is_better = False

    def evaluate(self, **kwargs: Any) -> MetricResult:
        return MetricResult(score=0.1)


def test_only_hallucination_is_lower_is_better_among_built_ins() -> None:
    lower = [n for n, m in METRIC_REGISTRY.items() if not m.higher_is_better]

    assert lower == ["hallucination"]


def test_quality_flips_only_lower_is_better_scores() -> None:
    assert quality("hallucination", 0.25, {"hallucination"}) == 0.75
    assert quality("f1_score", 0.25, {"hallucination"}) == 0.25
    scores = {"hallucination": 0.0, "f1_score": 0.5}
    assert average_quality(scores, {"hallucination"}) == 0.75
    assert average_quality({}, set()) is None


def test_reports_without_a_recorded_direction_use_the_old_default() -> None:
    assert lower_is_better_metrics({}) == {"hallucination"}
    assert lower_is_better_metrics({"lower_is_better_metrics": []}) == set()


@pytest.mark.asyncio
async def test_engine_records_the_direction_in_the_summary() -> None:
    config = Config(
        dataset=DatasetConfig(path="data.json"),
        llm=LLMConfig(provider="mock", model="mock-model"),
        retriever={"provider": "mock"},
    )
    engine = Engine(config, metrics=[("error_rate", _ErrorRate())])

    report = await engine.run([{"question": "Q?", "context": "C."}])

    assert report.summary["lower_is_better_metrics"] == ["error_rate"]
