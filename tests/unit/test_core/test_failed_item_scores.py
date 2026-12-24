"""A broken run must score as the worst result, whatever the metric's direction."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from openagent_eval.config.models import Config, DatasetConfig, LLMConfig
from openagent_eval.core.engine import Engine
from openagent_eval.metrics.base import BaseMetric, MetricResult
from openagent_eval.providers.base.agent import Agent
from openagent_eval.providers.llm.mock import MockLLMProvider
from openagent_eval.reports.base import (
    ExperimentComparison,
    MultiExperimentComparison,
)
from openagent_eval.reports.comparison import ComparisonReport
from openagent_eval.reports.markdown import MarkdownReport
from openagent_eval.utils.metric_direction import average_quality

if TYPE_CHECKING:
    from openagent_eval.core.engine import EvaluationReport

ITEMS = [{"question": "What is RAG?"}, {"question": "What is an LLM?"}]


class _ErrorRate(BaseMetric):
    name = "error_rate"
    description = "Lower is better"
    higher_is_better = False

    def evaluate(self, **kwargs: Any) -> MetricResult:
        return MetricResult(score=0.4)


class _Accuracy(BaseMetric):
    name = "accuracy"
    description = "Higher is better"

    def evaluate(self, **kwargs: Any) -> MetricResult:
        return MetricResult(score=0.6)


class _Latency(_Accuracy):
    name = "latency"


class _Skipped(_ErrorRate):
    name = "skipped"

    def evaluate(self, **kwargs: Any) -> MetricResult:
        return MetricResult(score=0.0, reason="n/a", metadata={"skipped": True})


class _BrokenErrorRate(_ErrorRate):
    def evaluate(self, **kwargs: Any) -> MetricResult:
        raise RuntimeError("judge down")


class _BrokenAccuracy(_Accuracy):
    def evaluate(self, **kwargs: Any) -> MetricResult:
        raise RuntimeError("judge down")


class _BrokenAgent(Agent):
    name = "broken"
    description = "Raises on the first step"

    async def step(self, task: Any, trajectory: Any) -> Any:
        raise RuntimeError("model down")


async def _run(
    *metrics: BaseMetric, agent: Agent | None = None, pipeline: str = "rag"
) -> EvaluationReport:
    config = Config(
        dataset=DatasetConfig(path="data.json"),
        llm=LLMConfig(provider="mock", model="mock-model"),
        retriever={"provider": "mock"},
        pipeline=pipeline,
    )
    engine = Engine(config, metrics=[(m.name, m) for m in metrics], agent=agent)
    try:
        return await engine.run([dict(item) for item in ITEMS])
    finally:
        engine.shutdown()


async def _llm_down(self: Any, *args: Any, **kwargs: Any) -> None:
    raise RuntimeError("llm down")


async def _broken_run(failure: str, monkeypatch: pytest.MonkeyPatch) -> Any:
    if failure == "metric":
        return await _run(_BrokenErrorRate(), _BrokenAccuracy())
    with monkeypatch.context() as patch:
        patch.setattr(MockLLMProvider, "generate_with_usage", _llm_down)
        return await _run(_ErrorRate(), _Accuracy())


@pytest.mark.parametrize("failure", ["llm", "metric"])
async def test_broken_run_gets_the_worst_scores(
    failure: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    summary = (await _broken_run(failure, monkeypatch)).summary
    scores = summary["metrics_summary"]

    assert scores == {"error_rate": 1.0, "accuracy": 0.0}
    assert average_quality(scores, summary["lower_is_better_metrics"]) == 0.0


@pytest.mark.parametrize("failure", ["llm", "metric"])
async def test_broken_run_loses_every_comparison(
    failure: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    working = await _run(_ErrorRate(), _Accuracy())
    broken = await _broken_run(failure, monkeypatch)
    results = [broken.result, working.result]

    text = ComparisonReport().generate(
        ExperimentComparison("broken", "working", *results)
    )
    ranked = ComparisonReport().rank(
        MultiExperimentComparison(names=["broken", "working"], results=results)
    )

    assert "Metrics improved:  2" in text
    assert ">> WINNER: working" in text
    assert [(r.name, r.overall) for r in ranked] == [
        ("working", pytest.approx(0.6)),
        ("broken", 0.0),
    ]


async def test_failed_items_still_leave_call_metrics_unscored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(MockLLMProvider, "generate_with_usage", _llm_down)

    report = await _run(_ErrorRate(), _Latency())

    assert report.summary["metrics_summary"] == {"error_rate": 1.0}
    assert report.summary["skipped_metrics"] == {"latency": 2}


async def test_skipped_metric_stays_unscored() -> None:
    report = await _run(_Skipped())

    assert report.summary["metrics_summary"] == {}
    assert report.summary["skipped_metrics"] == {"skipped": 2}


async def test_failed_agent_items_get_the_worst_scores() -> None:
    report = await _run(
        _ErrorRate(), _Accuracy(), agent=_BrokenAgent(), pipeline="agent"
    )

    assert report.summary["failed_evaluations"] == 2
    assert report.summary["metrics_summary"] == {"error_rate": 1.0, "accuracy": 0.0}


async def test_reports_say_what_a_failed_metric_counts_as() -> None:
    report = await _run(_BrokenErrorRate())

    assert (
        "Failed, counted as the worst score: error_rate (2 items)."
        in MarkdownReport().generate(report)
    )
