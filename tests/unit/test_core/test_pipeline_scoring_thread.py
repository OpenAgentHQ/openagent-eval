"""Scoring runs in one worker thread, off the event loop (#460)."""

from __future__ import annotations

import asyncio
import contextvars
import threading
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from openagent_eval.config.models import (
    Config,
    DatasetConfig,
    LLMConfig,
    MetricsConfig,
)
from openagent_eval.core.agent_pipeline import AgentPipeline
from openagent_eval.core.executor import Executor
from openagent_eval.core.pipeline import Pipeline
from openagent_eval.exceptions import MetricExecutionError
from openagent_eval.metrics.base import BaseMetric, MetricResult
from openagent_eval.metrics.generation.llm_judge import (
    RELEVANCY_CRITERIA,
    LLMJudgeMetric,
)
from openagent_eval.providers.base.agent import Agent
from openagent_eval.types.agent import AgentStep, AgentTask

if TYPE_CHECKING:
    from collections.abc import Sequence

GENERATION_SECONDS = 0.1
SCORING_SECONDS = 0.3
HANG_SECONDS = 5.0

_run_label: contextvars.ContextVar[str] = contextvars.ContextVar(
    "run_label", default="unset"
)


def _items(count: int) -> list[dict[str, Any]]:
    return [{"question": f"q{i}", "context": f"c{i}"} for i in range(count)]


def _config(*, parallel: bool = True, timeout: float = 60.0) -> Config:
    config = Config(
        dataset=DatasetConfig(path="unused.json"),
        llm=LLMConfig(provider="mock", model="mock-model"),
        metrics=MetricsConfig(),
        parallel=parallel,
    )
    # Copying skips validation: configs need at least 1 second, which is slow here.
    return config.model_copy(update={"timeout": timeout})


class TimedLLM:
    """Sleeps for each question's delay and reports the latency it measured."""

    name = "timed"
    model_name = "timed-model"

    def __init__(self, delays: dict[str, float] | None = None) -> None:
        self.delays = delays or {}

    async def generate_with_usage(self, prompt: str, **kwargs: Any) -> Any:
        question = prompt.split("Question: ")[1].split("\n")[0]
        start = time.perf_counter()
        await asyncio.sleep(self.delays.get(question, GENERATION_SECONDS))
        latency_ms = (time.perf_counter() - start) * 1000.0
        return SimpleNamespace(
            content=f"answer {question}", usage=None, latency_ms=latency_ms
        )


class TimedAgent(Agent):
    """Answers after a delay; the pipeline measures the step's latency."""

    name = "timed-agent"
    description = "Answers after a delay"

    async def step(self, task: AgentTask, trajectory: Sequence[AgentStep]) -> AgentStep:
        await asyncio.sleep(GENERATION_SECONDS)
        return AgentStep(answer="done")


class BlockingMetric(BaseMetric):
    """Blocks its thread and records how it was run."""

    name = "blocking"
    description = "Blocks with time.sleep"

    def __init__(self, seconds: float = SCORING_SECONDS) -> None:
        self.seconds = seconds
        self.threads: list[int] = []
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def evaluate(self, **kwargs: Any) -> MetricResult:
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.threads.append(threading.get_ident())
        time.sleep(self.seconds)
        with self._lock:
            self.active -= 1
        return MetricResult(score=1.0)


class RaisingMetric(BaseMetric):
    name = "raising"
    description = "Always raises"

    def evaluate(self, **kwargs: Any) -> MetricResult:
        raise ValueError(f"cannot score {kwargs['question']}")


async def test_scoring_does_not_inflate_latency() -> None:
    pipeline = Pipeline(
        _config(),
        llm=TimedLLM(),
        metrics=[("blocking", BlockingMetric())],
        executor=Executor(max_workers=4),
    )

    result = await pipeline.execute(_items(4))

    latencies = [r.metadata["latency_ms"] for r in result.results]
    assert len(latencies) == 4
    assert max(latencies) < SCORING_SECONDS * 1000.0


async def test_scoring_does_not_inflate_agent_step_latency() -> None:
    pipeline = AgentPipeline(
        _config(),
        agent=TimedAgent(),
        metrics=[("blocking", BlockingMetric())],
        executor=Executor(max_workers=4),
    )

    result = await pipeline.execute(_items(4))

    assert result.errors == []
    latencies = [r.metadata["latency_ms"] for r in result.results]
    assert len(latencies) == 4
    assert max(latencies) < SCORING_SECONDS * 1000.0


async def test_scoring_and_waiting_for_it_do_not_count_toward_timeout() -> None:
    # q0 is being scored while q1 and q2 still generate. They then wait for
    # their turn for longer than the timeout.
    pipeline = Pipeline(
        _config(timeout=0.3),
        llm=TimedLLM({"q0": 0.01, "q1": 0.1, "q2": 0.1}),
        metrics=[("blocking", BlockingMetric(0.5))],
        executor=Executor(max_workers=3),
    )

    result = await pipeline.execute(_items(3))

    assert result.errors == []
    assert [r.metrics for r in result.results] == [{"blocking": 1.0}] * 3


@pytest.mark.parametrize("parallel", [True, False])
async def test_items_are_scored_one_at_a_time_on_one_thread(parallel: bool) -> None:
    metric = BlockingMetric(0.02)
    pipeline = Pipeline(
        _config(parallel=parallel),
        llm=TimedLLM({f"q{i}": 0.0 for i in range(6)}),
        metrics=[("blocking", metric)],
        executor=Executor(max_workers=6),
    )

    result = await pipeline.execute(_items(6))

    assert [r.question for r in result.results] == [f"q{i}" for i in range(6)]
    assert metric.max_active == 1
    assert len(metric.threads) == 6
    assert len(set(metric.threads)) == 1
    assert metric.threads[0] != threading.get_ident()


async def test_raising_metric_scores_zero_and_records_the_error() -> None:
    pipeline = Pipeline(
        _config(),
        llm=TimedLLM(),
        metrics=[("raising", RaisingMetric()), ("blocking", BlockingMetric(0.0))],
        executor=Executor(),
    )

    result = await pipeline.execute(_items(2))

    assert result.errors == []
    assert [r.metrics for r in result.results] == [
        {"raising": 0.0, "blocking": 1.0}
    ] * 2
    assert [r.metadata["metric_errors"] for r in result.results] == [
        {"raising": "cannot score q0"},
        {"raising": "cannot score q1"},
    ]
    assert result.summary["metric_errors"] == {"raising": 2}


async def test_metrics_see_the_callers_context_variables() -> None:
    seen: list[str] = []

    class ContextMetric(BaseMetric):
        name = "context"
        description = "Reads a context variable"

        def evaluate(self, **kwargs: Any) -> MetricResult:
            seen.append(_run_label.get())
            return MetricResult(score=1.0)

    token = _run_label.set("nightly")
    try:
        await Pipeline(
            _config(), llm=TimedLLM(), metrics=[("context", ContextMetric())]
        ).execute(_items(1))
    finally:
        _run_label.reset(token)

    assert seen == ["nightly"]


async def test_llm_judge_works_from_the_scoring_thread() -> None:
    class JudgeLLM:
        name = "judge-llm"

        async def generate(self, prompt: str, **kwargs: Any) -> str:
            await asyncio.sleep(0)
            return '{"score": 0.8, "reason": "relevant"}'

    class AnswerJudge(LLMJudgeMetric):
        def evaluate(self, **kwargs: Any) -> MetricResult:
            return super().evaluate(
                premise=kwargs["question"], hypothesis=kwargs["answer"]
            )

    judge = AnswerJudge(provider=JudgeLLM(), criteria=RELEVANCY_CRITERIA)
    pipeline = Pipeline(
        _config(), llm=TimedLLM(), metrics=[("judge", judge)], executor=Executor()
    )

    result = await pipeline.execute(_items(2))

    assert [r.metadata["metric_errors"] for r in result.results] == [{}, {}]
    assert [r.metrics for r in result.results] == [{"judge": 0.8}] * 2


async def test_abort_does_not_wait_for_scoring_and_drops_queued_items() -> None:
    release = threading.Event()
    scored: list[str] = []
    threads: list[threading.Thread] = []

    class StuckMetric(BaseMetric):
        name = "stuck"
        description = "Blocks until released"

        def evaluate(self, **kwargs: Any) -> MetricResult:
            scored.append(kwargs["question"])
            threads.append(threading.current_thread())
            release.wait(HANG_SECONDS)
            return MetricResult(score=1.0)

    # q0 is being scored and q1 is queued when q2 times out.
    pipeline = Pipeline(
        _config(timeout=0.3),
        llm=TimedLLM({"q0": 0.0, "q1": 0.05, "q2": HANG_SECONDS}),
        metrics=[("stuck", StuckMetric())],
        executor=Executor(max_workers=3),
    )
    start = time.perf_counter()
    try:
        with pytest.raises(MetricExecutionError, match="timed out"):
            await pipeline.execute(_items(3))
        elapsed = time.perf_counter() - start
    finally:
        release.set()

    assert elapsed < HANG_SECONDS / 2
    threads[0].join(HANG_SECONDS)
    assert not threads[0].is_alive()
    assert scored == ["q0"]
