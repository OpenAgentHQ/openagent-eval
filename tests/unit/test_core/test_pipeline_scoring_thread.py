"""Scoring runs in one worker thread, off the event loop (#460)."""

from __future__ import annotations

import asyncio
import contextlib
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
from openagent_eval.core.engine import Engine
from openagent_eval.core.executor import Executor
from openagent_eval.core.pipeline import Pipeline
from openagent_eval.exceptions import MetricExecutionError
from openagent_eval.metrics.base import BaseMetric, MetricResult
from openagent_eval.metrics.generation.llm_judge import (
    RELEVANCY_CRITERIA,
    LLMJudgeMetric,
)
from openagent_eval.providers.base.agent import Agent
from openagent_eval.providers.llm.mock import MockLLMProvider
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
    prompts: list[str] = []

    class JudgeLLM(MockLLMProvider):
        name = "judge-llm"

        async def generate(self, prompt: str, **kwargs: Any) -> str:
            prompts.append(prompt)
            await asyncio.sleep(0)
            return '{"score": 0.8, "reason": "relevant"}'

    judge = LLMJudgeMetric(provider=JudgeLLM(), criteria=RELEVANCY_CRITERIA)
    pipeline = Pipeline(
        _config(), llm=TimedLLM(), metrics=[("judge", judge)], executor=Executor()
    )

    result = await pipeline.execute(_items(2))

    assert [r.metadata["metric_errors"] for r in result.results] == [{}, {}]
    assert [r.metrics for r in result.results] == [{"judge": 0.8}] * 2
    # Either answer can finish generating first.
    assert sorted(prompts) == sorted(
        RELEVANCY_CRITERIA.scoring_prompt.format(
            premise=question, hypothesis=f"answer {question}"
        )
        for question in ("q0", "q1")
    )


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


class ScoringLog:
    """What a pipeline's metrics did, across every run."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.threads: list[threading.Thread] = []
        self.active = 0
        self.max_active = 0
        self.started = threading.Event()
        self.release = threading.Event()
        self._lock = threading.Lock()

    def join_threads(self) -> None:
        for thread in self.threads:
            thread.join(HANG_SECONDS)
            assert not thread.is_alive()


class LoggedMetric(BaseMetric):
    """Scores ``q3`` as 0.3 after waiting for the log's ``release``."""

    description = "Logs each call"

    def __init__(self, name: str, log: ScoringLog) -> None:
        self.name = name
        self.log = log

    def evaluate(self, **kwargs: Any) -> MetricResult:
        log = self.log
        with log._lock:
            log.active += 1
            log.max_active = max(log.max_active, log.active)
            log.calls.append((self.name, kwargs["question"]))
            log.threads.append(threading.current_thread())
        log.started.set()
        log.release.wait(HANG_SECONDS)
        time.sleep(0.005)
        with log._lock:
            log.active -= 1
        return MetricResult(score=_score(kwargs["question"]))


def _score(question: str) -> float:
    return int(question.removeprefix("q")) / 10


def _logged_metrics(log: ScoringLog) -> list[tuple[str, BaseMetric]]:
    return [(name, LoggedMetric(name, log)) for name in ("first", "second")]


class SlowTaskAgent(Agent):
    """Answers at once, except that ``q1`` takes longer than the timeout."""

    name = "slow-task-agent"
    description = "Hangs on q1"

    async def step(self, task: AgentTask, trajectory: Sequence[AgentStep]) -> AgentStep:
        await asyncio.sleep(HANG_SECONDS if task.question == "q1" else 0)
        return AgentStep(answer="done")


def _hanging_pipeline(kind: str, log: ScoringLog, timeout: float) -> Pipeline:
    """A pipeline that scores ``q0`` while ``q1`` hangs in its model call."""
    config = _config(timeout=timeout)
    executor = Executor(max_workers=2)
    metrics = _logged_metrics(log)
    if kind == "agent":
        return AgentPipeline(
            config, agent=SlowTaskAgent(), metrics=metrics, executor=executor
        )
    llm = TimedLLM({"q0": 0.0, "q1": HANG_SECONDS})
    return Pipeline(config, llm=llm, metrics=metrics, executor=executor)


@pytest.mark.parametrize("kind", ["rag", "agent"])
async def test_remaining_metrics_do_not_start_after_a_timeout(kind: str) -> None:
    log = ScoringLog()
    pipeline = _hanging_pipeline(kind, log, timeout=0.3)

    try:
        with pytest.raises(MetricExecutionError, match="timed out"):
            await pipeline.execute(_items(2))
    finally:
        log.release.set()

    log.join_threads()
    assert log.calls == [("first", "q0")]


@pytest.mark.parametrize("count", [1, 2], ids=["sequential", "parallel"])
@pytest.mark.parametrize("kind", ["rag", "agent"])
async def test_remaining_metrics_do_not_start_after_a_cancel(
    kind: str, count: int
) -> None:
    log = ScoringLog()
    pipeline = _hanging_pipeline(kind, log, timeout=60.0)

    run = asyncio.create_task(pipeline.execute(_items(count)))
    try:
        assert await asyncio.to_thread(log.started.wait, HANG_SECONDS)
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run
    finally:
        log.release.set()

    log.join_threads()
    assert log.calls == [("first", "q0")]


@pytest.mark.parametrize("ended_by", ["timeout", "cancel"])
async def test_scoring_stops_before_other_items_finish_cleaning_up(
    ended_by: str,
) -> None:
    log = ScoringLog()

    class SlowCleanupLLM(TimedLLM):
        async def generate_with_usage(self, prompt: str, **kwargs: Any) -> Any:
            try:
                return await super().generate_with_usage(prompt, **kwargs)
            except asyncio.CancelledError:
                if "q2" in prompt:
                    await self._clean_up()
                raise

        async def _clean_up(self) -> None:
            # The metric in progress ends while this is cleaning up. After a
            # timeout, q2 is cancelled again and still finishes its cleanup.
            asyncio.get_running_loop().call_later(0.1, log.release.set)
            end = time.perf_counter() + 0.4
            while (left := end - time.perf_counter()) > 0:
                with contextlib.suppress(asyncio.CancelledError):
                    await asyncio.sleep(left)

    pipeline = Pipeline(
        _config(timeout=0.3 if ended_by == "timeout" else 60.0),
        llm=SlowCleanupLLM({"q0": 0.0, "q1": HANG_SECONDS, "q2": HANG_SECONDS}),
        metrics=_logged_metrics(log),
        executor=Executor(max_workers=3),
    )

    run = asyncio.create_task(pipeline.execute(_items(3)))
    try:
        assert await asyncio.to_thread(log.started.wait, HANG_SECONDS)
        if ended_by == "cancel":
            run.cancel()
        with pytest.raises((asyncio.CancelledError, MetricExecutionError)):
            await run
    finally:
        log.release.set()

    log.join_threads()
    assert log.calls == [("first", "q0")]


@pytest.mark.parametrize("overlapping", [False, True])
async def test_run_on_the_same_engine_as_a_cancelled_one(overlapping: bool) -> None:
    log = ScoringLog()
    engine = Engine(
        _config(), llm=TimedLLM({"q0": 0.0, "q3": 0.0}), metrics=_logged_metrics(log)
    )

    cancelled = asyncio.create_task(engine.run([{"question": "q0"}]))
    try:
        assert await asyncio.to_thread(log.started.wait, HANG_SECONDS)
        if not overlapping:
            cancelled.cancel()
        second = asyncio.create_task(engine.run([{"question": "q3"}]))
        # Long enough for the second run to be waiting to score.
        await asyncio.sleep(0.2)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        assert log.calls == [("first", "q0")]
    finally:
        log.release.set()
    report = await asyncio.wait_for(second, HANG_SECONDS)

    assert log.max_active == 1
    assert log.calls == [("first", "q0"), ("first", "q3"), ("second", "q3")]
    assert [r.metrics for r in report.result.results] == [{"first": 0.3, "second": 0.3}]


async def test_overlapping_runs_score_one_metric_at_a_time() -> None:
    log = ScoringLog()
    log.release.set()
    pipeline = Pipeline(
        _config(),
        llm=TimedLLM({f"q{i}": 0.0 for i in range(8)}),
        metrics=_logged_metrics(log),
        executor=Executor(max_workers=4),
    )
    items = _items(8)

    results = await asyncio.gather(
        pipeline.execute(items[:4]), pipeline.execute(items[4:])
    )

    assert log.max_active == 1
    assert len(log.calls) == 16
    for result, expected in zip(results, (items[:4], items[4:]), strict=True):
        assert result.errors == []
        assert [r.metrics for r in result.results] == [
            dict.fromkeys(("first", "second"), _score(item["question"]))
            for item in expected
        ]


async def test_raising_metric_does_not_block_other_runs() -> None:
    pipeline = Pipeline(
        _config(),
        llm=TimedLLM({"q0": 0.0, "q1": 0.0}),
        metrics=[("raising", RaisingMetric())],
        executor=Executor(),
    )

    async with asyncio.timeout(HANG_SECONDS):
        results = await asyncio.gather(
            pipeline.execute(_items(2)), pipeline.execute(_items(2))
        )
        results.append(await pipeline.execute(_items(1)))

    assert [r.summary["metric_errors"] for r in results] == [
        {"raising": 2},
        {"raising": 2},
        {"raising": 1},
    ]
