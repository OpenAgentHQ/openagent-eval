"""``timeout`` applies to every item, not only in parallel runs (#460)."""

from __future__ import annotations

import asyncio
import contextlib
import time
import warnings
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
from openagent_eval.providers.base.agent import Agent
from openagent_eval.types.agent import AgentStep, AgentTask
from openagent_eval.types.tool_call import ToolCall

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

TIMEOUT = 0.1
ITEMS = [{"question": f"q{i}", "context": f"c{i}"} for i in range(3)]


async def _hang() -> None:
    await asyncio.sleep(3)


async def _provider_timeout() -> None:
    raise TimeoutError("provider gave up")


async def _hang_hiding_cancellation() -> None:
    try:
        await _hang()
    except asyncio.CancelledError:
        raise RuntimeError("connection closed") from None


async def _swallow_cancellation() -> None:
    with contextlib.suppress(asyncio.CancelledError):
        await _hang()


class StubLLM:
    name = "stub"
    model_name = "stub-model"

    def __init__(self, before: Callable[[], Awaitable[None]] | None = None) -> None:
        self.before = before
        self.calls = 0

    async def generate_with_usage(self, prompt: str, **kwargs: Any) -> Any:
        self.calls += 1
        if self.before is not None:
            await self.before()
        return SimpleNamespace(content="answer", usage=None, latency_ms=1.0)


class StubRetriever:
    def __init__(self, before: Callable[[], Awaitable[None]]) -> None:
        self.before = before

    async def retrieve(self, query: str, k: int = 5) -> list[Any]:
        await self.before()
        return []


class SlowMetric(BaseMetric):
    name = "slow"
    description = "Takes longer than the timeout"

    def evaluate(self, **kwargs: Any) -> MetricResult:
        time.sleep(TIMEOUT * 2)
        return MetricResult(score=1.0)


class ToolAgent(Agent):
    name = "tool-agent"
    description = "Calls one tool, then answers"

    async def step(self, task: AgentTask, trajectory: Sequence[AgentStep]) -> AgentStep:
        if trajectory:
            return AgentStep(answer="done")
        return AgentStep(tool_call=ToolCall(name="tool"))


def _config(*, parallel: bool) -> Config:
    config = Config(
        dataset=DatasetConfig(path="unused.json"),
        llm=LLMConfig(provider="mock", model="mock-model"),
        metrics=MetricsConfig(),
        parallel=parallel,
    )
    # Copying skips validation: configs need at least 1 second, which is slow here.
    return config.model_copy(update={"timeout": TIMEOUT})


def _assert_item_timeout(error: MetricExecutionError) -> None:
    assert error.message == f"Task timed out after {TIMEOUT}s"
    assert error.details == {"timeout": TIMEOUT}


@pytest.mark.parametrize(
    ("parallel", "count"),
    [(False, 3), (False, 1), (True, 1), (True, 3)],
)
async def test_slow_generation_aborts_the_run(parallel: bool, count: int) -> None:
    # The executor's own timeout is long, so only the pipeline's can fire.
    pipeline = Pipeline(
        _config(parallel=parallel), llm=StubLLM(_hang), executor=Executor(timeout=60)
    )

    with pytest.raises(MetricExecutionError) as exc_info:
        await asyncio.wait_for(pipeline.execute(ITEMS[:count]), timeout=2)

    _assert_item_timeout(exc_info.value)


async def test_sequential_abort_leaves_no_unawaited_coroutines() -> None:
    llm = StubLLM(_hang)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(MetricExecutionError):
            await Pipeline(_config(parallel=False), llm=llm).execute(ITEMS)

    assert llm.calls == 1
    assert [w for w in caught if "never awaited" in str(w.message)] == []


@pytest.mark.parametrize("before", [_hang, _hang_hiding_cancellation])
async def test_slow_retrieval_is_not_a_retrieval_failure(
    before: Callable[[], Awaitable[None]],
) -> None:
    llm = StubLLM()
    pipeline = Pipeline(
        _config(parallel=False), retriever=StubRetriever(before), llm=llm
    )

    with pytest.raises(MetricExecutionError) as exc_info:
        await pipeline.execute(ITEMS)

    _assert_item_timeout(exc_info.value)
    assert llm.calls == 0


async def test_generation_does_not_start_after_retrieval_timed_out() -> None:
    llm = StubLLM()
    retriever = StubRetriever(_swallow_cancellation)
    pipeline = Pipeline(_config(parallel=False), retriever=retriever, llm=llm)

    with pytest.raises(MetricExecutionError) as exc_info:
        await pipeline.execute(ITEMS)

    _assert_item_timeout(exc_info.value)
    assert llm.calls == 0


async def test_cancel_swallowed_by_a_retriever_still_cancels_the_run() -> None:
    llm = StubLLM()
    config = _config(parallel=False).model_copy(update={"timeout": 60.0})
    retriever = StubRetriever(_swallow_cancellation)
    run = asyncio.create_task(
        Pipeline(config, retriever=retriever, llm=llm).execute(ITEMS)
    )
    await asyncio.sleep(0.05)
    run.cancel()

    with pytest.raises(asyncio.CancelledError):
        await run

    assert llm.calls == 0


async def test_run_works_in_a_task_that_ignored_an_earlier_cancel() -> None:
    async def run() -> Any:
        await _swallow_cancellation()
        rag = Pipeline(_config(parallel=False), llm=StubLLM())
        agent = AgentPipeline(
            _config(parallel=False), agent=ToolAgent(), tools={"tool": lambda: "ok"}
        )
        return [await rag.execute(ITEMS), await agent.execute(ITEMS)]

    task = asyncio.create_task(run())
    await asyncio.sleep(0.01)
    task.cancel()

    assert [(len(r.results), r.errors) for r in await task] == [(3, []), (3, [])]


async def test_timeout_covers_retrieval_and_generation_together() -> None:
    async def most_of_the_timeout() -> None:
        await asyncio.sleep(TIMEOUT * 0.7)

    pipeline = Pipeline(
        _config(parallel=False),
        retriever=StubRetriever(most_of_the_timeout),
        llm=StubLLM(most_of_the_timeout),
    )

    with pytest.raises(MetricExecutionError, match="timed out"):
        await pipeline.execute(ITEMS[:1])


@pytest.mark.parametrize("parallel", [False, True])
async def test_provider_timeout_error_only_fails_the_item(parallel: bool) -> None:
    pipeline = Pipeline(
        _config(parallel=parallel), llm=StubLLM(_provider_timeout), executor=Executor()
    )

    result = await pipeline.execute(ITEMS)

    assert len(result.results) == len(ITEMS)
    assert [e["error_type"] for e in result.errors] == ["TimeoutError"] * len(ITEMS)


async def test_retriever_timeout_error_is_a_retrieval_failure() -> None:
    pipeline = Pipeline(
        _config(parallel=False),
        retriever=StubRetriever(_provider_timeout),
        llm=StubLLM(),
    )

    result = await pipeline.execute(ITEMS)

    assert result.errors == []
    assert result.results[0].contexts == ["c0"]
    assert (
        result.results[0].metadata["retrieval_error"]
        == "TimeoutError: provider gave up"
    )


async def test_slow_metric_does_not_time_out() -> None:
    pipeline = Pipeline(
        _config(parallel=False), llm=StubLLM(), metrics=[("slow", SlowMetric())]
    )

    result = await pipeline.execute(ITEMS[:2])

    assert result.errors == []
    assert [r.metrics for r in result.results] == [{"slow": 1.0}] * 2


@pytest.mark.parametrize("tool", [_hang, _hang_hiding_cancellation])
async def test_agent_timeout_covers_tools(
    tool: Callable[[], Awaitable[None]],
) -> None:
    pipeline = AgentPipeline(
        _config(parallel=False), agent=ToolAgent(), tools={"tool": tool}
    )

    with pytest.raises(MetricExecutionError) as exc_info:
        await pipeline.execute(ITEMS)

    _assert_item_timeout(exc_info.value)


@pytest.mark.parametrize(
    ("slow_step", "expected"), [(True, ["step"]), (False, ["step", "tool"])]
)
async def test_agent_does_not_go_on_after_it_timed_out(
    slow_step: bool, expected: list[str]
) -> None:
    calls: list[str] = []

    class LoggedAgent(ToolAgent):
        async def step(
            self, task: AgentTask, trajectory: Sequence[AgentStep]
        ) -> AgentStep:
            calls.append("step")
            if slow_step:
                await _swallow_cancellation()
            return await super().step(task, trajectory)

    async def tool() -> None:
        calls.append("tool")
        await _swallow_cancellation()

    pipeline = AgentPipeline(
        _config(parallel=False), agent=LoggedAgent(), tools={"tool": tool}
    )

    with pytest.raises(MetricExecutionError) as exc_info:
        await pipeline.execute(ITEMS)

    _assert_item_timeout(exc_info.value)
    assert calls == expected


async def test_agent_tool_timeout_error_stays_on_the_step() -> None:
    pipeline = AgentPipeline(
        _config(parallel=False), agent=ToolAgent(), tools={"tool": _provider_timeout}
    )

    result = await pipeline.execute(ITEMS[:1])

    assert result.errors == []
    step = result.results[0].metadata["trajectory"][0]
    assert step["tool_error"] == "TimeoutError: provider gave up"
