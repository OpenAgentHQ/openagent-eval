"""Tests for per-provider token-bucket rate limiting (#354)."""

from __future__ import annotations

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from pydantic import ValidationError

from openagent_eval.config.models import Config, DatasetConfig, LLMConfig
from openagent_eval.core.engine import Engine
from openagent_eval.core.executor import Executor, TokenBucketRateLimiter
from openagent_eval.core.pipeline import Pipeline
from openagent_eval.providers.llm.mock import MockLLMProvider

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine


class DelayedMockLLM(MockLLMProvider):
    """Mock LLM provider that introduces a fixed per-call async delay."""

    def __init__(self, delay_s: float = 0.01) -> None:
        super().__init__(model="delayed-mock")
        self.delay_s = delay_s
        self.call_timestamps: list[float] = []

    async def generate(self, prompt: str, **kwargs: object) -> str:
        self.call_timestamps.append(time.monotonic())
        await asyncio.sleep(self.delay_s)
        return await super().generate(prompt, **kwargs)


class TestLLMConfigRateLimit:
    """Validation tests for LLMConfig.rate_limit."""

    def test_accepts_none_and_positive_rate_limit(self) -> None:
        assert LLMConfig(provider="mock", model="m").rate_limit is None
        assert LLMConfig(provider="mock", model="m", rate_limit=5.0).rate_limit == 5.0

    @pytest.mark.parametrize("bad_rate", [0.0, -1.0, -0.01])
    def test_rejects_non_positive_rate_limit(self, bad_rate: float) -> None:
        with pytest.raises(ValidationError):
            LLMConfig(provider="mock", model="m", rate_limit=bad_rate)


class TestTokenBucketRateLimiter:
    """Unit tests for TokenBucketRateLimiter."""

    @pytest.mark.parametrize("rate", [0.0, -5.0])
    def test_invalid_rate_raises(self, rate: float) -> None:
        with pytest.raises(ValueError, match="rate must be positive"):
            TokenBucketRateLimiter(rate=rate)

    @pytest.mark.asyncio
    async def test_throttles_sequential_calls_to_configured_rate(self) -> None:
        limiter = TokenBucketRateLimiter(rate=20.0, capacity=1.0)
        start = time.monotonic()
        for _ in range(5):
            await limiter.acquire()
        elapsed = time.monotonic() - start
        # First call consumes the initial token; 4 subsequent calls wait >= 4/20s.
        assert elapsed >= 0.16

    @pytest.mark.asyncio
    @pytest.mark.parametrize("tokens", [1.0, 1e-3, 1e-9, 1e-12])
    async def test_empty_bucket_grants_nothing_until_it_refills(
        self, monkeypatch: pytest.MonkeyPatch, tokens: float
    ) -> None:
        now = 100.0
        clock = SimpleNamespace(monotonic=lambda: now)
        monkeypatch.setattr("openagent_eval.core.executor.time", clock)
        limiter = TokenBucketRateLimiter(rate=1.0)
        await limiter.acquire()

        with pytest.raises(TimeoutError):
            await asyncio.wait_for(limiter.acquire(tokens), timeout=0.05)

        now += 2.0
        await asyncio.wait_for(limiter.acquire(tokens), timeout=5)


class TestPipelineAndEngineRateLimiting:
    """End-to-end throttling tests using MockLLMProvider with artificial delay."""

    @pytest.mark.asyncio
    async def test_engine_respects_configured_rate_limit_under_parallel_load(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dataset = [{"question": f"Q{i}", "ground_truth": f"A{i}"} for i in range(6)]
        acquire = TokenBucketRateLimiter.acquire
        limited_calls = 0

        async def counting_acquire(
            limiter: TokenBucketRateLimiter, tokens: float = 1.0
        ) -> None:
            nonlocal limited_calls
            limited_calls += 1
            await acquire(limiter, tokens)

        monkeypatch.setattr(TokenBucketRateLimiter, "acquire", counting_acquire)

        unthrottled_cfg = Config(
            dataset=DatasetConfig(path="unused.json"),
            llm=LLMConfig(provider="mock", model="delayed-mock", rate_limit=None),
            parallel=True,
            max_workers=6,
        )
        unthrottled_llm = DelayedMockLLM(delay_s=0.01)
        unthrottled_engine = Engine(
            unthrottled_cfg, retriever=None, llm=unthrottled_llm, metrics=[]
        )
        unthrottled_report = await unthrottled_engine.run(dataset)
        assert len(unthrottled_report.result.results) == 6
        # Count calls instead of timing them: a busy CI runner can be slow too.
        assert limited_calls == 0

        throttled_cfg = Config(
            dataset=DatasetConfig(path="unused.json"),
            llm=LLMConfig(provider="mock", model="delayed-mock", rate_limit=10.0),
            parallel=True,
            max_workers=6,
        )
        throttled_llm = DelayedMockLLM(delay_s=0.01)
        throttled_engine = Engine(
            throttled_cfg, retriever=None, llm=throttled_llm, metrics=[]
        )
        start = time.monotonic()
        throttled_report = await throttled_engine.run(dataset)
        throttled_elapsed = time.monotonic() - start

        assert throttled_report.summary["successful_evaluations"] == 6
        assert throttled_report.summary["failed_evaluations"] == 0
        assert limited_calls == 6
        # At 10 req/s (capacity=1), 6 calls require at least 5 intervals = 0.50s.
        assert throttled_elapsed >= 0.42

    @pytest.mark.asyncio
    async def test_pipeline_standalone_without_executor_applies_rate_limit(
        self,
    ) -> None:
        cfg = Config(
            dataset=DatasetConfig(path="unused.json"),
            llm=LLMConfig(provider="mock", model="delayed-mock", rate_limit=20.0),
            parallel=False,
        )
        llm = DelayedMockLLM(delay_s=0.005)
        pipeline = Pipeline(cfg, retriever=None, llm=llm, metrics=[], executor=None)
        t0 = time.monotonic()
        res = await pipeline.execute(
            [{"question": f"Q{i}", "ground_truth": f"A{i}"} for i in range(4)]
        )
        elapsed = time.monotonic() - t0
        assert len(res.results) == 4
        # 4 calls at 20 req/s => >= 3/20 = 0.15s.
        assert elapsed >= 0.12

    def test_executor_configures_and_returns_rate_limiter(self) -> None:
        executor = Executor(rate_limits={"openai": 2.5})
        assert executor.get_rate_limiter("openai") is not None
        assert executor.get_rate_limiter("anthropic") is None


def _run_in_two_threads(main: Callable[[], Coroutine[Any, Any, None]]) -> None:
    """Run ``main`` in two event loops at the same time.

    The timeout is inside each loop, so it cancels a stuck coroutine. A timeout
    on the future would leave the pool waiting for its thread.
    """
    barrier = threading.Barrier(2, timeout=5)

    def run() -> None:
        barrier.wait()
        asyncio.run(asyncio.wait_for(main(), timeout=20))

    with ThreadPoolExecutor(max_workers=2) as pool:
        for future in [pool.submit(run), pool.submit(run)]:
            future.result()


def test_rate_limit_is_shared_by_simultaneous_event_loops() -> None:
    limiter = TokenBucketRateLimiter(rate=50.0)

    async def acquire_ten() -> None:
        await asyncio.gather(*(limiter.acquire() for _ in range(10)))

    start = time.monotonic()
    _run_in_two_threads(acquire_ten)
    # The first of 20 calls is free; the other 19 wait at least 19/50s in total.
    assert time.monotonic() - start >= 0.35


def test_max_workers_holds_in_each_simultaneous_event_loop() -> None:
    """A second loop must not replace the semaphore that the first one uses."""
    executor = Executor(max_workers=1)
    peaks: list[int] = []

    async def main() -> None:
        active = peak = 0

        async def work() -> None:
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.02)
            active -= 1

        async def batch(delay: float) -> None:
            await asyncio.sleep(delay)
            await executor.gather([work(), work(), work()])

        await asyncio.gather(*(batch(i * 0.01) for i in range(4)))
        peaks.append(peak)

    _run_in_two_threads(main)
    assert peaks == [1, 1]
