"""Async task executor for OpenAgent Eval."""

from __future__ import annotations

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Generic, TypeVar

from openagent_eval.exceptions import MetricExecutionError

if TYPE_CHECKING:
    from collections.abc import Callable

T = TypeVar("T")

# Refilling adds up fractions, which can end just below the requested amount.
# This is a share of the request, so that a tiny request still has to wait.
_TOKEN_ROUNDING = 1e-9


class _PerLoop(Generic[T]):
    """One asyncio lock or semaphore for each running event loop.

    They can't be shared between loops, which may run in different threads.
    """

    def __init__(self, factory: Callable[[], T]) -> None:
        self._factory = factory
        self._items: dict[asyncio.AbstractEventLoop, T] = {}
        self._guard = threading.Lock()

    def get(self) -> T:
        """Return the running loop's item, creating it on first use."""
        loop = asyncio.get_running_loop()
        with self._guard:
            if loop not in self._items:
                for old in [known for known in self._items if known.is_closed()]:
                    del self._items[old]
                self._items[loop] = self._factory()
            return self._items[loop]


class TokenBucketRateLimiter:
    """Async token-bucket rate limiter measuring throughput in requests per second.

    The limit also holds when event loops in several threads share the limiter.
    """

    def __init__(self, rate: float, capacity: float = 1.0) -> None:
        if rate <= 0:
            raise ValueError("rate must be positive")
        if capacity < 1.0:
            raise ValueError("capacity must be at least 1.0")
        self.rate = rate
        self.capacity = capacity
        self._tokens = capacity
        self._last_refill = time.monotonic()
        self._bucket_lock = threading.Lock()
        self._turns = _PerLoop(asyncio.Lock)

    def _take(self, tokens: float) -> float:
        """Consume ``tokens`` and return 0, or return the seconds to wait."""
        with self._bucket_lock:
            now = time.monotonic()
            elapsed = max(0.0, now - self._last_refill)
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
            self._last_refill = now
            missing = tokens - self._tokens
            if missing > tokens * _TOKEN_ROUNDING:
                return missing / self.rate
            self._tokens = max(0.0, self._tokens - tokens)
            return 0.0

    async def acquire(self, tokens: float = 1.0) -> None:
        """Wait until ``tokens`` are available in the bucket, then consume them."""
        if tokens <= 0:
            raise ValueError("tokens must be positive")
        if tokens > self.capacity:
            raise ValueError("requested tokens exceed bucket capacity")

        # Callers in one loop take turns. Another loop may take the tokens
        # during the sleep, so check again after it.
        async with self._turns.get():
            while wait_seconds := self._take(tokens):
                await asyncio.sleep(wait_seconds)


class Executor:
    """Manages async execution and parallelism for evaluation tasks.

    This class handles parallel evaluation of multiple items,
    managing concurrency limits and error handling.
    """

    def __init__(
        self,
        max_workers: int = 4,
        timeout: float = 300.0,
        rate_limits: dict[str, float] | None = None,
    ) -> None:
        """Initialize the executor.

        Args:
            max_workers: Maximum number of parallel workers in each event loop.
            timeout: Timeout for individual tasks in seconds.
            rate_limits: Optional per-provider request-per-second caps.
        """
        if max_workers < 0:
            raise ValueError("max_workers must be >= 0")
        self.max_workers = max_workers
        self.timeout = timeout
        self._semaphores = _PerLoop(lambda: asyncio.Semaphore(self.max_workers))
        self._thread_pool: ThreadPoolExecutor | None = None
        self._rate_limiters: dict[str, TokenBucketRateLimiter] = {}
        if rate_limits:
            for provider, rate in rate_limits.items():
                self.configure_rate_limit(provider, rate)

    def configure_rate_limit(
        self, provider: str, rate: float, capacity: float = 1.0
    ) -> TokenBucketRateLimiter:
        """Register or replace a per-provider token-bucket rate limiter."""
        limiter = TokenBucketRateLimiter(rate=rate, capacity=capacity)
        self._rate_limiters[provider] = limiter
        return limiter

    def get_rate_limiter(self, provider: str) -> TokenBucketRateLimiter | None:
        """Return the configured rate limiter for ``provider``, if any."""
        return self._rate_limiters.get(provider)

    async def gather(
        self, coroutines: list[Any], *, apply_timeout: bool = True
    ) -> list[Any]:
        """Run coroutines concurrently with the configured concurrency limit.

        Args:
            coroutines: List of coroutine objects to execute.
            apply_timeout: Whether to limit each coroutine to ``timeout``.
                Pass ``False`` when the coroutines time themselves.

        Returns:
            List of results in the same order as ``coroutines``.

        Raises:
            MetricExecutionError: If a coroutine times out. The first
                failure cancels the remaining coroutines.
        """

        semaphore = self._semaphores.get()

        async def _run(coro: Any) -> Any:
            async with semaphore:
                if not apply_timeout:
                    return await coro
                try:
                    return await asyncio.wait_for(coro, timeout=self.timeout)
                except TimeoutError:
                    raise MetricExecutionError(
                        message=f"Task timed out after {self.timeout}s",
                        details={"timeout": self.timeout},
                    ) from None

        try:
            async with asyncio.TaskGroup() as tg:
                tasks = [tg.create_task(_run(c)) for c in coroutines]
        except* Exception as eg:
            # TaskGroup cancels the remaining tasks and bundles the
            # failures; re-raise the first one to preserve the public
            # error contract (e.g. MetricExecutionError on timeout).
            raise eg.exceptions[0] from None

        return [t.result() for t in tasks]

    async def run_in_thread(
        self,
        func: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Run a synchronous function in a thread pool.

        Args:
            func: The synchronous function to run.
            *args: Positional arguments to pass to the function.
            **kwargs: Keyword arguments to pass to the function.

        Returns:
            The result of the function.
        """
        if self._thread_pool is None:
            self._thread_pool = ThreadPoolExecutor(max_workers=self.max_workers)
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._thread_pool,
            lambda: func(*args, **kwargs),
        )

    def shutdown(self) -> None:
        """Shutdown the executor and clean up resources."""
        if self._thread_pool is not None:
            self._thread_pool.shutdown(wait=True)
            self._thread_pool = None
