"""The shared background event loop behind ``run_blocking``."""

from __future__ import annotations

import _thread
import asyncio
import inspect
import threading
import time
from typing import TYPE_CHECKING

import pytest

from openagent_eval.exceptions import OpenAgentEvalError
from openagent_eval.utils import background_loop
from openagent_eval.utils.background_loop import run_blocking

if TYPE_CHECKING:
    from collections.abc import Iterator

WAIT_SECONDS = 5.0


@pytest.fixture(autouse=True)
def created_loops(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[list[asyncio.AbstractEventLoop]]:
    """Give each test a fresh shared loop, and stop the loops it created."""
    loops: list[asyncio.AbstractEventLoop] = []
    new_event_loop = asyncio.new_event_loop

    def slow_new_event_loop() -> asyncio.AbstractEventLoop:
        time.sleep(0.01)  # widens the window in which threads can race
        loops.append(new_event_loop())
        return loops[-1]

    monkeypatch.setattr(asyncio, "new_event_loop", slow_new_event_loop)
    background_loop._background_loop.cache_clear()
    yield loops
    background_loop._background_loop.cache_clear()
    for loop in loops:
        loop.call_soon_threadsafe(loop.stop)


async def _running_loop() -> asyncio.AbstractEventLoop:
    return asyncio.get_running_loop()


def test_threads_that_start_together_share_one_loop(
    created_loops: list[asyncio.AbstractEventLoop],
) -> None:
    for _ in range(10):
        background_loop._background_loop.cache_clear()
        barrier = threading.Barrier(8)
        seen: list[asyncio.AbstractEventLoop] = []

        def call(barrier: threading.Barrier, seen: list) -> None:
            barrier.wait(WAIT_SECONDS)
            seen.append(run_blocking(_running_loop()))

        threads = [
            threading.Thread(target=call, args=(barrier, seen), daemon=True)
            for _ in range(8)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(WAIT_SECONDS)

        assert len(seen) == 8
        assert len(set(seen)) == 1


def test_call_from_the_shared_loop_raises_instead_of_hanging() -> None:
    inner = _running_loop()
    errors: list[BaseException] = []

    async def nested() -> None:
        run_blocking(inner)

    def call() -> None:
        try:
            run_blocking(nested())
        except OpenAgentEvalError as error:
            errors.append(error)

    thread = threading.Thread(target=call, daemon=True)
    thread.start()
    thread.join(WAIT_SECONDS)

    assert not thread.is_alive(), "run_blocking deadlocked"
    assert "background event loop" in str(errors[0])
    assert inspect.getcoroutinestate(inner) == inspect.CORO_CLOSED


def test_interrupt_cancels_the_running_coroutine() -> None:
    cancelled = threading.Event()

    async def interrupted() -> None:
        await asyncio.sleep(0.2)  # let the caller start waiting
        _thread.interrupt_main()  # what Ctrl-C does
        try:
            await asyncio.sleep(2)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    with pytest.raises(KeyboardInterrupt):
        run_blocking(interrupted())

    assert cancelled.wait(WAIT_SECONDS)


def test_timeout_error_from_the_coroutine_is_passed_on() -> None:
    async def times_out() -> None:
        await asyncio.sleep(0.3)  # outlasts several waiting steps
        raise TimeoutError("from the provider")

    with pytest.raises(TimeoutError, match="from the provider"):
        run_blocking(times_out())
