"""One event loop for running coroutines from synchronous code."""

from __future__ import annotations

import asyncio
import concurrent.futures
import threading
from functools import lru_cache
from typing import TYPE_CHECKING, Any, TypeVar

from openagent_eval.exceptions.base import OpenAgentEvalError

if TYPE_CHECKING:
    from collections.abc import Coroutine

T = TypeVar("T")

_LOOP_LOCK = threading.Lock()
_POLL_SECONDS = 0.1


@lru_cache(maxsize=1)
def _background_loop() -> asyncio.AbstractEventLoop:
    """Start the loop in a daemon thread and wait until it is running."""
    loop = asyncio.new_event_loop()
    started = threading.Event()
    loop.call_soon(started.set)
    threading.Thread(
        target=loop.run_forever, name="oaeval-background-loop", daemon=True
    ).start()
    started.wait()
    return loop


def _shared_loop() -> asyncio.AbstractEventLoop:
    # lru_cache alone lets threads that miss together each start a loop.
    with _LOOP_LOCK:
        return _background_loop()


def run_blocking(coro: Coroutine[Any, Any, T]) -> T:
    """Run a coroutine to completion and return its result.

    Every call uses the same loop. Provider clients keep connections that only
    work on the loop that opened them, so a new loop per call breaks the second
    call. It also works while the caller's thread runs a different loop. If the
    wait is interrupted, for example by Ctrl-C, the coroutine is cancelled.

    Raises:
        OpenAgentEvalError: If called from a coroutine on the shared loop, which
            would wait for itself forever.
    """
    loop = _shared_loop()
    # Unlike get_running_loop, this returns None instead of raising.
    if asyncio._get_running_loop() is loop:
        coro.close()
        raise OpenAgentEvalError(
            "run_blocking cannot be called from the background event loop; "
            "await the coroutine instead"
        )
    future = asyncio.run_coroutine_threadsafe(coro, loop)
    try:
        # Short waits let Windows handle Ctrl-C. wait() does not raise on
        # timeout, so a TimeoutError here can only come from the coroutine.
        while not future.done():
            concurrent.futures.wait([future], timeout=_POLL_SECONDS)
        return future.result()
    except BaseException:
        future.cancel()
        raise
