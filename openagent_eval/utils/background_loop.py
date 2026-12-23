"""One event loop for running coroutines from synchronous code."""

from __future__ import annotations

import asyncio
import threading
from functools import lru_cache
from typing import TYPE_CHECKING, Any, TypeVar

if TYPE_CHECKING:
    from collections.abc import Coroutine

T = TypeVar("T")


@lru_cache(maxsize=1)
def _background_loop() -> asyncio.AbstractEventLoop:
    """Start the loop in a daemon thread, once per process."""
    loop = asyncio.new_event_loop()
    threading.Thread(
        target=loop.run_forever, name="oaeval-background-loop", daemon=True
    ).start()
    return loop


def run_blocking(coro: Coroutine[Any, Any, T]) -> T:
    """Run a coroutine to completion and return its result.

    Every call uses the same loop. Provider clients keep connections that only
    work on the loop that opened them, so a new loop per call breaks the second
    call. It also works while the caller's own thread runs a loop.
    """
    return asyncio.run_coroutine_threadsafe(coro, _background_loop()).result()
