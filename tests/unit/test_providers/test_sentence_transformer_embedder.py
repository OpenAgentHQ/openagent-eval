"""Exercise concurrent embedding without a model download or Apple hardware."""

from __future__ import annotations

import asyncio
import sys
import threading
from array import array
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import pytest

from openagent_eval.providers.embedders import sentence_transformers
from openagent_eval.providers.embedders.sentence_transformers import (
    SentenceTransformerEmbedder,
)

if TYPE_CHECKING:
    from collections.abc import Callable


def _install_fake_model(
    monkeypatch: pytest.MonkeyPatch,
    device_type: str,
    encode: Callable[..., list[array[float]]],
) -> None:
    class FakeModel:
        def __init__(self, model: str, device: str | None = None) -> None:
            # Simulate the model selecting a device when the caller omits it.
            self.device = SimpleNamespace(type=device_type)
            self.encode = encode

        def get_embedding_dimension(self) -> int:
            return 1

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=FakeModel),
    )


def _install_mps_lock(monkeypatch: pytest.MonkeyPatch) -> threading.Lock:
    lock = threading.Lock()
    monkeypatch.setattr(
        "openagent_eval.providers.embedders.sentence_transformers._MPS_ENCODE_LOCK",
        lock,
    )
    return lock


def _install_observed_mps_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[threading.Lock, asyncio.Semaphore, asyncio.Semaphore]:
    """Signal each time a worker has to wait for the lock or leaves it."""
    loop = asyncio.get_running_loop()
    lock = threading.Lock()
    waiting = asyncio.Semaphore(0)
    left_lock = asyncio.Semaphore(0)

    class ObservedLock:
        def __enter__(self) -> None:
            if not lock.acquire(blocking=False):
                loop.call_soon_threadsafe(waiting.release)
                lock.acquire()

        def __exit__(self, *_: object) -> None:
            lock.release()
            loop.call_soon_threadsafe(left_lock.release)

    monkeypatch.setattr(
        "openagent_eval.providers.embedders.sentence_transformers._MPS_ENCODE_LOCK",
        ObservedLock(),
    )
    return lock, waiting, left_lock


async def _peak_concurrent_encodes(
    monkeypatch: pytest.MonkeyPatch, device_type: str
) -> int:
    questions = ["Eiffel Tower", "Boiling water", "Nile", "Python"]
    loop = asyncio.get_running_loop()
    first_ready = asyncio.Event()
    counter_lock = threading.Lock()
    release = threading.Event()
    active = peak = 0
    guard = sentence_transformers._MPS_ENCODE_LOCK

    class ForwardingLock:
        """Observe contention without providing any locking of our own."""

        def __enter__(self) -> object:
            if hasattr(guard, "locked") and guard.locked():
                release.set()
            return guard.__enter__()

        def __exit__(self, *args: Any) -> None:
            return guard.__exit__(*args)

    monkeypatch.setattr(sentence_transformers, "_MPS_ENCODE_LOCK", ForwardingLock())

    def encode(texts: list[str], **kwargs: object) -> list[array[float]]:
        nonlocal active, peak
        with counter_lock:
            active += 1
            peak = max(peak, active)
            if texts[0] == questions[0]:
                loop.call_soon_threadsafe(first_ready.set)
            if active == 2:
                release.set()
        try:
            assert release.wait(timeout=2), "No lock contention or overlapping encodes"
        finally:
            with counter_lock:
                active -= 1
        return [array("f", [questions.index(text)]) for text in texts]

    _install_fake_model(monkeypatch, device_type, encode)

    def start(question: str) -> asyncio.Task[list[float]]:
        return asyncio.create_task(SentenceTransformerEmbedder().embed_query(question))

    tasks = [start(questions[0])]
    # Wake on early failure too, so we surface the original exception.
    tasks[0].add_done_callback(lambda _: first_ready.set())
    try:
        await asyncio.wait_for(first_ready.wait(), timeout=2)
        # The first worker must be inside encode before the others check the lock.
        if not tasks[0].done():
            tasks.extend(start(q) for q in questions[1:])
            await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
    finally:
        release.set()
        await asyncio.gather(*tasks, return_exceptions=True)

    vectors = [task.result() for task in tasks]
    assert vectors == [[0.0], [1.0], [2.0], [3.0]]
    return peak


async def test_mps_encode_is_serialized_across_embedders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    peak = await _peak_concurrent_encodes(monkeypatch, "mps")
    assert peak == 1


async def test_cpu_encode_can_overlap_across_embedders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    peak = await _peak_concurrent_encodes(monkeypatch, "cpu")
    assert peak > 1


async def test_mps_encode_stays_serialized_after_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop = asyncio.get_running_loop()
    _, ready, _ = _install_observed_mps_lock(monkeypatch)
    first_started = asyncio.Event()
    release_first = threading.Event()
    first_finished = threading.Event()

    def encode(texts: list[str], **kwargs: object) -> list[array[float]]:
        if texts == ["first"]:
            loop.call_soon_threadsafe(first_started.set)
            if release_first.wait(timeout=5):
                first_finished.set()
            return [array("f", [1.0])]
        assert first_finished.is_set(), (
            "Second MPS encode started before the first finished"
        )
        return [array("f", [2.0])]

    _install_fake_model(monkeypatch, "mps", encode)
    embedder = SentenceTransformerEmbedder()
    first = asyncio.create_task(embedder.embed_query("first"))
    second = None
    try:
        await asyncio.wait_for(first_started.wait(), timeout=2)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert not first_finished.is_set()

        second = asyncio.create_task(embedder.embed_query("second"))
        # Wake on contention or on early completion so we surface an overlap.
        second.add_done_callback(lambda _: ready.release())
        await asyncio.wait_for(ready.acquire(), timeout=2)
    finally:
        release_first.set()
        if second is not None:
            await asyncio.wait_for(second, timeout=2)

    assert second.result() == [2.0]


async def test_mps_encode_can_run_again_after_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lock = _install_mps_lock(monkeypatch)
    encode = Mock(side_effect=[RuntimeError("MPS out of memory"), [array("f", [2.0])]])
    _install_fake_model(monkeypatch, "mps", encode)
    embedder = SentenceTransformerEmbedder()

    with pytest.raises(RuntimeError, match="MPS out of memory"):
        await embedder.embed_query("first")

    # A timed-out retry would leave its worker blocked on a leaked lock.
    assert not lock.locked(), "MPS lock leaked after encode failed"
    vector = await asyncio.wait_for(embedder.embed_query("second"), timeout=2)
    assert vector == [2.0]


async def test_mps_encode_skips_only_the_cancelled_waiter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lock, waiting, left_lock = _install_observed_mps_lock(monkeypatch)
    encode = Mock(name="encode", return_value=[array("f", [3.0])])
    _install_fake_model(monkeypatch, "mps", encode)
    embedder = SentenceTransformerEmbedder()

    async with asyncio.timeout(2):
        # Hold the lock in place of a first request until both workers are waiting.
        with lock:
            second = asyncio.create_task(embedder.embed_query("second"))
            third = asyncio.create_task(embedder.embed_query("third"))
            await waiting.acquire()
            await waiting.acquire()
            second.cancel()
            with pytest.raises(asyncio.CancelledError):
                await second

        # Either worker can acquire the lock first, even after cancellation.
        await left_lock.acquire()
        await left_lock.acquire()
        assert await third == [3.0]

    encode.assert_called_once()
    assert encode.call_args.args[0] == ["third"]


async def test_encode_follows_model_device_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lock = _install_mps_lock(monkeypatch)
    lock_states: list[bool] = []

    def encode(texts: list[str], **kwargs: object) -> list[array[float]]:
        lock_states.append(lock.locked())
        return [array("f", [1.0]) for _ in texts]

    _install_fake_model(monkeypatch, "cpu", encode)
    embedder = SentenceTransformerEmbedder()

    for device_type in ("cpu", "mps", "cpu"):
        monkeypatch.setattr(
            embedder._model, "device", SimpleNamespace(type=device_type)
        )
        await embedder.embed_query("Eiffel Tower")

    assert lock_states == [False, True, False]
