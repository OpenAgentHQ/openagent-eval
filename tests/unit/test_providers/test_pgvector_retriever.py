"""Tests for the pgvector retriever (issues #81 and #460).

The retriever uses a blocking ``psycopg`` connection from worker threads,
because ``psycopg``'s async connection can't run on Windows' default event
loop. One lock covers connecting, querying and closing, so the single
connection is never used by two threads at once. These tests fake ``psycopg``,
so no real Postgres is required.
"""

from __future__ import annotations

import asyncio
import threading
import time
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from openagent_eval.exceptions.provider import ProviderConnectionError
from openagent_eval.providers.embedders.base import Embedder
from openagent_eval.providers.retrievers.pgvector import PGVectorRetriever

if TYPE_CHECKING:
    from collections.abc import Callable


class _FakeEmbedder(Embedder):
    name = "fake"
    description = "fake embedder for tests"

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3] for _ in texts]


def _make_psycopg_mock() -> MagicMock:
    """Build a fake ``psycopg`` whose async connection fails, as on Windows."""
    conn = MagicMock()
    cursor = conn.cursor.return_value.__enter__.return_value
    cursor.fetchall.return_value = [("doc text", 0.95)]

    psycopg = MagicMock()
    psycopg.connect.return_value = conn
    psycopg.AsyncConnection.connect = AsyncMock(
        side_effect=RuntimeError("cannot use the 'ProactorEventLoop'")
    )
    return psycopg


def _build_retriever() -> PGVectorRetriever:
    return PGVectorRetriever(
        table="docs",
        embedder=_FakeEmbedder(),
        dsn="postgresql://localhost/test",
    )


class _CallTracker:
    """Slows calls down and records how many ran at the same time."""

    def __init__(self) -> None:
        self.peak = 0
        self._active = 0
        self._lock = threading.Lock()

    def slow(self, result: Any = None) -> Callable[..., Any]:
        def call(*_: Any, **__: Any) -> Any:
            with self._lock:
                self._active += 1
                self.peak = max(self.peak, self._active)
            time.sleep(0.02)
            with self._lock:
                self._active -= 1
            return result

        return call


class TestPGVectorConnection:
    async def test_retrieve_runs_off_the_event_loop(self):
        psycopg = _make_psycopg_mock()
        threads: list[int] = []
        cursor = psycopg.connect.return_value.cursor.return_value.__enter__.return_value
        cursor.execute.side_effect = lambda *_: threads.append(threading.get_ident())

        with patch.dict("sys.modules", {"psycopg": psycopg}):
            docs = await _build_retriever().retrieve("hello", k=3)

        psycopg.connect.assert_called_once_with(
            "postgresql://localhost/test", autocommit=True
        )
        assert threads and threads[0] != threading.get_ident()
        assert [(d.content, d.score) for d in docs] == [("doc text", 0.95)]

    async def test_concurrent_queries_share_one_connection(self):
        psycopg = _make_psycopg_mock()
        conn = psycopg.connect.return_value
        cursor = conn.cursor.return_value.__enter__.return_value
        tracker = _CallTracker()
        psycopg.connect.side_effect = tracker.slow(conn)
        cursor.execute.side_effect = tracker.slow()

        with patch.dict("sys.modules", {"psycopg": psycopg}):
            retriever = _build_retriever()
            assert retriever._conn is None
            results = await asyncio.gather(
                *(retriever.retrieve(f"q{i}") for i in range(5))
            )

        psycopg.connect.assert_called_once()
        assert tracker.peak == 1
        assert all(len(docs) == 1 for docs in results)

    async def test_connection_failure_raises_typed_error(self):
        psycopg = _make_psycopg_mock()
        psycopg.connect.side_effect = RuntimeError("connection refused")

        with (
            patch.dict("sys.modules", {"psycopg": psycopg}),
            pytest.raises(ProviderConnectionError, match="connection refused"),
        ):
            await _build_retriever().retrieve("q")

    async def test_close_terminates_connection(self):
        psycopg = _make_psycopg_mock()

        with patch.dict("sys.modules", {"psycopg": psycopg}):
            retriever = _build_retriever()
            await retriever.retrieve("q")
            await retriever.close()

        assert retriever._conn is None
        psycopg.connect.return_value.close.assert_called_once()

    async def test_close_waits_for_a_running_query(self):
        psycopg = _make_psycopg_mock()
        conn = psycopg.connect.return_value
        cursor = conn.cursor.return_value.__enter__.return_value
        started, release = threading.Event(), threading.Event()

        def blocked_execute(*_: Any) -> None:
            started.set()
            release.wait(5)

        cursor.execute.side_effect = blocked_execute

        with patch.dict("sys.modules", {"psycopg": psycopg}):
            retriever = _build_retriever()
            query = asyncio.create_task(retriever.retrieve("q"))
            try:
                assert await asyncio.to_thread(started.wait, 5)
                closing = asyncio.create_task(retriever.close())
                await asyncio.sleep(0.1)
                conn.close.assert_not_called()
                assert not closing.done()
            finally:
                release.set()
            docs = await query
            await closing

        assert len(docs) == 1
        conn.close.assert_called_once()
        assert retriever._conn is None

    async def test_close_while_embedding_reconnects(self):
        psycopg = _make_psycopg_mock()

        with patch.dict("sys.modules", {"psycopg": psycopg}):
            retriever = _build_retriever()
            await retriever.retrieve("q1")
            embed_query = retriever._embedder.embed_query

            async def close_then_embed(query: str) -> list[float]:
                await retriever.close()
                return await embed_query(query)

            with patch.object(retriever._embedder, "embed_query", close_then_embed):
                docs = await retriever.retrieve("q2")

        assert len(docs) == 1
        assert psycopg.connect.call_count == 2
        psycopg.connect.return_value.close.assert_called_once()
