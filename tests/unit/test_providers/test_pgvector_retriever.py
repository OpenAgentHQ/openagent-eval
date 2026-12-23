"""Tests for the pgvector retriever (issue #81).

The retriever must use an async ``psycopg`` connection with the async cursor
API. A synchronous ``psycopg.connect`` cannot be driven by ``await
cur.execute(...)`` and crashes on the first query. These tests mock the
``psycopg`` async surface so no real Postgres is required.
"""

from __future__ import annotations

import asyncio
import threading
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from openagent_eval.exceptions.provider import ProviderConnectionError
from openagent_eval.providers.embedders.base import Embedder
from openagent_eval.providers.retrievers.pgvector import PGVectorRetriever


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

        with patch.dict("sys.modules", {"psycopg": psycopg}):
            retriever = _build_retriever()
            assert retriever._conn is None
            results = await asyncio.gather(
                *(retriever.retrieve(f"q{i}") for i in range(5))
            )

        psycopg.connect.assert_called_once()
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
