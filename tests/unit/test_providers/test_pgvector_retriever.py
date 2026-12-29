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
import traceback
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from openagent_eval.config.models import Config
from openagent_eval.core.engine import Engine
from openagent_eval.exceptions.provider import (
    ProviderConnectionError,
    ProviderExecutionError,
)
from openagent_eval.providers.embedders.base import Embedder
from openagent_eval.providers.retrievers.pgvector import PGVectorRetriever
from openagent_eval.reports.manager import ReportManager

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


class _ProgrammingError(Exception):
    """Stands in for ``psycopg.ProgrammingError``, raised for a DSN it can't parse."""


class _FakeEmbedder(Embedder):
    name = "fake"
    description = "fake embedder for tests"

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3] for _ in texts]


def _make_psycopg_mock() -> MagicMock:
    """Build a fake ``psycopg`` whose async connection fails, as on Windows."""
    conn = MagicMock(closed=False)
    cursor = conn.cursor.return_value.__enter__.return_value
    cursor.fetchall.return_value = [("doc text", 0.95)]

    psycopg = MagicMock()
    psycopg.connect.return_value = conn
    psycopg.ProgrammingError = _ProgrammingError
    psycopg.AsyncConnection.connect = AsyncMock(
        side_effect=RuntimeError("cannot use the 'ProactorEventLoop'")
    )
    return psycopg


def _build_retriever(
    dsn: str | None = "postgresql://localhost/test",
    metric: str = "cosine",
) -> PGVectorRetriever:
    return PGVectorRetriever(
        table="docs", embedder=_FakeEmbedder(), dsn=dsn, metric=metric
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


class TestPGVectorScores:
    async def test_l2_scores_stay_distinct_and_decreasing_above_one(self):
        psycopg = _make_psycopg_mock()
        cursor = psycopg.connect.return_value.cursor.return_value.__enter__.return_value
        cursor.fetchall.return_value = [
            ("a", 0.0),
            ("b", 0.4),
            ("c", 1.1),
            ("d", 9.0),
        ]

        with patch.dict("sys.modules", {"psycopg": psycopg}):
            docs = await _build_retriever(metric="l2").retrieve("q", k=4)

        scores = [doc.score for doc in docs]
        assert scores == pytest.approx([1.0, 1.0 / 1.4, 1.0 / 2.1, 0.1])
        assert all(score is not None and 0.0 < score <= 1.0 for score in scores)
        assert all(a > b for a, b in zip(scores, scores[1:], strict=False))

    async def test_l2_negative_distance_does_not_break_score(self):
        psycopg = _make_psycopg_mock()
        cursor = psycopg.connect.return_value.cursor.return_value.__enter__.return_value
        cursor.fetchall.return_value = [("a", -1.0), ("b", -9.0)]

        with patch.dict("sys.modules", {"psycopg": psycopg}):
            docs = await _build_retriever(metric="l2").retrieve("q", k=2)

        assert [doc.score for doc in docs] == [1.0, 1.0]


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


def _break_connection(conn: MagicMock) -> None:
    """Make the next query fail and close *conn*, as when the server drops it."""

    def drop(*_: Any) -> None:
        conn.closed = True
        raise RuntimeError("terminating connection")

    conn.cursor.return_value.__enter__.return_value.execute.side_effect = drop


class TestDroppedConnection:
    """The server can close the connection between or during queries (#471)."""

    async def test_reconnects_and_repeats_the_query(self) -> None:
        psycopg = _make_psycopg_mock()
        dropped = psycopg.connect.return_value
        fresh = _make_psycopg_mock().connect.return_value
        psycopg.connect.side_effect = [dropped, fresh]

        with patch.dict("sys.modules", {"psycopg": psycopg}):
            retriever = _build_retriever()
            await retriever.retrieve("q1")
            _break_connection(dropped)
            results = await asyncio.gather(
                *(retriever.retrieve(f"q{i}") for i in range(5))
            )

        assert all(len(docs) == 1 for docs in results)
        assert psycopg.connect.call_count == 2

    async def test_new_connection_that_drops_is_not_repeated(self) -> None:
        psycopg = _make_psycopg_mock()
        dropped = psycopg.connect.return_value
        fresh = _make_psycopg_mock().connect.return_value
        psycopg.connect.side_effect = [dropped, fresh]
        _break_connection(dropped)

        with patch.dict("sys.modules", {"psycopg": psycopg}):
            retriever = _build_retriever()
            with pytest.raises(ProviderExecutionError, match="terminating connection"):
                await retriever.retrieve("q1")
            psycopg.connect.assert_called_once()
            docs = await retriever.retrieve("q2")

        assert len(docs) == 1

    async def test_works_again_once_the_server_is_back(self) -> None:
        psycopg = _make_psycopg_mock()
        dropped = psycopg.connect.return_value
        fresh = _make_psycopg_mock().connect.return_value
        refused = OSError("connection refused")
        psycopg.connect.side_effect = [dropped, refused, fresh]

        with patch.dict("sys.modules", {"psycopg": psycopg}):
            retriever = _build_retriever()
            await retriever.retrieve("q1")
            _break_connection(dropped)
            with pytest.raises(ProviderConnectionError, match="connection refused"):
                await retriever.retrieve("q2")
            docs = await retriever.retrieve("q3")

        assert len(docs) == 1

    async def test_other_query_errors_keep_the_connection(self) -> None:
        psycopg = _make_psycopg_mock()
        conn = psycopg.connect.return_value
        execute = conn.cursor.return_value.__enter__.return_value.execute

        with patch.dict("sys.modules", {"psycopg": psycopg}):
            retriever = _build_retriever()
            await retriever.retrieve("q1")
            execute.reset_mock()
            execute.side_effect = RuntimeError('relation "docs" does not exist')
            with pytest.raises(ProviderExecutionError, match="does not exist"):
                await retriever.retrieve("q2")

        execute.assert_called_once()
        psycopg.connect.assert_called_once()


async def _connection_error(psycopg: Any, dsn: str) -> ProviderConnectionError:
    """Return the error a query raises when connecting to *dsn* fails."""
    with (
        patch.dict("sys.modules", {"psycopg": psycopg}),
        pytest.raises(ProviderConnectionError) as caught,
    ):
        await _build_retriever(dsn).retrieve("q")
    return caught.value


def _assert_hidden(error: ProviderConnectionError, *secrets: str) -> None:
    """Check that no secret is in the error, its original or its traceback."""
    shown = (
        f"{error} {error.original_error} {''.join(traceback.format_exception(error))}"
    )
    for secret in secrets:
        assert secret not in shown


class TestDSNPasswordStaysPrivate:
    """The DSN's password never reaches errors, logs or reports."""

    @pytest.mark.parametrize(
        "scheme", ["postgresql+asyncpg", "postgresql+psycopg2", "postgres+psycopg"]
    )
    @pytest.mark.parametrize("from_env", [True, False])
    async def test_sqlalchemy_driver_is_dropped(
        self, monkeypatch: pytest.MonkeyPatch, scheme: str, from_env: bool
    ) -> None:
        psycopg = _make_psycopg_mock()
        dsn = f"{scheme}://user:a+b@host/db"
        if from_env:
            monkeypatch.setenv("DATABASE_URL", dsn)

        with patch.dict("sys.modules", {"psycopg": psycopg}):
            await _build_retriever(None if from_env else dsn).retrieve("q")

        psycopg.connect.assert_called_once_with(
            f"{scheme.split('+')[0]}://user:a+b@host/db", autocommit=True
        )

    @pytest.mark.parametrize(
        "dsn",
        [
            "mysql+pymysql://user:FAKE-SECRET@host/db",
            "postgresql://user:FAKE%SECRET@host/db",
            "postgresql://user:FAKE-SECRET@host/db?schema=public",
            "host=localhost password=FAKE SECRET",
            "host=localhost password='FAKE-SECRET",
        ],
    )
    async def test_malformed_dsn(self, dsn: str) -> None:
        psycopg = pytest.importorskip("psycopg")

        error = await _connection_error(psycopg, dsn)

        assert "Invalid Postgres DSN" in str(error)
        assert error.original_error is None
        _assert_hidden(error, "FAKE", "SECRET")

    @pytest.mark.parametrize(
        ("dsn", "cause", "shown"),
        [
            (
                "postgresql://user:FAKE@SECRET@127.0.0.1/db",
                "failed to resolve host 'SECRET@127.0.0.1': getaddrinfo failed",
                "host name could not be resolved",
            ),
            (
                "host=localhost password=FAKE host=SECRET",
                "failed to resolve host 'SECRET': getaddrinfo failed",
                "host name could not be resolved",
            ),
            (
                "postgresql://user:FAKE-SECRET@127.0.0.1/db",
                "connection to server failed: Connection refused\n\tIs it running?",
                "connection refused",
            ),
            (
                "service=SECRET",
                'something new about "SECRET"',
                "OSError",
            ),
        ],
    )
    async def test_connection_error_names_only_a_known_cause(
        self, dsn: str, cause: str, shown: str
    ) -> None:
        psycopg = _make_psycopg_mock()
        psycopg.connect.side_effect = OSError(cause)

        error = await _connection_error(psycopg, dsn)

        assert shown in str(error)
        assert error.original_error is None
        _assert_hidden(error, "FAKE", "SECRET")

    async def test_saved_report_and_log(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        tmp_path: Path,
    ) -> None:
        dsn = "postgresql://user:FAKE@SECRET@127.0.0.1/db"
        monkeypatch.setenv("DATABASE_URL", dsn)
        psycopg = _make_psycopg_mock()
        psycopg.connect.side_effect = _ProgrammingError(f'missing "=" after "{dsn}"')
        config = Config(
            dataset={"path": "unused.json"},
            llm={"provider": "mock", "model": "mock"},
            retriever={
                "provider": "pgvector",
                "settings": {"table": "docs"},
                "embedder": {"provider": "mock", "model": "mock"},
            },
            metrics={"generation": ["exact_match"]},
        )

        with patch.dict("sys.modules", {"psycopg": psycopg}):
            report = await Engine(config).run(
                [{"question": "q", "ground_truth": "a", "context": "c"}]
            )
        saved = ReportManager().save_report(report, tmp_path)

        text = saved.read_text(encoding="utf-8")
        assert "Invalid Postgres DSN" in text
        assert "Invalid Postgres DSN" in caplog.text
        assert "SECRET" not in text + caplog.text
