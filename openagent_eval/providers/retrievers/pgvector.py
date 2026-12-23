"""pgvector retriever adapter for OpenAgent Eval.

Queries a Postgres table with the ``pgvector`` extension using cosine (or L2)
similarity. Documents/queries are embedded locally with the configured
:class:`~openagent_eval.providers.embedders.base.Embedder`.
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import threading
from typing import TYPE_CHECKING, Any

from openagent_eval.exceptions.provider import (
    ProviderConnectionError,
    ProviderExecutionError,
)
from openagent_eval.providers.base.retriever import Retriever
from openagent_eval.providers.models import Document

if TYPE_CHECKING:
    from openagent_eval.providers.embedders.base import Embedder


class PGVectorRetriever(Retriever):
    """Postgres + pgvector retriever."""

    name: str = "pgvector"
    description: str = "PostgreSQL pgvector retriever"

    #: Setting keys accepted via ``retriever.settings``. Used by the provider
    #: factory to catch typos/unknown keys early. Note the constructor swallows
    #: unknown kwargs via ``**_``, so without this a typo would pass silently.
    SETTINGS_KEYS: frozenset[str] = frozenset(
        {"table", "embedder", "dsn", "content_column", "embedding_column", "metric"}
    )

    def __init__(
        self,
        table: str,
        embedder: Embedder | None = None,
        dsn: str | None = None,
        content_column: str = "content",
        embedding_column: str = "embedding",
        metric: str = "cosine",
        **_: Any,
    ) -> None:
        """Initialize the pgvector retriever.

        Args:
            table: Table (or view) containing the embeddings.
            embedder: Required embedder for the query vector.
            dsn: Postgres DSN (or ``DATABASE_URL`` env).
            content_column: Column holding document text.
            embedding_column: Column holding the ``vector``.
            metric: ``"cosine"`` (default) or ``"l2"``.
        """
        if embedder is None:
            raise ProviderConnectionError(
                message="PGVectorRetriever requires an embedder (set retriever.embedder)",
                provider_name=self.name,
            )
        self._table = table
        self._embedder = embedder
        self._dsn = dsn or os.environ.get("DATABASE_URL")
        self._content_column = content_column
        self._embedding_column = embedding_column
        self._metric = metric
        # psycopg's async connection can't run on Windows' default event loop, so
        # a blocking connection is used from worker threads instead.
        self._conn: Any = None
        self._lock = threading.Lock()

        try:
            if (
                importlib.util.find_spec("psycopg") is None
            ):  # pragma: no cover - depends on installed dep
                raise ImportError(
                    "psycopg + pgvector are required for the pgvector retriever. "
                    "Install it with: pip install openagent-eval[pgvector]"
                )
        except ValueError:  # pragma: no cover - mocked module in tests
            # importlib.util.find_spec raises ValueError for mocked modules
            # (e.g., in tests where psycopg is patched into sys.modules)
            pass

    def _connect(self) -> None:
        """Open the Postgres connection if needed. The caller holds the lock."""
        if self._conn is not None:
            return
        import psycopg

        try:
            # An empty conninfo lets libpq read the PG* environment variables.
            self._conn = psycopg.connect(self._dsn or "", autocommit=True)
        except Exception as exc:
            raise ProviderConnectionError(
                message=f"Failed to connect to Postgres: {exc}",
                provider_name=self.name,
                original_error=exc,
            ) from exc

    def _fetch_rows(self, sql: str, params: tuple[Any, ...]) -> list[Any]:
        """Connect if needed and run one query. Runs in a worker thread."""
        # One lock acquisition, so close() can't run between the two steps.
        with self._lock:
            self._connect()
            with self._conn.cursor() as cur:
                cur.execute(sql, params)
                return list(cur.fetchall())

    def _close(self) -> None:
        """Close the connection after any running query. Runs in a worker thread."""
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    async def retrieve(
        self,
        query: str,
        k: int = 5,
        *,
        ground_truth_contexts: list[str] | None = None,
    ) -> list[Document]:
        """Embed the query and run a similarity SQL query."""
        self.validate_inputs(query=query, k=k)

        try:
            vector = await self._embedder.embed_query(query)
            vec_literal = "[" + ",".join(f"{v:.8f}" for v in vector) + "]"

            if self._metric == "l2":
                sql = (
                    f"SELECT {self._content_column}, "
                    f"{self._embedding_column} <-> %s::vector AS dist "
                    f"FROM {self._table} "
                    f"ORDER BY {self._embedding_column} <-> %s::vector LIMIT %s"
                )
                params: tuple[Any, ...] = (vec_literal, vec_literal, k)
            else:
                sql = (
                    f"SELECT {self._content_column}, "
                    f"1 - ({self._embedding_column} <=> %s::vector) AS score "
                    f"FROM {self._table} "
                    f"ORDER BY {self._embedding_column} <=> %s::vector LIMIT %s"
                )
                params = (vec_literal, vec_literal, k)

            rows = await asyncio.to_thread(self._fetch_rows, sql, params)
        except ProviderConnectionError:
            raise
        except Exception as exc:
            raise ProviderExecutionError(
                message=f"pgvector query failed: {exc}",
                provider_name=self.name,
                original_error=exc,
            ) from exc

        documents: list[Document] = []
        for row in rows:
            content = row[0]
            if self._metric == "l2":
                score = max(0.0, 1.0 - float(row[1]))
            else:
                score = float(row[1])
            documents.append(
                Document(
                    content=str(content),
                    metadata={},
                    score=max(0.0, min(1.0, score)),
                    id=None,
                )
            )
        return documents

    async def close(self) -> None:
        """Close the connection if open, waiting for a running query."""
        await asyncio.to_thread(self._close)
