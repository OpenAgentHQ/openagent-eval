"""LanceDB retriever adapter for OpenAgent Eval.

Searches an existing LanceDB table, which is stored in a local folder and needs
no server. Queries are embedded locally with the configured
:class:`~openagent_eval.providers.embedders.base.Embedder`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

from openagent_eval.exceptions.provider import (
    ProviderConnectionError,
    ProviderError,
    ProviderExecutionError,
)
from openagent_eval.providers.base.retriever import Retriever
from openagent_eval.providers.models import Document
from openagent_eval.providers.retrievers._scoring import normalize_distance

if TYPE_CHECKING:
    from openagent_eval.providers.embedders.base import Embedder

_METRICS = ("cosine", "l2", "dot")

#: Column LanceDB adds to each search result.
_DISTANCE = "_distance"


class LanceDBRetriever(Retriever):
    """Dense vector retriever for an existing LanceDB table."""

    name: str = "lancedb"
    description: str = "LanceDB local vector database retriever"

    #: Setting keys accepted via ``retriever.settings``. Used by the provider
    #: factory to catch typos/unknown keys early. Note the constructor swallows
    #: unknown kwargs via ``**_``, so without this a typo would pass silently.
    SETTINGS_KEYS: frozenset[str] = frozenset(
        {
            "uri",
            "table",
            "embedder",
            "metric",
            "content_column",
            "vector_column",
            "id_column",
        }
    )

    def __init__(
        self,
        uri: str,
        table: str,
        embedder: Embedder | None = None,
        metric: str = "cosine",
        content_column: str = "content",
        vector_column: str = "vector",
        id_column: str = "id",
        **_: Any,
    ) -> None:
        """Initialize the LanceDB retriever.

        Args:
            uri: Folder that holds the LanceDB database.
            table: Table to search. It must already exist.
            embedder: Required embedder for the query vector. Use the model
                that embedded the documents in the table.
            metric: ``"cosine"`` (default), ``"l2"`` or ``"dot"``, in any case.
            content_column: Column holding the document text.
            vector_column: Column holding the embeddings.
            id_column: Column holding the document id. It may be missing.

        Raises:
            ProviderConnectionError: If no embedder is supplied.
            ProviderError: If ``metric`` is unknown.
            ImportError: If ``lancedb`` isn't installed.
        """
        if embedder is None:
            raise ProviderConnectionError(
                message="LanceDBRetriever requires an embedder (set retriever.embedder)",
                provider_name=self.name,
            )
        self._metric = str(metric).lower()
        if self._metric not in _METRICS:
            raise ProviderError(
                message=(
                    f"Unknown LanceDB metric {metric!r}. "
                    f"Accepted values: {', '.join(_METRICS)}"
                ),
                provider_name=self.name,
            )
        try:
            import lancedb
        except ImportError as exc:
            raise ImportError(
                "lancedb is required for the lancedb retriever. "
                "Install it with: pip install openagent-eval[lancedb]"
            ) from exc

        self._lancedb = lancedb
        self._uri = str(uri)
        self._table_name = table
        self._embedder = embedder
        self._content_column = content_column
        self._vector_column = vector_column
        self._id_column = id_column
        self._table: Any = None
        self._columns: list[str] = []

    async def _open_table(self) -> None:
        """Open the table on first use.

        Queries that start together may each open it, which is harmless.

        Raises:
            ProviderConnectionError: If the folder, the table or a configured
                column doesn't exist.
        """
        if self._table is not None:
            return
        uri = self._uri
        if "://" not in uri:
            # LanceDB creates a missing folder, which would hide a wrong path.
            path = Path(uri).expanduser()
            if not path.is_dir():
                raise ProviderConnectionError(
                    message=f"LanceDB folder not found: {path}",
                    provider_name=self.name,
                )
            uri = str(path)
        try:
            db = await self._lancedb.connect_async(uri)
            table = await db.open_table(self._table_name)
            columns = list((await table.schema()).names)
        except Exception as exc:
            raise ProviderConnectionError(
                message=(
                    f"Failed to open LanceDB table {self._table_name!r} in {uri}: {exc}"
                ),
                provider_name=self.name,
                original_error=exc,
            ) from exc

        for setting, column in (
            ("content_column", self._content_column),
            ("vector_column", self._vector_column),
        ):
            if column not in columns:
                raise ProviderConnectionError(
                    message=(
                        f"LanceDB table {self._table_name!r} has no column "
                        f"{column!r}. Set {setting} to one of: {', '.join(columns)}"
                    ),
                    provider_name=self.name,
                )
        # The vectors aren't needed in the results, and can be large.
        self._columns = [name for name in columns if name != self._vector_column]
        self._table = table

    async def retrieve(
        self,
        query: str,
        k: int = 5,
        *,
        ground_truth_contexts: list[str] | None = None,
    ) -> list[Document]:
        """Embed the query and search the LanceDB table."""
        self.validate_inputs(query=query, k=k)
        await self._open_table()
        try:
            vector = await self._embedder.embed_query(query)
            rows = await (
                self._table.query()
                .nearest_to(vector)
                .column(self._vector_column)
                .distance_type(self._metric)
                .select([*self._columns, _DISTANCE])
                .limit(k)
                .to_list()
            )
        except Exception as exc:
            raise ProviderExecutionError(
                message=f"LanceDB search failed: {exc}",
                provider_name=self.name,
                original_error=exc,
            ) from exc
        # Older LanceDB versions give a zero vector a NaN cosine distance. Newer
        # ones leave it out of the results.
        return [
            self._to_document(row) for row in rows if not math.isnan(row[_DISTANCE])
        ]

    def _to_document(self, row: dict[str, Any]) -> Document:
        """Convert a search result, keeping its other columns as metadata."""
        content = row.get(self._content_column)
        doc_id = row.get(self._id_column)
        used = {self._content_column, self._id_column, _DISTANCE}
        return Document(
            content="" if content is None else str(content),
            metadata={key: value for key, value in row.items() if key not in used},
            score=normalize_distance(float(row[_DISTANCE]), self._metric),
            id=None if doc_id is None else str(doc_id),
        )
