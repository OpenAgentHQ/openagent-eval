"""Qdrant retriever adapter for OpenAgent Eval.

Connects to a Qdrant vector store (gRPC/REST URL or Qdrant Cloud) and performs
similarity search. Documents/queries are embedded
locally with the configured
:class:`~openagent_eval.providers.embedders.base.Embedder`.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from openagent_eval.exceptions.provider import (
    ProviderConnectionError,
    ProviderError,
    ProviderExecutionError,
)
from openagent_eval.providers._api_keys import clean_api_key
from openagent_eval.providers.base.retriever import Retriever
from openagent_eval.providers.models import Document
from openagent_eval.providers.retrievers._scoring import normalize_distance

if TYPE_CHECKING:
    from openagent_eval.providers.embedders.base import Embedder


# Euclid and Manhattan return unbounded distances. Cosine and Dot already
# return higher-is-better similarities.
_SCORE_SPACES = {
    "cosine": "similarity",
    "dot": "similarity",
    "euclid": "l2",
    "manhattan": "l2",
}


class QdrantRetriever(Retriever):
    """Qdrant-backed dense vector retriever."""

    name: str = "qdrant"
    description: str = "Qdrant vector database retriever"

    #: Setting keys accepted via ``retriever.settings``. Used by the provider
    #: factory to catch typos/unknown keys early. Note the constructor swallows
    #: unknown kwargs via ``**_``, so without this a typo would pass silently.
    SETTINGS_KEYS: frozenset[str] = frozenset(
        {
            "collection_name",
            "vector_name",
            "embedder",
            "url",
            "api_key",
            "prefer_grpc",
            "distance",
            "timeout",
        }
    )

    def __init__(
        self,
        collection_name: str,
        embedder: Embedder | None = None,
        url: str | None = None,
        api_key: str | None = None,
        prefer_grpc: bool = False,
        distance: str | None = None,
        timeout: int = 5,
        vector_name: str | None = None,
        **_: Any,
    ) -> None:
        """Initialize the Qdrant retriever.

        Args:
            collection_name: Qdrant collection to query.
            embedder: Required embedder for query/document vectors.
            url: Qdrant URL (omit to connect to ``http://localhost:6333``).
            api_key: API key for Qdrant Cloud.
            prefer_grpc: Use gRPC transport.
            distance: Metric of the existing collection, case-insensitive.
                Defaults to Cosine for unnamed vectors. For named vectors,
                infer the distance and check any explicit setting.
            timeout: Qdrant client request timeout in seconds. Defaults to 5.
            vector_name: Exact name of the dense vector to query.

        Raises:
            ProviderError: If the distance, vector name or timeout is invalid.
        """
        if embedder is None:
            raise ProviderConnectionError(
                message="QdrantRetriever requires an embedder (set retriever.embedder)",
                provider_name=self.name,
            )
        if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0:
            raise ProviderError(
                message="Qdrant timeout must be a positive integer number of seconds",
                provider_name=self.name,
            )

        if vector_name is not None and (
            not isinstance(vector_name, str) or not vector_name.strip()
        ):
            raise ProviderError(
                message="Qdrant vector_name must be a non-blank string or None",
                provider_name=self.name,
            )
        api_key = clean_api_key(api_key, self.name)
        self._collection = collection_name
        self._embedder = embedder
        metric = str(distance).lower() if distance is not None else None
        if metric is not None and metric not in _SCORE_SPACES:
            raise ProviderError(
                message=(
                    f"Unknown Qdrant distance {distance!r}. "
                    "Choose Cosine, Dot, Euclid or Manhattan."
                ),
                provider_name=self.name,
            )
        self._vector_name = vector_name
        self._distance = metric
        self._score_space = (
            _SCORE_SPACES[metric or "cosine"] if vector_name is None else None
        )
        self._distance_lock = asyncio.Lock()

        try:
            from qdrant_client import QdrantClient
        except ImportError as exc:  # pragma: no cover - depends on installed dep
            raise ImportError(
                "qdrant-client is required for the qdrant retriever. "
                "Install it with: pip install openagent-eval[qdrant]"
            ) from exc

        try:
            self._client = QdrantClient(
                url=url,
                api_key=api_key,
                prefer_grpc=prefer_grpc,
                timeout=timeout,
            )
        except Exception as exc:
            raise ProviderConnectionError(
                message=f"Failed to connect to Qdrant: {exc}",
                provider_name=self.name,
                original_error=exc,
            ) from exc

    async def _named_score_space(self) -> str:
        """Cache only a successful lookup, including for concurrent first queries."""
        async with self._distance_lock:
            if self._score_space is not None:
                return self._score_space
            try:
                info = await asyncio.to_thread(
                    self._client.get_collection, collection_name=self._collection
                )
            except Exception as exc:
                raise ProviderConnectionError(
                    message=f"Could not read Qdrant collection metadata: {exc}",
                    provider_name=self.name,
                    original_error=exc,
                ) from exc

            vectors = info.config.params.vectors
            name = self._vector_name
            if not isinstance(vectors, dict) or name not in vectors:
                raise ProviderError(
                    message=f"No dense vector {name!r} in Qdrant collection {self._collection!r}. Check vector_name.",
                    provider_name=self.name,
                )
            distance = vectors[name].distance.value
            metric = distance.lower()
            if metric not in _SCORE_SPACES or self._distance not in (None, metric):
                raise ProviderError(
                    message=f"Qdrant vector {name!r} uses {distance}. Check the distance setting.",
                    provider_name=self.name,
                )
            self._score_space = _SCORE_SPACES[metric]
            return self._score_space

    async def retrieve(
        self,
        query: str,
        k: int = 5,
        *,
        ground_truth_contexts: list[str] | None = None,
    ) -> list[Document]:
        """Embed the query and search the Qdrant collection."""
        self.validate_inputs(query=query, k=k)
        space = self._score_space
        if space is None:
            space = await self._named_score_space()
        try:
            vector = await self._embedder.embed_query(query)
            # ``search`` was removed from qdrant-client; ``query_points``
            # replaces it and returns the hits under ``.points``.
            response = await asyncio.to_thread(
                self._client.query_points,
                collection_name=self._collection,
                query=vector,
                using=self._vector_name,
                limit=k,
                with_payload=True,
            )
            hits = response.points
        except Exception as exc:
            raise ProviderExecutionError(
                message=f"Qdrant search failed: {exc}",
                provider_name=self.name,
                original_error=exc,
            ) from exc

        documents: list[Document] = []
        for hit in hits:
            payload = hit.payload or {}
            documents.append(
                Document(
                    content=str(payload.get("content", "")),
                    metadata={k: v for k, v in payload.items() if k != "content"},
                    score=normalize_distance(float(hit.score), space=space),
                    id=str(hit.id),
                )
            )
        return documents
