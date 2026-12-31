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
            "embedder",
            "url",
            "api_key",
            "prefer_grpc",
            "distance",
            "timeout",
            "content_field",
        }
    )

    def __init__(
        self,
        collection_name: str,
        embedder: Embedder | None = None,
        url: str | None = None,
        api_key: str | None = None,
        prefer_grpc: bool = False,
        distance: str | None = "Cosine",
        timeout: int = 5,
        content_field: str = "content",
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
                Defaults to Cosine when omitted or None.
            timeout: Qdrant client request timeout in seconds. Defaults to 5.
            content_field: Top-level payload key containing the document text.

        Raises:
            ProviderError: If the distance metric, timeout or content field is invalid.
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

        api_key = clean_api_key(api_key, self.name)
        if not isinstance(content_field, str) or not content_field.strip():
            raise ProviderError(
                message="Qdrant content_field must be a non-empty string.",
                provider_name=self.name,
            )
        self._content_field = content_field
        self._collection = collection_name
        self._embedder = embedder
        metric = "cosine" if distance is None else str(distance).lower()
        if metric not in _SCORE_SPACES:
            raise ProviderError(
                message=(
                    f"Unknown Qdrant distance {distance!r}. "
                    "Choose Cosine, Dot, Euclid or Manhattan."
                ),
                provider_name=self.name,
            )
        self._score_space = _SCORE_SPACES[metric]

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

    async def retrieve(
        self,
        query: str,
        k: int = 5,
        *,
        ground_truth_contexts: list[str] | None = None,
    ) -> list[Document]:
        """Embed the query and search the Qdrant collection."""
        self.validate_inputs(query=query, k=k)
        try:
            vector = await self._embedder.embed_query(query)
            # ``search`` was removed from qdrant-client; ``query_points``
            # replaces it and returns the hits under ``.points``.
            response = await asyncio.to_thread(
                self._client.query_points,
                collection_name=self._collection,
                query=vector,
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
            content = payload.get(self._content_field)
            if not isinstance(content, str):
                raise ProviderExecutionError(
                    message=(
                        f"Qdrant point {hit.id} must have a top-level payload field "
                        f"{self._content_field!r} containing a string. "
                        "Check retriever.settings.content_field."
                    ),
                    provider_name=self.name,
                )
            documents.append(
                Document(
                    content=content,
                    metadata={
                        k: v for k, v in payload.items() if k != self._content_field
                    },
                    score=normalize_distance(float(hit.score), space=self._score_space),
                    id=str(hit.id),
                )
            )
        return documents
