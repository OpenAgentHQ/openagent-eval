"""Qdrant retriever adapter for OpenAgent Eval.

Connects to a Qdrant vector store (gRPC/REST URL or Qdrant Cloud) and performs
similarity search. Documents/queries are embedded
locally with the configured
:class:`~openagent_eval.providers.embedders.base.Embedder`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from openagent_eval.exceptions.provider import (
    ProviderConnectionError,
    ProviderExecutionError,
)
from openagent_eval.providers._api_keys import clean_api_key
from openagent_eval.providers.base.retriever import Retriever
from openagent_eval.providers.models import Document
from openagent_eval.providers.retrievers._scoring import normalize_distance

if TYPE_CHECKING:
    from openagent_eval.providers.embedders.base import Embedder


class QdrantRetriever(Retriever):
    """Qdrant-backed dense vector retriever."""

    name: str = "qdrant"
    description: str = "Qdrant vector database retriever"

    #: Setting keys accepted via ``retriever.settings``. Used by the provider
    #: factory to catch typos/unknown keys early. Note the constructor swallows
    #: unknown kwargs via ``**_``, so without this a typo would pass silently.
    SETTINGS_KEYS: frozenset[str] = frozenset(
        {"collection_name", "embedder", "url", "api_key", "prefer_grpc", "distance"}
    )

    def __init__(
        self,
        collection_name: str,
        embedder: Embedder | None = None,
        url: str | None = None,
        api_key: str | None = None,
        prefer_grpc: bool = False,
        distance: str = "Cosine",
        **_: Any,
    ) -> None:
        """Initialize the Qdrant retriever.

        Args:
            collection_name: Qdrant collection to query.
            embedder: Required embedder for query/document vectors.
            url: Qdrant URL (omit to connect to ``http://localhost:6333``).
            api_key: API key for Qdrant Cloud.
            prefer_grpc: Use gRPC transport.
            distance: Metric of the existing collection (Cosine/Dot/Euclid/Manhattan).
        """
        if embedder is None:
            raise ProviderConnectionError(
                message="QdrantRetriever requires an embedder (set retriever.embedder)",
                provider_name=self.name,
            )
        api_key = clean_api_key(api_key, self.name)
        self._collection = collection_name
        self._embedder = embedder
        self._distance = distance

        try:
            from qdrant_client import QdrantClient
        except ImportError as exc:  # pragma: no cover - depends on installed dep
            raise ImportError(
                "qdrant-client is required for the qdrant retriever. "
                "Install it with: pip install openagent-eval[qdrant]"
            ) from exc

        try:
            self._client = QdrantClient(
                url=url, api_key=api_key, prefer_grpc=prefer_grpc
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
            hits = self._client.query_points(
                collection_name=self._collection,
                query=vector,
                limit=k,
                with_payload=True,
            ).points
        except Exception as exc:
            raise ProviderExecutionError(
                message=f"Qdrant search failed: {exc}",
                provider_name=self.name,
                original_error=exc,
            ) from exc

        # Euclid and Manhattan are unbounded distances. Qdrant already returns
        # a higher-is-better similarity for Cosine and Dot.
        space = (
            "l2" if self._distance.lower() in ("euclid", "manhattan") else "similarity"
        )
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
