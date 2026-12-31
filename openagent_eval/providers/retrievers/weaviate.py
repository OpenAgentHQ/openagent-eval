"""Weaviate retriever adapter for OpenAgent Eval.

Performs near-vector or near-text search against a Weaviate collection. Weaviate can
embed the query server-side (when the collection uses a ``text2vec`` module),
so an embedder is optional here; if one is supplied it is used to embed the
query locally instead. Scores come from Weaviate ``certainty`` (already in
``[0, 1]``) when available. Otherwise scores follow result rank.
"""

from __future__ import annotations

import asyncio
import os
from typing import TYPE_CHECKING, Any

from openagent_eval.exceptions.provider import (
    ProviderConnectionError,
    ProviderExecutionError,
)
from openagent_eval.providers._api_keys import clean_api_key
from openagent_eval.providers.base.retriever import Retriever
from openagent_eval.providers.models import Document
from openagent_eval.providers.retrievers._scoring import rank_based_normalize
from openagent_eval.providers.retrievers._urls import hidden_cause_error, split_url

if TYPE_CHECKING:
    from openagent_eval.providers.embedders.base import Embedder


class WeaviateRetriever(Retriever):
    """Weaviate retriever (near-text / near-vector search)."""

    name: str = "weaviate"
    description: str = "Weaviate vector database retriever"

    #: Setting keys accepted via ``retriever.settings``. Used by the provider
    #: factory to catch typos/unknown keys early. Note the constructor swallows
    #: unknown kwargs via ``**_``, so without this a typo would pass silently.
    SETTINGS_KEYS: frozenset[str] = frozenset(
        {"collection", "embedder", "url", "api_key"}
    )

    def __init__(
        self,
        collection: str,
        embedder: Embedder | None = None,
        url: str | None = None,
        api_key: str | None = None,
        **_: Any,
    ) -> None:
        """Initialize the Weaviate retriever.

        Args:
            collection: Weaviate collection (class) name.
            embedder: Optional local embedder; if omitted, Weaviate embeds the
                query server-side via its configured vectorizer.
            url: Weaviate REST URL (omit to read ``WEAVIATE_URL`` env).
            api_key: Weaviate API key (omit to read ``WEAVIATE_API_KEY`` env).
        """
        url = url or os.environ.get("WEAVIATE_URL")
        api_key = clean_api_key(
            api_key or os.environ.get("WEAVIATE_API_KEY"), self.name
        )
        self._collection = collection
        self._embedder = embedder

        try:
            import weaviate
        except ImportError as exc:  # pragma: no cover - depends on installed dep
            raise ImportError(
                "weaviate-client is required for the weaviate retriever. "
                "Install it with: pip install openagent-eval[weaviate]"
            ) from exc

        address = url or "localhost"
        endpoint = split_url(address, self.name)
        host = endpoint.hostname
        try:
            # Plain http addresses, such as a Docker service name, are
            # self-hosted too; Weaviate Cloud is always served over https.
            if host in {"localhost", "127.0.0.1", "::1"} or (
                endpoint.scheme == "http" and host
            ):
                self._client = weaviate.connect_to_local(
                    host=host,
                    port=endpoint.port if endpoint.port is not None else 8080,
                    auth_credentials=weaviate.auth.AuthApiKey(api_key)
                    if api_key
                    else None,
                )
            else:
                self._client = weaviate.connect_to_weaviate_cloud(
                    cluster_url=address,
                    auth_credentials=weaviate.auth.AuthApiKey(
                        self._require_cloud_api_key(api_key)
                    ),
                )
        except ProviderConnectionError:
            raise
        except Exception as exc:
            if "@" in address:
                raise hidden_cause_error(exc, self.name) from None
            raise ProviderConnectionError(
                message=f"Failed to connect to Weaviate: {exc}",
                provider_name=self.name,
                original_error=exc,
            ) from exc

    def _require_cloud_api_key(self, api_key: str | None) -> str:
        """Return the API key that Weaviate Cloud requires, or raise."""
        if not api_key:
            raise ProviderConnectionError(
                message=(
                    "Weaviate Cloud requires an api_key in retriever.settings "
                    "or the WEAVIATE_API_KEY environment variable"
                ),
                provider_name=self.name,
            )
        return api_key

    async def retrieve(
        self,
        query: str,
        k: int = 5,
        *,
        ground_truth_contexts: list[str] | None = None,
    ) -> list[Document]:
        """Search the Weaviate collection using a local vector or server-side text embedding."""
        self.validate_inputs(query=query, k=k)

        def query_objects(vector: list[float] | None) -> list[Any]:
            collection = self._client.collections.get(self._collection)
            # Weaviate returns no metadata unless asked, so request certainty.
            if vector is None:
                response = collection.query.near_text(
                    query=query, limit=k, return_metadata=["certainty"]
                )
            else:
                response = collection.query.near_vector(
                    near_vector=vector, limit=k, return_metadata=["certainty"]
                )
            return response.objects

        try:
            vector = None
            if self._embedder is not None:
                vector = await self._embedder.embed_query(query)
                if not vector:
                    raise ValueError("Configured embedder returned no query vector")
            objects = await asyncio.to_thread(query_objects, vector)
        except Exception as exc:
            raise ProviderExecutionError(
                message=f"Weaviate query failed: {exc}",
                provider_name=self.name,
                original_error=exc,
            ) from exc

        documents: list[Document] = []
        for obj, rank_score in zip(
            objects, rank_based_normalize(len(objects)), strict=True
        ):
            props = obj.properties or {}
            certainty = getattr(getattr(obj, "metadata", None), "certainty", None)
            documents.append(
                Document(
                    content=str(props.get("content", "")),
                    metadata={k: v for k, v in props.items() if k != "content"},
                    score=rank_score
                    if certainty is None
                    else max(0.0, min(1.0, certainty)),
                    id=str(obj.uuid),
                )
            )
        return documents
