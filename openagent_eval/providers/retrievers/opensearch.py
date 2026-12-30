"""Asynchronous keyword and vector retrieval from OpenSearch."""

from __future__ import annotations

import logging
import math
import os
from typing import TYPE_CHECKING, Any

from openagent_eval.exceptions.provider import (
    ProviderConnectionError,
    ProviderExecutionError,
)
from openagent_eval.providers.base.retriever import Retriever
from openagent_eval.providers.models import Document
from openagent_eval.providers.retrievers._scoring import minmax_normalize
from openagent_eval.providers.retrievers._urls import hidden_cause_error, split_url

if TYPE_CHECKING:
    from openagent_eval.providers.embedders.base import Embedder


class OpenSearchRetriever(Retriever):
    """Use a match query by default or embed the query locally in knn mode."""

    name = "opensearch"
    description = "OpenSearch lexical/k-NN retriever"
    SETTINGS_KEYS = frozenset(
        {"index", "hosts", "mode", "embedder", "content_field", "vector_field"}
    )

    def __init__(
        self,
        index: str,
        hosts: str | list[str] | None = None,
        mode: str = "lexical",
        embedder: Embedder | None = None,
        content_field: str = "content",
        vector_field: str = "embedding",
    ) -> None:
        if mode not in ("lexical", "knn"):
            raise ProviderConnectionError(
                "OpenSearch mode must be 'lexical' or 'knn'", provider_name=self.name
            )
        if mode == "knn" and embedder is None:
            raise ProviderConnectionError(
                "OpenSearch knn mode requires an embedder", provider_name=self.name
            )
        if not index or not content_field or (mode == "knn" and not vector_field):
            raise ProviderConnectionError(
                "OpenSearch index and field names must be non-empty",
                provider_name=self.name,
            )
        self._index = index
        self._content_field = content_field
        self._vector_field = vector_field
        self._embedder = embedder if mode == "knn" else None

        if hosts is None:
            hosts = os.getenv("OPENSEARCH_HOSTS", "http://localhost:9200").split(",")
        if isinstance(hosts, str):
            hosts = [hosts]
        urls = [host.strip() for host in hosts if host.strip()]
        if not urls:
            raise ProviderConnectionError(
                "OpenSearch requires at least one host", provider_name=self.name
            )
        for url in urls:
            split_url(url, self.name)
        self._has_credentials = any("@" in url for url in urls)

        try:
            from opensearchpy import AsyncOpenSearch
        except ImportError as exc:
            raise ImportError(
                "Install the OpenSearch client with: pip install 'openagent-eval[opensearch]'"
            ) from exc

        try:
            self._client = AsyncOpenSearch(hosts=urls)
        except Exception as exc:
            if self._has_credentials:
                raise hidden_cause_error(exc, self.name) from None
            raise ProviderConnectionError(
                "Failed to initialize OpenSearch",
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
        """Fetch the top k hits and scale their relevance scores within this result."""
        self.validate_inputs(query=query, k=k)
        try:
            clause: dict[str, Any]
            if self._embedder is None:
                clause = {"match": {self._content_field: query}}
            else:
                vector = await self._embedder.embed_query(query)
                clause = {"knn": {self._vector_field: {"vector": vector, "k": k}}}

            response = await self._client.search(
                index=self._index,
                body={"size": k, "_source": [self._content_field], "query": clause},
            )
            # Filter before scaling so a malformed hit cannot skew valid scores.
            valid_hits = []
            raw_scores = []
            hits = response["hits"]["hits"][:k]
            for hit in hits:
                if not isinstance(hit, dict):
                    continue
                source = hit.get("_source")
                if not isinstance(source, dict) or hit.get("_id") is None:
                    continue
                content = source.get(self._content_field)
                if not isinstance(content, str):
                    continue
                try:
                    score = float(hit["_score"])
                except (KeyError, TypeError, ValueError, OverflowError):
                    continue
                if not math.isfinite(score):
                    continue
                valid_hits.append((str(hit["_id"]), content, source))
                raw_scores.append(score)

            if hits and not valid_hits:
                logging.getLogger(__name__).warning(
                    "Skipped all %d OpenSearch hits. Check content_field, IDs and scores.",
                    len(hits),
                )
            scores = minmax_normalize(raw_scores)
            return [
                Document(id=doc_id, content=text, metadata=metadata, score=score)
                for (doc_id, text, metadata), score in zip(
                    valid_hits, scores, strict=True
                )
            ]
        except Exception as exc:
            if self._has_credentials:
                raise ProviderExecutionError(
                    f"OpenSearch query failed ({type(exc).__name__})",
                    provider_name=self.name,
                ) from None
            raise ProviderExecutionError(
                f"OpenSearch query failed: {exc}",
                provider_name=self.name,
                original_error=exc,
            ) from exc

    async def close(self) -> None:
        """Release the client's async connections."""
        await self._client.close()
