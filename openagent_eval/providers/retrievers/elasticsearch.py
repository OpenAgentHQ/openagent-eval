"""Elasticsearch retriever adapter for OpenAgent Eval.

Supports both lexical (``multi_match`` on ``content``) and kNN vector search.
Lexical ``_score`` values are unbounded, so they are min-max normalized into
``[0, 1]``. For kNN, the configured
:class:`~openagent_eval.providers.embedders.base.Embedder` supplies the query
vector.
"""

from __future__ import annotations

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


def _hosts_from_env() -> list[str] | None:
    """Return the comma-separated ``ELASTICSEARCH_HOSTS``, or None if unset."""
    value = os.environ.get("ELASTICSEARCH_HOSTS", "")
    return [host.strip() for host in value.split(",") if host.strip()] or None


def _host_urls(hosts: str | list[str] | None) -> list[str]:
    """Return the hosts given as URLs. The client also accepts dictionaries."""
    listed = [hosts] if isinstance(hosts, str) else hosts or []
    return [host for host in listed if isinstance(host, str)]


class ElasticsearchRetriever(Retriever):
    """Elasticsearch retriever (lexical or kNN)."""

    name: str = "elasticsearch"
    description: str = "Elasticsearch lexical/kNN retriever"

    #: Setting keys accepted via ``retriever.settings``. Used by the provider
    #: factory to catch typos/unknown keys early. Note the constructor swallows
    #: unknown kwargs via ``**_``, so without this a typo would pass silently.
    SETTINGS_KEYS: frozenset[str] = frozenset(
        {
            "index",
            "embedder",
            "hosts",
            "api_key",
            "vector_field",
            "content_field",
            "mode",
        }
    )

    def __init__(
        self,
        index: str,
        embedder: Embedder | None = None,
        hosts: str | list[str] | None = None,
        api_key: str | None = None,
        vector_field: str | None = None,
        content_field: str = "content",
        mode: str = "lexical",
        **_: Any,
    ) -> None:
        """Initialize the Elasticsearch retriever.

        Args:
            index: Elasticsearch index name.
            embedder: Required only for ``mode="knn"``.
            hosts: ES host(s) (or ``ELASTICSEARCH_HOSTS`` env).
            api_key: ES API key (or ``ELASTICSEARCH_API_KEY`` env, unless
                ``hosts`` contains credentials).
            vector_field: Field holding the dense vector (knn mode).
            content_field: Field holding document text.
            mode: ``"lexical"`` (default, BM25) or ``"knn"``.
        """
        self._index = index
        self._embedder = embedder
        self._vector_field = vector_field
        self._content_field = content_field
        self._mode = mode
        if mode == "knn" and embedder is None:
            raise ProviderConnectionError(
                message="ElasticsearchRetriever in knn mode requires an embedder",
                provider_name=self.name,
            )

        try:
            from elasticsearch import AsyncElasticsearch
        except ImportError as exc:  # pragma: no cover - depends on installed dep
            raise ImportError(
                "elasticsearch is required for the elasticsearch retriever. "
                "Install it with: pip install openagent-eval[elasticsearch]"
            ) from exc

        # The client prefers a key over credentials in a URL, so the environment
        # key would override the ones in the config.
        if not api_key and not any("@" in url for url in _host_urls(hosts)):
            api_key = os.environ.get("ELASTICSEARCH_API_KEY")
        hosts = hosts or _hosts_from_env()
        urls = _host_urls(hosts)
        for url in urls:
            split_url(url, self.name)

        try:
            self._client = AsyncElasticsearch(
                hosts=hosts,
                api_key=api_key,
            )
        except Exception as exc:
            if any("@" in url for url in urls):
                raise hidden_cause_error(exc, self.name) from None
            raise ProviderConnectionError(
                message=f"Failed to connect to Elasticsearch: {exc}",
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
        """Run a lexical or kNN search and normalize scores."""
        self.validate_inputs(query=query, k=k)
        try:
            body: dict[str, Any]
            if self._mode == "knn":
                if self._embedder is None:
                    raise ProviderConnectionError(
                        message="ElasticsearchRetriever in knn mode requires an embedder",
                        provider_name=self.name,
                    )
                vector = await self._embedder.embed_query(query)
                body = {
                    "knn": {
                        "field": self._vector_field,
                        "query_vector": vector,
                        "k": k,
                        "num_candidates": max(50, k * 10),
                    },
                    # Without it, Elasticsearch returns at most 10 hits.
                    "size": k,
                    "_source": [self._content_field],
                }
            else:
                body = {
                    "query": {
                        "multi_match": {
                            "query": query,
                            "fields": [self._content_field],
                        }
                    },
                    "size": k,
                    "_source": [self._content_field],
                }
            resp = await self._client.search(index=self._index, **body)
        except Exception as exc:
            raise ProviderExecutionError(
                message=f"Elasticsearch query failed: {exc}",
                provider_name=self.name,
                original_error=exc,
            ) from exc

        hits = resp.get("hits", {}).get("hits", [])
        if not hits:
            return []

        raw_scores = [float(hit.get("_score", 0.0)) for hit in hits]
        norm = minmax_normalize(raw_scores)

        documents: list[Document] = []
        for hit, score in zip(hits, norm, strict=False):
            source = hit.get("_source", {})
            documents.append(
                Document(
                    content=str(source.get(self._content_field, "")),
                    metadata=source,
                    score=score,
                    id=hit.get("_id"),
                )
            )
        return documents

    async def close(self) -> None:
        """Close the underlying async Elasticsearch client."""
        await self._client.close()
