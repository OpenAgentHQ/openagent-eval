"""Documented environment variables are used when a setting is missing (#460)."""

from __future__ import annotations

import sys
from unittest.mock import MagicMock

import pytest

from openagent_eval.providers.embedders.mock import MockEmbedder
from openagent_eval.providers.retrievers.elasticsearch import ElasticsearchRetriever
from openagent_eval.providers.retrievers.pgvector import PGVectorRetriever
from openagent_eval.providers.retrievers.weaviate import WeaviateRetriever


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Stand in for the elasticsearch, weaviate and psycopg packages."""
    module = MagicMock()
    for name in ("elasticsearch", "weaviate", "psycopg"):
        monkeypatch.setitem(sys.modules, name, module)
    return module


def test_elasticsearch(client: MagicMock, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ELASTICSEARCH_HOSTS", "http://a:9200, http://b:9200")
    monkeypatch.setenv("ELASTICSEARCH_API_KEY", "env-key")

    ElasticsearchRetriever(index="docs")
    client.AsyncElasticsearch.assert_called_with(
        hosts=["http://a:9200", "http://b:9200"], api_key="env-key"
    )

    ElasticsearchRetriever(index="docs", hosts="http://c:9200", api_key="config-key")
    client.AsyncElasticsearch.assert_called_with(
        hosts="http://c:9200", api_key="config-key"
    )


async def test_pgvector(client: MagicMock, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://env/db")

    await PGVectorRetriever(table="docs", embedder=MockEmbedder()).retrieve("q")
    client.connect.assert_called_with("postgresql://env/db", autocommit=True)

    retriever = PGVectorRetriever(
        table="docs", embedder=MockEmbedder(), dsn="postgresql://config/db"
    )
    await retriever.retrieve("q")
    client.connect.assert_called_with("postgresql://config/db", autocommit=True)


def test_weaviate(client: MagicMock, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WEAVIATE_URL", "https://env.weaviate.cloud")
    monkeypatch.setenv("WEAVIATE_API_KEY", "env-key")

    WeaviateRetriever(collection="Article")
    connect = client.connect_to_weaviate_cloud
    assert connect.call_args.kwargs["cluster_url"] == "https://env.weaviate.cloud"
    client.auth.AuthApiKey.assert_called_with("env-key")

    WeaviateRetriever(collection="Article", url="http://config:8080", api_key="key")
    assert client.connect_to_local.call_args.kwargs["host"] == "config"
    client.auth.AuthApiKey.assert_called_with("key")
