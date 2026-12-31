"""Unit tests for the Weaviate retriever with a mocked client.

A fake ``weaviate`` module stands in for weaviate-client, so these tests run
without the ``weaviate`` extra and make no network calls.
"""

from __future__ import annotations

import asyncio
import sys
import types
import uuid
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from openagent_eval.config.models import EmbedderConfig, RetrieverConfig
from openagent_eval.exceptions.provider import (
    ProviderConnectionError,
    ProviderExecutionError,
)
from openagent_eval.providers.factory import get_embedder, get_retriever
from openagent_eval.providers.retrievers.weaviate import WeaviateRetriever


@pytest.fixture(autouse=True)
def _no_weaviate_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep a developer's environment variables out of these tests."""
    monkeypatch.delenv("WEAVIATE_URL", raising=False)
    monkeypatch.delenv("WEAVIATE_API_KEY", raising=False)


@pytest.fixture
def fake_weaviate(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """Install a fake ``weaviate`` module whose connect calls return a mock."""
    module = types.ModuleType("weaviate")
    client = MagicMock(name="client")
    module.connect_to_local = MagicMock(return_value=client)  # type: ignore[attr-defined]
    module.connect_to_weaviate_cloud = MagicMock(return_value=client)  # type: ignore[attr-defined]
    module.auth = SimpleNamespace(AuthApiKey=lambda key: ("api-key", key))  # type: ignore[attr-defined]
    module.client = client  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "weaviate", module)
    return module


def _obj(content: str, certainty: float | None, **props: Any) -> SimpleNamespace:
    return SimpleNamespace(
        uuid=uuid.uuid4(),
        properties={"content": content, **props},
        metadata=SimpleNamespace(certainty=certainty),
    )


def _query(client: MagicMock) -> MagicMock:
    return client.collections.get.return_value.query.near_text


def test_search_returns_documents_scored_by_certainty(fake_weaviate: Any) -> None:
    near_text = _query(fake_weaviate.client)
    near_text.return_value = SimpleNamespace(
        objects=[_obj("Paris is in France.", 0.91, source="atlas"), _obj("Nile", 0.4)]
    )
    retriever = WeaviateRetriever(collection="Docs")

    docs = asyncio.run(retriever.retrieve("capital of France", k=2))

    fake_weaviate.client.collections.get.assert_called_once_with("Docs")
    fake_weaviate.client.collections.get.return_value.query.near_vector.assert_not_called()
    near_text.assert_called_once_with(
        query="capital of France", limit=2, return_metadata=["certainty"]
    )
    assert [doc.content for doc in docs] == ["Paris is in France.", "Nile"]
    assert [doc.score for doc in docs] == [0.91, 0.4]
    assert docs[0].metadata == {"source": "atlas"}
    assert docs[0].id == str(near_text.return_value.objects[0].uuid)
    assert docs[0].id != docs[1].id


@pytest.mark.parametrize(("certainty", "score"), [(0.0, 0.0), (1.5, 1.0), (-0.2, 0.0)])
def test_score_is_clamped_to_unit_range(
    fake_weaviate: Any, certainty: float | None, score: float
) -> None:
    _query(fake_weaviate.client).return_value = SimpleNamespace(
        objects=[_obj("text", certainty)]
    )

    docs = asyncio.run(WeaviateRetriever(collection="Docs").retrieve("q", k=1))

    assert docs[0].score == score


def test_object_without_properties_becomes_empty_document(fake_weaviate: Any) -> None:
    obj = SimpleNamespace(uuid="id-1", properties=None, metadata=None)
    _query(fake_weaviate.client).return_value = SimpleNamespace(objects=[obj])

    docs = asyncio.run(WeaviateRetriever(collection="Docs").retrieve("q", k=1))

    assert (docs[0].content, docs[0].metadata, docs[0].score) == ("", {}, 1.0)


def test_non_cosine_results_without_certainty_keep_rank_scores(
    fake_weaviate: Any,
) -> None:
    _query(fake_weaviate.client).return_value = SimpleNamespace(
        objects=[_obj("first", None), _obj("second", None)]
    )

    docs = asyncio.run(WeaviateRetriever(collection="Docs").retrieve("q", k=2))

    assert [(doc.content, doc.score) for doc in docs] == [
        ("first", 1.0),
        ("second", 0.5),
    ]


def test_empty_result_returns_no_documents(fake_weaviate: Any) -> None:
    _query(fake_weaviate.client).return_value = SimpleNamespace(objects=[])

    assert asyncio.run(WeaviateRetriever(collection="Docs").retrieve("q", k=3)) == []


def test_client_error_becomes_provider_execution_error(fake_weaviate: Any) -> None:
    _query(fake_weaviate.client).side_effect = RuntimeError("collection missing")

    with pytest.raises(ProviderExecutionError, match="Weaviate query failed"):
        asyncio.run(WeaviateRetriever(collection="Docs").retrieve("q", k=1))


def test_local_url_connects_locally_with_api_key(fake_weaviate: Any) -> None:
    WeaviateRetriever(collection="Docs", url="http://localhost:8090", api_key="k1")

    fake_weaviate.connect_to_local.assert_called_once_with(
        host="localhost", port=8090, auth_credentials=("api-key", "k1")
    )


def test_cloud_url_connects_to_weaviate_cloud(fake_weaviate: Any) -> None:
    WeaviateRetriever(collection="Docs", url="https://x.weaviate.cloud", api_key="k2")

    fake_weaviate.connect_to_weaviate_cloud.assert_called_once_with(
        cluster_url="https://x.weaviate.cloud", auth_credentials=("api-key", "k2")
    )


def test_cloud_url_without_api_key_is_rejected(fake_weaviate: Any) -> None:
    with pytest.raises(ProviderConnectionError, match="requires an api_key"):
        WeaviateRetriever(collection="Docs", url="https://x.weaviate.cloud")

    fake_weaviate.connect_to_weaviate_cloud.assert_not_called()


def test_connection_failure_becomes_provider_connection_error(
    fake_weaviate: Any,
) -> None:
    fake_weaviate.connect_to_local.side_effect = OSError("connection refused")

    with pytest.raises(ProviderConnectionError, match="Failed to connect"):
        WeaviateRetriever(collection="Docs")


def test_invalid_k_is_rejected_before_querying(fake_weaviate: Any) -> None:
    retriever = WeaviateRetriever(collection="Docs")

    with pytest.raises(ValueError, match="k must be positive"):
        asyncio.run(retriever.retrieve("q", k=0))

    _query(fake_weaviate.client).assert_not_called()


@pytest.mark.parametrize(
    ("url", "host", "port"),
    [
        ("http://127.0.0.1:9090", "127.0.0.1", 9090),
        ("http://weaviate:8080", "weaviate", 8080),
        ("localhost", "localhost", 8080),
    ],
)
def test_self_hosted_urls_connect_locally(
    fake_weaviate: Any, url: str, host: str, port: int
) -> None:
    WeaviateRetriever(collection="Docs", url=url)

    fake_weaviate.connect_to_local.assert_called_once_with(
        host=host, port=port, auth_credentials=None
    )
    fake_weaviate.connect_to_weaviate_cloud.assert_not_called()


def test_configured_embedder_searches_by_vector(fake_weaviate: Any) -> None:
    config = EmbedderConfig(provider="mock", model="mock", settings={"dimension": 4})
    retriever = get_retriever(
        RetrieverConfig(
            provider="weaviate", settings={"collection": "Docs"}, embedder=config
        )
    )
    search = fake_weaviate.client.collections.get.return_value.query
    search.near_text.side_effect = RuntimeError("no vectorizer configured")
    search.near_vector.return_value = SimpleNamespace(
        objects=[_obj("Paris", 0.83, source="atlas")]
    )

    docs = asyncio.run(retriever.retrieve("capital of France", k=2))

    vector = asyncio.run(get_embedder(config).embed_query("capital of France"))
    search.near_vector.assert_called_once_with(
        near_vector=vector, limit=2, return_metadata=["certainty"]
    )
    search.near_text.assert_not_called()
    assert docs[0].content == "Paris"
    assert docs[0].metadata == {"source": "atlas"}
    assert docs[0].score == 0.83


def test_embedding_failure_does_not_send_text(fake_weaviate: Any) -> None:
    embedder = AsyncMock()
    embedder.embed_query.side_effect = RuntimeError("model unavailable")
    retriever = WeaviateRetriever(collection="Docs", embedder=embedder)

    with pytest.raises(ProviderExecutionError, match="model unavailable"):
        asyncio.run(retriever.retrieve("private query"))

    embedder.embed_query.assert_awaited_once_with("private query")
    fake_weaviate.client.collections.get.assert_not_called()


@pytest.mark.parametrize("vector", [None, []])
def test_missing_vector_does_not_fall_back_to_text(
    fake_weaviate: Any, vector: list[float] | None
) -> None:
    embedder = AsyncMock()
    embedder.embed_query.return_value = vector
    retriever = WeaviateRetriever(collection="Docs", embedder=embedder)

    with pytest.raises(ProviderExecutionError, match="no query vector"):
        asyncio.run(retriever.retrieve("private query"))

    fake_weaviate.client.collections.get.assert_not_called()
