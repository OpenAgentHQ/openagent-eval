"""OpenSearch adapter tests without a cluster or optional client package."""

from __future__ import annotations

import sys
from unittest.mock import AsyncMock, MagicMock

import pytest

from openagent_eval.config.models import EmbedderConfig, RetrieverConfig
from openagent_eval.exceptions.provider import (
    ProviderConnectionError,
    ProviderExecutionError,
)
from openagent_eval.providers.embedders.mock import MockEmbedder
from openagent_eval.providers.factory import get_retriever
from openagent_eval.providers.retrievers import OpenSearchRetriever


@pytest.fixture
def client_factory(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    monkeypatch.delenv("OPENSEARCH_HOSTS", raising=False)
    sdk = MagicMock()
    sdk.AsyncOpenSearch.return_value = AsyncMock()
    monkeypatch.setitem(sys.modules, "opensearchpy", sdk)
    return sdk.AsyncOpenSearch


@pytest.mark.parametrize("mode", ["lexical", "knn"])
async def test_search_through_factory(client_factory, mode, caplog):
    client = client_factory.return_value
    client.search.return_value = {
        "hits": {
            "hits": [
                {"_id": str(i), "_score": score, "_source": {"text": f"passage {i}"}}
                for i, score in enumerate([8.0, 5.0, 2.0])
            ]
        }
    }
    config = RetrieverConfig(
        provider="opensearch",
        settings={
            "index": "papers",
            "hosts": ["https://search:9200"],
            "content_field": "text",
            "vector_field": "vec",
            "mode": mode,
            "vector_feld": "typo",
        },
        embedder=EmbedderConfig(provider="mock") if mode == "knn" else None,
    )
    retriever = get_retriever(config)
    assert isinstance(retriever, OpenSearchRetriever)
    assert "vector_feld" in caplog.text
    client_factory.assert_called_once_with(hosts=["https://search:9200"])
    docs = await retriever.retrieve("topic", k=3)
    if mode == "knn":
        vector = await MockEmbedder().embed_query("topic")
        clause = {"knn": {"vec": {"vector": vector, "k": 3}}}
    else:
        clause = {"match": {"text": "topic"}}
    client.search.assert_awaited_once_with(
        index="papers", body={"query": clause, "size": 3, "_source": ["text"]}
    )
    assert [doc.score for doc in docs] == [1.0, 0.5, 0.0]
    assert [doc.id for doc in docs] == ["0", "1", "2"]
    assert docs[0].content == "passage 0"
    assert docs[0].metadata == {"text": "passage 0"}
    await retriever.close()
    client.close.assert_awaited_once_with()


async def test_default_keyword_mode_and_limits(client_factory):
    client = client_factory.return_value
    retriever = OpenSearchRetriever(index="docs")
    client.search.return_value = {"hits": {"hits": []}}
    assert await retriever.retrieve("missing") == []
    client.search.assert_awaited_once_with(
        index="docs",
        body={
            "size": 5,
            "_source": ["content"],
            "query": {"match": {"content": "missing"}},
        },
    )
    hit = {"_id": 42, "_score": 0.2, "_source": {"content": "example"}}
    client.search.return_value = {"hits": {"hits": [hit, hit, hit]}}
    docs = await retriever.retrieve("example", k=2)
    assert [(doc.id, doc.score) for doc in docs] == [("42", 1.0), ("42", 1.0)]
    with pytest.raises(ValueError, match="positive"):
        await retriever.retrieve("example", k=0)
    assert client.search.await_count == 2


@pytest.mark.parametrize(
    "settings",
    [
        {"mode": "other"},
        {"mode": "knn"},
        {"hosts": []},
        {"content_field": ""},
        {"hosts": "https://user:bad/secret@example.com"},
    ],
)
def test_invalid_settings_fail_before_connection(client_factory, settings):
    with pytest.raises(ProviderConnectionError):
        OpenSearchRetriever(index="docs", **settings)
    client_factory.assert_not_called()


def test_explicit_hosts_override_environment(client_factory, monkeypatch):
    monkeypatch.setenv("OPENSEARCH_HOSTS", "https://one:9200, https://two:9200")
    OpenSearchRetriever(index="docs")
    client_factory.assert_called_once_with(
        hosts=["https://one:9200", "https://two:9200"]
    )
    OpenSearchRetriever(index="docs", hosts="http://local:9200")
    client_factory.assert_called_with(hosts=["http://local:9200"])


def test_missing_sdk_suggests_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "opensearchpy", None)
    with pytest.raises(ImportError, match=r"openagent-eval\[opensearch\]"):
        OpenSearchRetriever(index="docs")


@pytest.mark.parametrize(
    "hosts", ["http://localhost:9200", "https://user:secret@server:9200"]
)
async def test_client_errors(client_factory, hosts):
    retriever = OpenSearchRetriever(index="docs", hosts=hosts)
    client_factory.return_value.search.side_effect = RuntimeError(hosts)
    with pytest.raises(ProviderExecutionError) as error:
        await retriever.retrieve("query")
    assert "secret" not in str(error.value)
    client_factory.side_effect = ValueError(hosts)
    with pytest.raises(ProviderConnectionError) as error:
        OpenSearchRetriever(index="docs", hosts=hosts)
    assert "secret" not in str(error.value)


@pytest.mark.parametrize("mode", ["lexical", "knn"])
async def test_invalid_hits_do_not_affect_valid_scores(client_factory, mode, caplog):
    retriever = OpenSearchRetriever(
        index="docs", mode=mode, embedder=MockEmbedder(), content_field="text"
    )
    client = client_factory.return_value
    hit = {"_id": "a", "_score": 2, "_source": {"text": "first"}}
    malformed = [
        None,
        *({k: v for k, v in hit.items() if k != key} for key in hit),
        dict(hit, _source=None),
        dict(hit, _source={"text": None}),
        dict(hit, _source={}, _score=100),
        dict(hit, _score=None),
        dict(hit, _score="invalid"),
        dict(hit, _score=float("nan")),
    ]
    client.search.return_value = {
        "hits": {"hits": [hit, *malformed, dict(hit, _id="b", _score=1)]}
    }
    docs = await retriever.retrieve("topic", k=20)
    assert [(d.id, d.score) for d in docs] == [("a", 1.0), ("b", 0.0)]
    client.search.return_value = {"hits": {"hits": []}}
    assert await retriever.retrieve("topic", k=20) == []
    assert not caplog.records
    client.search.return_value = {"hits": {"hits": malformed}}
    assert await retriever.retrieve("topic", k=20) == []
    assert len(caplog.records) == 1
    assert caplog.records[0].levelname == "WARNING"
    assert "content_field" in caplog.text
    assert "topic" not in caplog.text
