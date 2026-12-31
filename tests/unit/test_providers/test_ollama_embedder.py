"""Offline tests for the Ollama embedding provider."""

from __future__ import annotations

import json
import logging
import traceback
from base64 import b64encode
from unittest.mock import patch

import httpx
import pytest

from openagent_eval.config.models import EmbedderConfig, RetrieverConfig
from openagent_eval.exceptions.provider import (
    ProviderConnectionError,
    ProviderError,
    ProviderExecutionError,
)
from openagent_eval.providers.embedders import OllamaEmbedder
from openagent_eval.providers.factory import get_embedder, get_retriever


@pytest.fixture
def mock_ollama(monkeypatch):
    """Install a real HTTPX client backed by an in-process transport."""
    client_cls = httpx.AsyncClient
    clients = []

    def setup(handler):
        def create(**kwargs):
            client = client_cls(transport=httpx.MockTransport(handler), **kwargs)
            clients.append(client)
            return client

        monkeypatch.setattr(
            "openagent_eval.providers.embedders.ollama.httpx.AsyncClient", create
        )
        return clients

    return setup


async def test_batched_embeddings_preserve_order(mock_ollama):
    requests = []

    def handler(request):
        assert request.url == "http://ollama.example:11434/api/embed"
        assert request.method == "POST"
        body = json.loads(request.content)
        assert body["model"] == "custom-embedding"
        requests.append(body["input"])
        return httpx.Response(
            200, json={"embeddings": [[float(text), 0.0] for text in body["input"]]}
        )

    clients = mock_ollama(handler)
    embedder = OllamaEmbedder(
        model="custom-embedding", base_url="http://ollama.example:11434/", batch_size=2
    )
    assert embedder.dimension is None
    assert await embedder.embed(["1", "2", "3", "4", "5"]) == [
        [1.0, 0.0],
        [2.0, 0.0],
        [3.0, 0.0],
        [4.0, 0.0],
        [5.0, 0.0],
    ]
    assert requests == [["1", "2"], ["3", "4"], ["5"]]
    assert embedder.dimension == 2
    assert len(clients) == 1
    assert clients[0].is_closed
    assert await embedder.embed_query("6") == [6.0, 0.0]


async def test_empty_input_does_not_open_client():
    with patch("openagent_eval.providers.embedders.ollama.httpx.AsyncClient") as client:
        embedder = OllamaEmbedder()
        assert await embedder.embed([]) == []
        assert embedder.dimension is None
        client.assert_not_called()


@pytest.mark.parametrize("provider", ["ollama", " OLLAMA "])
def test_factory_uses_ollama_default(provider):
    config = EmbedderConfig(provider=provider)
    assert config.model == "nomic-embed-text"
    embedder = get_embedder(config)
    assert isinstance(embedder, OllamaEmbedder)
    assert embedder.model_name == "nomic-embed-text"


def test_factory_preserves_explicit_model_and_settings():
    config = EmbedderConfig(
        provider="ollama",
        model="all-MiniLM-L6-v2",
        settings={"base_url": "http://localhost:1234", "batch_size": 3, "timeout": 10},
    )
    embedder = get_embedder(config)
    assert isinstance(embedder, OllamaEmbedder)
    assert embedder.model_name == "all-MiniLM-L6-v2"
    assert embedder._base_url == "http://localhost:1234"
    assert embedder._batch_size == 3
    assert embedder._timeout == 10
    assert EmbedderConfig(provider="sentence_transformers").model == "all-MiniLM-L6-v2"


@pytest.mark.parametrize(
    "settings",
    [
        {"batch_size": 0},
        {"batch_size": -1},
        {"batch_size": 1.5},
        {"batch_size": True},
        {"timeout": 0},
        {"timeout": float("inf")},
        {"timeout": float("nan")},
        {"timeout": "30"},
        {"timeout": True},
        {"timeout": None},
        {"timeout": 10**400},
        {"model": " "},
        {"model": 123},
        {"model": None},
        {"base_url": 123},
        {"base_url": None},
        {"base_url": ""},
        {"base_url": "localhost:11434"},
        {"base_url": "http://localhost:invalid"},
    ],
)
def test_invalid_settings_raise_typed_error(settings):
    with pytest.raises(ProviderError):
        OllamaEmbedder(**settings)


@pytest.mark.parametrize(
    "suffix",
    ["?token=private-token", "#private-token", "?token=private-token#secret", "?", "#"],
)
def test_base_url_rejects_queries_and_fragments(suffix, caplog):
    raw_url = f"http://private-user:private-password@localhost:11434/{suffix}"
    config = EmbedderConfig(provider="ollama", settings={"base_url": raw_url})
    with (
        patch("openagent_eval.providers.embedders.ollama.httpx.AsyncClient") as client,
        pytest.raises(ProviderError, match="query or fragment") as raised,
    ):
        get_embedder(config)

    client.assert_not_called()
    rendered = (
        str(raised.value)
        + repr(raised.value)
        + "".join(traceback.format_exception(raised.value))
        + caplog.text
    )
    for secret in ("private-user", "private-password", "private-token", raw_url):
        assert secret not in rendered


async def test_encoded_url_delimiters_remain_valid(mock_ollama):
    def handler(request):
        assert request.url == "http://localhost:11434/proxy%3F%23/api/embed"
        assert (
            request.headers["authorization"]
            == "Basic " + b64encode(b"user:pass?#").decode()
        )
        return httpx.Response(200, json={"embeddings": [[1.0]]})

    mock_ollama(handler)
    embedder = OllamaEmbedder(
        base_url="http://user:pass%3F%23@localhost:11434/proxy%3F%23"
    )
    assert await embedder.embed(["hello"]) == [[1.0]]


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"timeout": "30"}, "timeout"),
        ({"timeout": True}, "timeout"),
        ({"base_url": 123}, "base_url"),
    ],
)
def test_factory_invalid_settings_raise_typed_error(settings, message):
    config = EmbedderConfig(provider="ollama", settings=settings)
    with pytest.raises(ProviderError, match=message) as exc:
        get_embedder(config)
    assert exc.value.provider_name == "ollama"


def test_factory_warns_and_ignores_unknown_settings(caplog):
    config = EmbedderConfig(
        provider="ollama",
        model="explicit-model",
        settings={"base_urll": "x", "model": 123, "batch_size": 7},
    )
    with caplog.at_level(logging.WARNING, logger="openagent_eval.providers.factory"):
        embedder = get_embedder(config)
    assert isinstance(embedder, OllamaEmbedder)
    assert embedder.model_name == "explicit-model"
    assert embedder._batch_size == 7
    assert embedder._base_url == "http://localhost:11434"
    assert "Unknown setting 'base_urll' for embedder 'ollama'" in caplog.text
    assert "Unknown setting 'model' for embedder 'ollama'" in caplog.text
    assert config.settings == {"base_urll": "x", "model": 123, "batch_size": 7}


@pytest.mark.parametrize("status", [None, 401, 404])
async def test_credentials_are_not_exposed(mock_ollama, caplog, status):
    raw_url = "http://private-user:s%40cret@[::1]:1234"
    safe_url = "http://[::1]:1234"
    token = b64encode(b"private-user:s@cret").decode()

    def handler(request):
        assert request.url == f"{safe_url}/api/embed"
        assert request.headers["authorization"] == f"Basic {token}"
        if status is None:
            raise httpx.ConnectError(f"Could not reach {raw_url}", request=request)
        return httpx.Response(status)

    mock_ollama(handler)
    expected_error = (
        ProviderConnectionError if status is None else ProviderExecutionError
    )
    with (
        caplog.at_level(logging.INFO, logger="httpx"),
        pytest.raises(expected_error) as raised,
    ):
        await OllamaEmbedder(base_url=raw_url).embed(["hello"])

    error = raised.value
    if status is None:
        assert safe_url in str(error)
    else:
        assert f"HTTP {status}" in str(error)
    rendered = (
        str(error)
        + repr(error)
        + "".join(traceback.format_exception(error))
        + caplog.text
    )
    for secret in ("private-user", "s%40cret", "s@cret", token):
        assert secret not in rendered


@pytest.mark.parametrize("error_type", [httpx.ConnectError, httpx.ReadTimeout])
async def test_connection_failure_is_typed(mock_ollama, error_type):
    def handler(request):
        raise error_type("server unavailable", request=request)

    clients = mock_ollama(handler)
    with pytest.raises(ProviderConnectionError, match="Make sure Ollama is running"):
        await OllamaEmbedder().embed(["hello"])
    assert clients[0].is_closed


async def test_missing_model_has_pull_instructions(mock_ollama):
    mock_ollama(lambda request: httpx.Response(404, json={"error": "not found"}))
    with pytest.raises(ProviderExecutionError, match="ollama pull nomic-embed-text"):
        await OllamaEmbedder().embed(["hello"])


async def test_server_error_is_typed(mock_ollama):
    mock_ollama(lambda request: httpx.Response(500))
    with pytest.raises(ProviderExecutionError, match="HTTP 500"):
        await OllamaEmbedder().embed(["hello"])


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {},
        {"embeddings": []},
        {"embeddings": [[1.0], [2.0]]},
        {"embeddings": [[]]},
        {"embeddings": [["not a number"]]},
        {"embeddings": [[True]]},
    ],
)
async def test_invalid_embeddings_response(mock_ollama, payload):
    mock_ollama(lambda request: httpx.Response(200, json=payload))
    with pytest.raises(ProviderExecutionError):
        await OllamaEmbedder().embed(["hello"])


async def test_invalid_json_response(mock_ollama):
    mock_ollama(lambda request: httpx.Response(200, content=b"not json"))
    with pytest.raises(ProviderExecutionError, match="invalid embeddings response"):
        await OllamaEmbedder().embed(["hello"])


async def test_non_finite_vector(mock_ollama):
    mock_ollama(
        lambda request: httpx.Response(200, content=b'{"embeddings": [[1e999]]}')
    )
    with pytest.raises(ProviderExecutionError, match="non-finite"):
        await OllamaEmbedder().embed(["hello"])


async def test_inconsistent_dimension_across_batches(mock_ollama):
    replies = iter([[[1.0, 0.0]], [[1.0]]])
    mock_ollama(lambda request: httpx.Response(200, json={"embeddings": next(replies)}))
    embedder = OllamaEmbedder(batch_size=1)
    with pytest.raises(
        ProviderExecutionError, match="inconsistent embedding dimensions"
    ):
        await embedder.embed(["one", "two"])
    assert embedder.dimension is None


async def test_inconsistent_dimension_across_calls(mock_ollama):
    replies = iter([[[1.0, 0.0]], [[1.0]]])
    mock_ollama(lambda request: httpx.Response(200, json={"embeddings": next(replies)}))
    embedder = OllamaEmbedder()
    assert await embedder.embed_query("one") == [1.0, 0.0]
    with pytest.raises(
        ProviderExecutionError, match="inconsistent embedding dimensions"
    ):
        await embedder.embed_query("two")
    assert embedder.dimension == 2


async def test_memory_retriever_integration(mock_ollama):
    pytest.importorskip("numpy")

    def handler(request):
        texts = json.loads(request.content)["input"]
        return httpx.Response(
            200,
            json={
                "embeddings": [
                    [1.0, 0.0] if "Python" in text else [0.0, 1.0] for text in texts
                ]
            },
        )

    mock_ollama(handler)
    retriever = get_retriever(
        RetrieverConfig(
            provider="memory",
            settings={
                "documents": [
                    {"id": "unrelated", "content": "The ocean"},
                    {"id": "related", "content": "Python programming"},
                ]
            },
            embedder=EmbedderConfig(provider="ollama"),
        )
    )
    results = await retriever.retrieve("Python language", k=2)
    assert [doc.id for doc in results] == ["related", "unrelated"]
    assert results[0].score > results[1].score
