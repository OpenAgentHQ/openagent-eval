"""Exercise the OpenAI embedder without an account, a network or the SDK."""

from __future__ import annotations

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

from openagent_eval.config.models import EmbedderConfig
from openagent_eval.exceptions.provider import (
    ProviderConnectionError,
    ProviderError,
    ProviderExecutionError,
)
from openagent_eval.providers.factory import get_embedder


@pytest.fixture
def sdk(monkeypatch: pytest.MonkeyPatch) -> Mock:
    client = MagicMock()
    client.__aenter__.return_value = client
    client.embeddings.create = AsyncMock()
    factory = Mock(return_value=client)
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(AsyncOpenAI=factory))
    monkeypatch.setenv("OPENAI_API_KEY", "  test-only  ")
    return factory


def test_default_survives_config_round_trip() -> None:
    config = EmbedderConfig(provider=" OpenAI ")
    restored = EmbedderConfig.model_validate_json(config.model_dump_json())
    assert restored.model == "text-embedding-3-small"
    assert EmbedderConfig(provider="sentence_transformers").model == "all-MiniLM-L6-v2"


def test_only_explicit_models_survive_exclude_unset() -> None:
    config = EmbedderConfig(provider="openai")
    partial = config.model_dump(exclude_unset=True)
    assert partial == {"provider": "openai"}
    partial["provider"] = "sentence_transformers"
    assert EmbedderConfig.model_validate(partial).model == "all-MiniLM-L6-v2"
    explicit = EmbedderConfig(provider="openai", model="text-embedding-3-small")
    assert explicit.model_dump(exclude_unset=True)["model"] == explicit.model


async def test_out_of_order_rows_across_batches(sdk: Mock) -> None:
    client = sdk.return_value

    def respond(**kwargs: object) -> SimpleNamespace:
        batch = kwargs["input"]
        assert isinstance(batch, list)
        return SimpleNamespace(
            data=[
                SimpleNamespace(index=i, embedding=[float(batch[i]), 1.0])
                for i in reversed(range(len(batch)))
            ]
        )

    client.embeddings.create.side_effect = respond
    embedder = get_embedder(EmbedderConfig(provider="openai"))
    assert await embedder.embed([]) == []
    sdk.assert_not_called()

    texts = [str(i) for i in range(65)]
    assert await embedder.embed(texts) == [[float(i), 1.0] for i in range(65)]
    sdk.assert_called_once_with(api_key="test-only")
    client.__aexit__.assert_awaited_once()
    calls = client.embeddings.create.await_args_list
    assert len(calls) > 1
    assert [text for call in calls for text in call.kwargs["input"]] == texts
    assert all(len(call.kwargs["input"]) * 8192 <= 300_000 for call in calls)
    assert embedder.dimension == 2
    assert await embedder.embed_query("11") == [11.0, 1.0]
    for call in client.embeddings.create.await_args_list:
        assert call.kwargs["model"] == "text-embedding-3-small"
        assert "dimensions" not in call.kwargs


async def test_explicit_model_and_dimensions(sdk: Mock) -> None:
    from openagent_eval.providers.embedders import OpenAIEmbedder

    config = EmbedderConfig(
        provider="openai", model="text-embedding-3-large", settings={"dimensions": 2}
    )
    embedder = get_embedder(config)
    assert isinstance(embedder, OpenAIEmbedder)
    assert embedder.dimension == 2
    create = sdk.return_value.embeddings.create
    create.return_value = SimpleNamespace(
        data=[SimpleNamespace(index=0, embedding=[0.1, 0.2])]
    )
    assert await embedder.embed_query("one") == [0.1, 0.2]
    assert create.await_args.kwargs["model"] == config.model
    assert create.await_args.kwargs["dimensions"] == 2


@pytest.mark.parametrize("dimensions", [0, -1, True, 4.5, "12"])
def test_invalid_dimensions_fail_before_a_request(
    sdk: Mock, dimensions: object
) -> None:
    with pytest.raises(ProviderError, match="dimensions"):
        get_embedder(
            EmbedderConfig(provider="openai", settings={"dimensions": dimensions})
        )
    sdk.assert_not_called()


def test_blank_model_is_not_a_default(sdk: Mock) -> None:
    with pytest.raises(ProviderError, match="model"):
        get_embedder(EmbedderConfig(provider="openai", model="  "))
    sdk.assert_not_called()


async def test_requested_width_must_match_the_returned_vector(sdk: Mock) -> None:
    embedder = get_embedder(
        EmbedderConfig(provider="openai", settings={"dimensions": 2})
    )
    sdk.return_value.embeddings.create.return_value = SimpleNamespace(
        data=[SimpleNamespace(index=0, embedding=[1.0])]
    )
    with pytest.raises(ProviderExecutionError, match="dimension"):
        await embedder.embed_query("one")


def test_missing_key_and_optional_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    config = EmbedderConfig(provider="openai")
    monkeypatch.setitem(sys.modules, "openai", None)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ProviderConnectionError, match="OPENAI_API_KEY"):
        get_embedder(config)
    monkeypatch.setenv("OPENAI_API_KEY", "test-only")
    with pytest.raises(ProviderError, match=r"openagent-eval\[providers\]"):
        get_embedder(config)


@pytest.mark.parametrize(
    "rows",
    [
        [(0, [1.0])],
        [(1, [1.0]), (1, [2.0])],
        [(-1, [1.0]), (0, [2.0])],
        [(0, [1.0]), (1, [2.0, 3.0])],
        [(0, []), (1, [])],
        [(0, [1.0]), (1, [float("nan")])],
        [(0, [1.0]), (True, [2.0])],
    ],
)
async def test_invalid_response_cannot_misalign_documents(
    sdk: Mock, rows: list[tuple[int, list[float]]]
) -> None:
    sdk.return_value.embeddings.create.return_value = SimpleNamespace(
        data=[SimpleNamespace(index=i, embedding=v) for i, v in rows]
    )
    with pytest.raises(ProviderExecutionError):
        await get_embedder(EmbedderConfig(provider="openai")).embed(["a", "b"])


async def test_empty_text_in_later_batch_fails_before_sending_any(sdk: Mock) -> None:
    embedder = get_embedder(EmbedderConfig(provider="openai"))
    with pytest.raises(ProviderError, match="non-empty"):
        await embedder.embed(["ok"] * 100 + [""])
    sdk.assert_not_called()


async def test_failure_and_cancellation_close_the_client(sdk: Mock) -> None:
    client = sdk.return_value
    client.embeddings.create.side_effect = RuntimeError("raw request contents")
    embedder = get_embedder(EmbedderConfig(provider="openai"))
    with pytest.raises(ProviderExecutionError) as error:
        await embedder.embed_query("example")
    assert "raw request contents" not in str(error.value)
    assert error.value.provider_name == "openai"
    client.__aexit__.assert_awaited_once()
    client.embeddings.create.side_effect = asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        await embedder.embed_query("example")
    assert client.__aexit__.await_count == 2
