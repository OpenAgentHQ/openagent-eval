"""Apply reusable provider contracts to built-in providers."""

from __future__ import annotations

import inspect
import sys
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from openagent_eval.providers.embedders.mock import MockEmbedder
from openagent_eval.providers.factory import _LLM_PROVIDERS, _resolve
from openagent_eval.providers.llm.bedrock import Bedrock
from openagent_eval.providers.llm.mock import MockLLMProvider
from openagent_eval.providers.retrievers.lancedb import LanceDBRetriever
from openagent_eval.providers.retrievers.mock import MockRetriever
from openagent_eval.providers.retrievers.opensearch import OpenSearchRetriever
from tests.contract.provider_contracts import LLMProviderContract, RetrieverContract

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from openagent_eval.providers.base.llm import LLMProvider
    from openagent_eval.providers.base.retriever import Retriever


class TestMockLLMProviderContract(LLMProviderContract):
    @pytest.fixture
    def provider(self) -> Iterator[LLMProvider]:
        yield MockLLMProvider()


class TestOpenAICompatibleProviderContract(LLMProviderContract):
    @pytest.fixture
    def provider(self) -> Iterator[LLMProvider]:
        from openagent_eval.config.models import LLMConfig
        from openagent_eval.providers.llm.openai_compatible import (
            OpenAICompatibleProvider,
        )

        config = LLMConfig(
            provider="openai_compatible",
            model="local",
            base_url="http://localhost:8000/v1",
        )
        with (
            patch("openagent_eval.providers.llm.openai.AsyncOpenAI") as sdk,
            patch.object(OpenAICompatibleProvider, "_get_encoding") as encoding,
        ):
            encoding.return_value.encode.return_value = [1]
            choice = MagicMock()
            choice.message.content = "ok"
            sdk.return_value.chat.completions.create = AsyncMock(
                return_value=MagicMock(choices=[choice], usage=None)
            )
            yield OpenAICompatibleProvider(config)


class TestBedrockProviderContract(LLMProviderContract):
    @pytest.fixture
    def provider(self, monkeypatch: pytest.MonkeyPatch) -> Iterator[LLMProvider]:
        response = {
            "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 5, "outputTokens": 1, "totalTokens": 6},
        }
        monkeypatch.setattr(Bedrock, "_converse", lambda self, request: response)
        yield Bedrock(model="us.amazon.nova-lite-v1:0")


class TestMockRetrieverContract(RetrieverContract):
    @pytest.fixture
    def retriever(self) -> Iterator[Retriever]:
        yield MockRetriever()


class TestOpenSearchRetrieverContract(RetrieverContract):
    @pytest.fixture
    def retriever(self) -> Iterator[Retriever]:
        sdk = MagicMock()
        client = AsyncMock()
        client.search.return_value = {
            "hits": {
                "hits": [{"_id": "1", "_score": 2.0, "_source": {"content": "example"}}]
            }
        }
        sdk.AsyncOpenSearch.return_value = client
        with patch.dict("sys.modules", {"opensearchpy": sdk}):
            yield OpenSearchRetriever(index="docs", hosts="http://localhost:9200")


class TestLanceDBRetrieverContract(RetrieverContract):
    @pytest.fixture
    def retriever(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> Iterator[Retriever]:
        rows = [
            {"content": "first", "_distance": 0.1},
            {"content": "second", "_distance": 0.4},
            {"content": "third", "_distance": 0.9},
        ]
        query = MagicMock()
        for method in ("nearest_to", "column", "distance_type", "select"):
            getattr(query, method).return_value = query
        query.limit.side_effect = lambda k: MagicMock(
            to_list=AsyncMock(return_value=rows[:k])
        )
        table = MagicMock()
        table.query.return_value = query
        table.schema = AsyncMock(return_value=MagicMock(names=["content", "vector"]))
        db = MagicMock(open_table=AsyncMock(return_value=table))
        client = MagicMock(connect_async=AsyncMock(return_value=db))
        monkeypatch.setitem(sys.modules, "lancedb", client)
        yield LanceDBRetriever(uri=str(tmp_path), table="docs", embedder=MockEmbedder())


@pytest.mark.parametrize("name", sorted(_LLM_PROVIDERS))
def test_llm_provider_implements_generate_with_usage(name: str) -> None:
    """The pipeline needs this method, but the LLMProvider ABC doesn't declare it."""
    provider_cls = _resolve(_LLM_PROVIDERS[name])
    assert inspect.iscoroutinefunction(
        getattr(provider_cls, "generate_with_usage", None)
    )
