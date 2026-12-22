"""Provider SDK compatibility tests using local response objects."""

from unittest.mock import AsyncMock, patch

import httpx
import pytest

from openagent_eval.exceptions.provider import ProviderExecutionError
from openagent_eval.providers.embedders.mock import MockEmbedder
from openagent_eval.providers.retrievers.http import HttpRetriever
from openagent_eval.providers.retrievers.pinecone import PineconeRetriever


async def test_pinecone_current_client():
    pinecone = pytest.importorskip("pinecone")
    with patch.object(pinecone.Pinecone, "index") as index:
        index.return_value.query.return_value = {"matches": []}
        retriever = PineconeRetriever("demo", embedder=MockEmbedder(), api_key="fake")
        assert await retriever.retrieve("Q") == []
        index.assert_called_once_with(name="demo")


async def test_http_error_does_not_echo_url():
    marker = "example-private-value"
    retriever = HttpRetriever(url=f"https://example.invalid/?key={marker}")
    with (
        patch.object(
            httpx.AsyncClient,
            "request",
            new=AsyncMock(side_effect=httpx.ConnectError(marker)),
        ),
        pytest.raises(ProviderExecutionError) as caught,
    ):
        await retriever.retrieve("Q")
    assert marker not in str(caught.value)
    assert marker not in str(caught.value.details)
