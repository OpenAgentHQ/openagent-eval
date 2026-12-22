"""Gemini response fields are optional in the real SDK."""

from unittest.mock import AsyncMock, patch

import pytest

from openagent_eval.exceptions.provider import ProviderExecutionError
from openagent_eval.providers.llm.gemini import Gemini


@pytest.fixture
def gemini_client():
    pytest.importorskip("google.genai")
    with patch("openagent_eval.providers.llm.gemini.genai.Client") as client:
        client.return_value.aio = AsyncMock()
        yield Gemini(api_key="fake-test-key"), client.return_value.aio.models


async def test_partial_usage(gemini_client):
    from google.genai import types

    provider, models = gemini_client
    models.generate_content.return_value = types.GenerateContentResponse(
        candidates=[
            types.Candidate(content=types.Content(parts=[types.Part(text="ok")]))
        ],
        usage_metadata=types.GenerateContentResponseUsageMetadata(prompt_token_count=3),
    )
    response = await provider.generate_with_usage("Q")
    assert response.usage.total_tokens == 3
    assert response.usage.completion_tokens == 0


async def test_missing_text_raises_provider_error(gemini_client):
    from google.genai import types

    provider, models = gemini_client
    models.generate_content.return_value = types.GenerateContentResponse()
    with pytest.raises(ProviderExecutionError):
        await provider.generate_with_usage("Q")


async def test_missing_token_count_raises_provider_error(gemini_client):
    from google.genai import types

    provider, models = gemini_client
    models.count_tokens.return_value = types.CountTokensResponse()
    with pytest.raises(ProviderExecutionError):
        await provider.get_token_count("Q")
