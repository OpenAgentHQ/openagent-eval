"""Exercise the SDK request path without contacting a model server."""

import json

import httpx
import pytest
from pydantic import ValidationError

from openagent_eval.config.models import LLMConfig
from openagent_eval.exceptions.provider import ProviderError
from openagent_eval.providers.factory import get_llm_provider
from openagent_eval.reports._config import report_config

URL = "http://localhost:8000/v1"


@pytest.mark.parametrize(
    "url",
    [
        None,
        "file:///tmp",
        "localhost",
        "http://",
        "https://user@test/v1",
        "https://test/v1?key=value",
        "http://bad host/v1",
    ],
)
def test_invalid_endpoint(url):
    with pytest.raises(ValidationError, match="base_url"):
        LLMConfig(provider="openai_compatible", model="local", base_url=url)


def test_other_providers_keep_key_length_check():
    with pytest.raises(ValidationError, match="too short"):
        LLMConfig(provider="openai", model="remote", api_key="EMPTY")


def test_reports_hide_endpoint_even_in_variants():
    config = LLMConfig(
        provider="openai_compatible",
        model="local",
        base_url=URL + "/private",
        api_key="EMPTY",
    )
    assert report_config({"variants": [{"llm": config.model_dump()}]}) == {
        "variants": [
            {
                "llm": {
                    "provider": "openai_compatible",
                    "model": "local",
                    "temperature": 0.0,
                    "max_tokens": None,
                    "rate_limit": None,
                }
            }
        ]
    }


@pytest.mark.parametrize("key", [None, "EMPTY"])
async def test_compatible_requests(monkeypatch, key):
    pytest.importorskip("openai")
    pytest.importorskip("tiktoken")
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-openai")
    monkeypatch.setenv("OPENAI_ORG_ID", "unrelated-org")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unused.invalid")
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "X-Private: unrelated-data")
    requests = []

    async def respond(request):
        requests.append(request)
        data = {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}
        if key:
            data["usage"] = {
                "prompt_tokens": 7,
                "completion_tokens": 2,
                "total_tokens": 9,
            }
        return httpx.Response(200, json=data)

    monkeypatch.setattr(
        httpx.AsyncHTTPTransport,
        "handle_async_request",
        lambda self, request: respond(request),
    )
    config = LLMConfig(
        provider="openai_compatible",
        model="local",
        base_url=URL,
        api_key=key,
        max_tokens=25,
    )
    provider = get_llm_provider(config)
    result = await provider.generate_with_usage("hello")
    assert result.content == "ok"
    assert result.provider == "openai_compatible"
    assert result.usage.total_tokens == (9 if key else 0)
    (request,) = requests
    assert str(request.url) == URL + "/chat/completions"
    assert request.headers.get("authorization") == (f"Bearer {key}" if key else None)
    assert "unrelated" not in str(request.headers)
    assert json.loads(request.content) == {
        "messages": [{"role": "user", "content": "hello"}],
        "model": "local",
        "temperature": 0.0,
        "max_tokens": 25,
    }


@pytest.mark.parametrize("status", [307, 401])
async def test_no_redirect_or_auth_retry(monkeypatch, status):
    pytest.importorskip("openai")
    pytest.importorskip("tiktoken")
    urls = []

    async def respond(self, request):
        urls.append(str(request.url))
        return httpx.Response(
            status,
            headers={"location": "https://other.invalid/v1"},
            json={"error": "failed"},
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", respond)
    config = LLMConfig(
        provider="openai_compatible", model="local", base_url=URL, api_key="EMPTY"
    )
    with pytest.raises(ProviderError):
        await get_llm_provider(config).generate("test")
    assert urls == [URL + "/chat/completions"]
