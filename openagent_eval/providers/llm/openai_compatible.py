"""Chat completions against an explicitly configured API root."""

import httpx

from openagent_eval.config.models import LLMConfig
from openagent_eval.exceptions.provider import ProviderError
from openagent_eval.providers._api_keys import clean_api_key
from openagent_eval.providers.llm import openai
from openagent_eval.providers.llm.openai import OpenAIProvider


class OpenAICompatibleProvider(OpenAIProvider):
    """Reuse OpenAI generation, streaming, usage and retries, but isolate credentials."""

    name = "openai_compatible"
    description = "OpenAI-compatible chat completions at a custom endpoint"

    def __init__(self, config: LLMConfig) -> None:
        if openai.AsyncOpenAI is None:
            raise ProviderError(
                message="Install openagent-eval[providers] to use openai_compatible",
                provider_name=self.name,
            )
        if not config.base_url:
            raise ProviderError(message="Missing base_url", provider_name=self.name)

        # The parent constructor falls back to OPENAI_API_KEY. That key must
        # never be forwarded to a user-selected server.
        key = clean_api_key(
            config.api_key.get_secret_value() if config.api_key else None, self.name
        )
        self._model = config.model
        self._temperature = config.temperature
        self._max_tokens = config.max_tokens
        self._encoding = None

        async def isolate_headers(request: httpx.Request) -> None:
            # SDK versions can also inherit organization, project and custom
            # headers from the OpenAI environment. Keep only transport headers.
            for header in list(request.headers):
                if header not in {
                    "host",
                    "content-type",
                    "content-length",
                    "accept",
                    "accept-encoding",
                    "user-agent",
                    "connection",
                    "transfer-encoding",
                }:
                    del request.headers[header]
            if key:
                request.headers["Authorization"] = f"Bearer {key}"

        self._client = openai.AsyncOpenAI(
            base_url=config.base_url,
            api_key=key or "unused",
            max_retries=0,
            http_client=httpx.AsyncClient(
                follow_redirects=False, event_hooks={"request": [isolate_headers]}
            ),
        )
