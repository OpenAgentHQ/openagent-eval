"""Anthropic LLM provider adapter.

This module provides an LLM provider adapter for Anthropic's Claude models.
The adapter uses the official anthropic Python SDK with the async client
and follows the standard LLMProvider interface for seamless integration
with the OpenAgent Eval evaluation pipeline.
"""

from __future__ import annotations

import os
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from typing import NoReturn

try:
    import anthropic
except ImportError:
    anthropic = None  # type: ignore[assignment]

from openagent_eval.exceptions.provider import (
    ProviderConnectionError,
    ProviderError,
    ProviderExecutionError,
)
from openagent_eval.providers._api_keys import clean_api_key
from openagent_eval.providers.base.llm import LLMProvider
from openagent_eval.providers.base.retry import retry_with_backoff
from openagent_eval.providers.models import LLMResponse, TokenUsage


class Anthropic(LLMProvider):
    """Anthropic LLM provider adapter for Claude models.

    Provides access to Anthropic's Claude models through the official SDK.
    Handles API key authentication, message generation, token counting,
    and error translation into provider-specific exceptions.

    This adapter implements the LLMProvider interface and handles:
    - API key authentication via constructor or environment variable
    - Async message generation via the Anthropic Messages API
    - Token counting via the Anthropic count_tokens endpoint
    - Token usage tracking for cost analysis
    - Proper error handling with provider-specific exceptions

    Attributes:
        name: Provider identifier ("anthropic").
        description: Human-readable provider description.
        api_key: Anthropic API key for authentication.
        model: Model identifier to use for generation.
        temperature: Accepted for config compatibility; not sent to the API.
        max_tokens: Maximum tokens to generate in response.

    Example:
        ```python
        import asyncio
        from openagent_eval.providers.llm.anthropic import Anthropic

        async def main():
            provider = Anthropic(
                api_key="your-api-key",
                model="claude-sonnet-5-5",
                max_tokens=16000,
            )

            response = await provider.generate("What is RAG?")
            print(response)

            token_count = await provider.get_token_count("Hello, world!")
            print(f"Token count: {token_count}")

        asyncio.run(main())
        ```
    """

    name: str = "anthropic"
    description: str = "Anthropic - Claude large language models"

    def __init__(
        self,
        config: Any | None = None,
        api_key: str | None = None,
        model: str = "claude-sonnet-5-5",
        temperature: float = 0.0,
        max_tokens: int = 16000,
    ) -> None:
        """Initialize the Anthropic provider.

        Args:
            config: Optional LLMConfig (reads api_key, model, temperature, max_tokens).
            api_key: Anthropic API key. If not provided, falls back to
                ANTHROPIC_API_KEY environment variable.
            model: Model identifier for generation.
                Defaults to "claude-sonnet-5-5".
            temperature: Accepted for config compatibility but not sent: current
                Claude models and anthropic SDK 2.x reject it.
            max_tokens: Maximum tokens to generate. The Anthropic Messages API
                requires this field, so it defaults to 16000 (not None). Thinking
                tokens count towards it.

        Raises:
            ProviderConnectionError: If API key is not provided or found
                in environment.
        """
        if config is not None:
            config_api_key = getattr(config, "api_key", None)
            api_key = api_key or (
                config_api_key.get_secret_value()
                if config_api_key is not None
                else None
            )
            model = getattr(config, "model", model) or model
            temperature = (
                getattr(config, "temperature", temperature)
                if getattr(config, "temperature", None) is not None
                else temperature
            )
            max_tokens = (
                getattr(config, "max_tokens", max_tokens)
                if getattr(config, "max_tokens", None) is not None
                else max_tokens
            )

        if api_key is None:
            api_key = os.environ.get("ANTHROPIC_API_KEY")
        api_key = clean_api_key(api_key, "anthropic")
        if api_key is None:
            raise ProviderConnectionError(
                message=(
                    "Anthropic API key not provided. Pass api_key parameter "
                    "or set ANTHROPIC_API_KEY environment variable."
                ),
                provider_name="anthropic",
            )

        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

        if anthropic is None:
            raise ProviderError(
                message=(
                    "The 'anthropic' package is required for the Anthropic provider. "
                    "Install with: pip install openagent-eval[providers]"
                ),
                provider_name="anthropic",
            )

        # Keep retry ownership in the shared wrapper instead of multiplying SDK attempts.
        self._client = anthropic.AsyncAnthropic(api_key=api_key, max_retries=0)

    @property
    def model_name(self) -> str | None:
        """Return the configured Anthropic model identifier."""
        return self.model

    def _build_request_params(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
        """Build Messages API request parameters."""
        params: dict[str, Any] = {
            "model": kwargs.get("model", self.model),
            "messages": [{"role": "user", "content": prompt}],
        }
        if "max_tokens" in kwargs:
            params["max_tokens"] = kwargs["max_tokens"]
        elif self.max_tokens is not None:
            params["max_tokens"] = self.max_tokens
        return params

    @staticmethod
    def _raise_mapped_error(exc: Exception) -> NoReturn:
        """Translate Anthropic SDK exceptions into provider hierarchy."""
        if isinstance(exc, anthropic.APIConnectionError):
            raise ProviderConnectionError(
                message=f"Failed to connect to Anthropic API: {exc}",
                provider_name="anthropic",
                original_error=exc,
            ) from exc
        if isinstance(exc, anthropic.APITimeoutError):
            raise ProviderConnectionError(
                message=f"Request to Anthropic API timed out: {exc}",
                provider_name="anthropic",
                original_error=exc,
            ) from exc
        if isinstance(exc, anthropic.APIStatusError):
            raise ProviderExecutionError(
                message=f"Anthropic API error ({exc.status_code}): {exc.message}",
                provider_name="anthropic",
                original_error=exc,
                details={"status_code": exc.status_code, "request_id": exc.request_id},
            ) from exc
        if isinstance(exc, anthropic.APIError):
            raise ProviderExecutionError(
                message=f"Anthropic API error: {exc}",
                provider_name="anthropic",
                original_error=exc,
            ) from exc
        raise ProviderExecutionError(
            message=f"Anthropic API error: {exc}",
            provider_name="anthropic",
            original_error=exc,
        ) from exc

    async def generate(self, prompt: str, **kwargs: Any) -> str:
        """Generate a response from the LLM.

        Sends the prompt to Anthropic's Messages API and returns the
        generated text. Supports additional generation parameters via kwargs.

        Args:
            prompt: The input prompt to send to the LLM.
            **kwargs: Additional generation parameters:
                - max_tokens (int): Override default max tokens.
                - model (str): Override default model for this request.

        Returns:
            The generated text response from the LLM.

        Raises:
            ProviderConnectionError: If the connection to Anthropic fails.
            ProviderExecutionError: If the API request fails or returns
                an error.
        """
        response = await self.generate_with_usage(prompt, **kwargs)
        return response.content

    @retry_with_backoff()
    async def generate_with_usage(self, prompt: str, **kwargs: Any) -> LLMResponse:
        """Generate a response with token usage and latency.

        Args:
            prompt: The input prompt to send to the LLM.
            **kwargs: Additional generation parameters (same as :meth:`generate`).

        Returns:
            LLMResponse with the text, model, token usage and latency.

        Raises:
            ProviderConnectionError: If the connection to Anthropic fails.
            ProviderExecutionError: If the API request fails or returns no text.
        """
        params = self._build_request_params(prompt, **kwargs)
        start_time = time.monotonic()

        try:
            response = await self._client.messages.create(**params)
        except Exception as e:
            self._raise_mapped_error(e)

        latency_ms = (time.monotonic() - start_time) * 1000
        content = "".join(
            block.text for block in response.content if block.type == "text"
        )
        if not content:
            # A refusal, or thinking that used up max_tokens. Scoring it as an
            # empty answer would hide the failure.
            raise ProviderExecutionError(
                message=(
                    "No content returned from Anthropic API "
                    f"(stop_reason: {response.stop_reason})"
                ),
                provider_name=self.name,
            )

        usage = response.usage
        return LLMResponse(
            content=content,
            model=params["model"],
            usage=TokenUsage(
                prompt_tokens=usage.input_tokens,
                completion_tokens=usage.output_tokens,
                total_tokens=usage.input_tokens + usage.output_tokens,
            ),
            provider=self.name,
            latency_ms=latency_ms,
        )

    async def generate_stream(self, prompt: str, **kwargs: Any) -> AsyncIterator[str]:
        """Stream generated text chunks from Anthropic's Messages API.

        Args:
            prompt: The input prompt to send to the LLM.
            **kwargs: Additional generation parameters (same as :meth:`generate`).

        Yields:
            Non-empty text delta strings from ``stream.text_stream``.

        Raises:
            ProviderConnectionError: If the connection to Anthropic fails.
            ProviderExecutionError: If the API request fails or returns an error.
        """
        params = self._build_request_params(prompt, **kwargs)

        try:
            async with self._client.messages.stream(**params) as stream:
                async for text in stream.text_stream:
                    if text:
                        yield text
        except (ProviderConnectionError, ProviderExecutionError):
            raise
        except Exception as e:
            self._raise_mapped_error(e)

    @retry_with_backoff()
    async def get_token_count(self, text: str) -> int:
        """Count the number of tokens in the given text.

        Uses the Anthropic count_tokens endpoint for accurate token counts
        specific to the configured model. Do not use tiktoken for Claude
        models — it undercounts by 15-20%.

        Args:
            text: The text to count tokens for.

        Returns:
            The number of tokens in the text.

        Raises:
            ProviderExecutionError: If the token counting API call fails.
        """
        if not text:
            return 0

        try:
            response = await self._client.messages.count_tokens(
                model=self.model,
                messages=[{"role": "user", "content": text}],
            )
            return response.input_tokens
        except anthropic.APIConnectionError as e:
            raise ProviderConnectionError(
                message=f"Failed to connect to Anthropic token counting API: {e}",
                provider_name="anthropic",
                original_error=e,
            ) from e
        except anthropic.APIStatusError as e:
            raise ProviderExecutionError(
                message=f"Anthropic token counting error ({e.status_code}): {e.message}",
                provider_name="anthropic",
                original_error=e,
                details={"status_code": e.status_code},
            ) from e
        except anthropic.APIError as e:
            raise ProviderExecutionError(
                message=f"Anthropic token counting error: {e}",
                provider_name="anthropic",
                original_error=e,
            ) from e
