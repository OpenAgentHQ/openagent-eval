"""Base LLM provider interface.

This module defines the abstract LLMProvider interface that all LLM provider
adapters must implement. Concrete providers (OpenAI, Gemini, Anthropic, etc.)
subclass this interface and provide actual API integrations.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from openagent_eval.exceptions.provider import ProviderExecutionError
from openagent_eval.providers.models import LLMResponse, TokenUsage

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


class LLMProvider(ABC):
    """Abstract base class for all LLM provider adapters.

    Every LLM provider in OpenAgent Eval must implement this interface. The
    provider receives a prompt and returns generated text, along with token
    counting capabilities for cost tracking.

    This interface follows the adapter pattern from hexagonal architecture:
    it is an outbound port that concrete adapters (OpenAI, Gemini, etc.)
    implement to integrate with specific LLM APIs.

    Attributes:
        name: Human-readable name of the provider (e.g., "openai", "gemini").
        description: Brief description of the provider's capabilities.

    Example:
        ```python
        class MyProvider(LLMProvider):
            name = "my_provider"
            description = "A custom LLM provider"

            async def generate(self, prompt: str, **kwargs: Any) -> str:
                # Implementation that calls the LLM API
                return "Generated text"

            async def get_token_count(self, text: str) -> int:
                # Implementation that counts tokens
                return len(text.split())
        ```
    """

    name: str
    description: str

    @abstractmethod
    async def generate(self, prompt: str, **kwargs: Any) -> str:
        """Generate a response from the LLM.

        Args:
            prompt: The input prompt to send to the LLM.
            **kwargs: Provider-specific parameters (e.g., temperature,
                max_tokens, model override).

        Returns:
            The generated text response from the LLM.

        Raises:
            ProviderError: If the generation fails due to API errors,
                authentication issues, or other provider-specific problems.
        """
        ...

    @abstractmethod
    async def get_token_count(self, text: str) -> int:
        """Count the number of tokens in the given text.

        This method is used for cost tracking and budget management. The
        implementation should use the provider's tokenization logic when
        available, or fall back to an approximation.

        Args:
            text: The text to count tokens for.

        Returns:
            The number of tokens in the text.

        Raises:
            ProviderError: If token counting fails.
        """
        pass

    async def generate_stream(self, prompt: str, **kwargs: Any) -> AsyncIterator[str]:
        """Stream generated text chunks from the LLM.

        The default implementation delegates to :meth:`generate` and yields the
        buffered response as a single chunk so existing provider subclasses
        continue to work unmodified. Adapters whose backends support token
        streaming override this method to yield incremental chunks.

        Args:
            prompt: The input prompt to send to the LLM.
            **kwargs: Provider-specific parameters forwarded to generation.

        Yields:
            Text chunks produced by the model.
        """
        yield await self.generate(prompt, **kwargs)

    async def generate_with_usage(self, prompt: str, **kwargs: Any) -> LLMResponse:
        """Generate a response with token usage and latency.

        The evaluation pipeline calls this method. The default implementation
        calls :meth:`generate`, times it, and counts prompt and completion
        tokens with :meth:`get_token_count`, so a third-party provider that
        implements only the abstract methods still works. The reported model
        is :attr:`model_name`, else ``self.config.model`` when the provider
        keeps the ``LLMConfig`` it was built with. Built-in providers override
        this method to report the usage their API returns.

        Args:
            prompt: The input prompt to send to the LLM.
            **kwargs: Forwarded to :meth:`generate`.

        Returns:
            An ``LLMResponse`` with the generated text, usage and latency.

        Raises:
            ProviderExecutionError: If counting tokens fails after generation.
        """
        provider_name = getattr(self, "name", None) or type(self).__name__
        start = time.perf_counter()
        content = await self.generate(prompt, **kwargs)
        latency_ms = (time.perf_counter() - start) * 1000.0
        try:
            prompt_tokens = max(0, int(await self.get_token_count(prompt)))
            completion_tokens = max(0, int(await self.get_token_count(content)))
        except Exception as exc:
            # Usage feeds cost estimates, so a failed count isn't replaced
            # with a guess. The item fails with the cause instead.
            raise ProviderExecutionError(
                message=(
                    "Generation succeeded but get_token_count failed, so the "
                    f"response has no usage: {exc}"
                ),
                provider_name=provider_name,
                original_error=exc,
            ) from exc
        return LLMResponse(
            content=content,
            model=self._response_model(provider_name),
            usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
            provider=provider_name,
            latency_ms=latency_ms,
        )

    def _response_model(self, provider_name: str) -> str:
        """Return the model to report: ``model_name``, then ``config.model``."""
        if self.model_name:
            return self.model_name
        configured = getattr(getattr(self, "config", None), "model", None)
        if isinstance(configured, str) and configured.strip():
            return configured
        return provider_name

    @property
    def model_name(self) -> str | None:
        """Return the model identifier currently in use by this provider.

        Subclasses should override this property to report the actual model
        identifier (e.g. ``"gpt-4o"``). The default implementation returns
        ``None`` so that legacy third-party providers that do not define it
        keep working; callers should fall back to ``config.llm.model`` when
        this property returns ``None``.

        Returns:
            The model identifier in use, or ``None`` if the provider does not
            expose one.
        """
        return None

    def validate_inputs(self, **kwargs: Any) -> None:  # noqa: B027
        """Validate provider inputs before execution.

        Override this method to add custom input validation for specific
        providers. The default implementation does nothing.

        Args:
            **kwargs: Inputs to validate.

        Raises:
            ProviderError: If inputs are invalid.
        """
