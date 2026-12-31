"""Ollama LLM provider adapter.

This module provides an Ollama adapter for local LLM inference using the
Ollama REST API. It implements the LLMProvider interface for token-counting
and text generation via Ollama's local server.

The adapter tracks token usage through Ollama's response metadata
(eval_count, prompt_eval_count) for cost tracking and budget management.
"""

from __future__ import annotations

import inspect
import json
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Mapping
    from typing import NoReturn

import httpx
from pydantic import BaseModel, Field

from openagent_eval.exceptions.provider import (
    ProviderConnectionError,
    ProviderExecutionError,
)
from openagent_eval.providers.base.llm import LLMProvider
from openagent_eval.providers.base.retry import retry_with_backoff
from openagent_eval.providers.models import LLMResponse, TokenUsage


class OllamaGenerateRequest(BaseModel):
    """Request model for Ollama generate API.

    Attributes:
        model: The model to use for generation.
        prompt: The input prompt.
        stream: Whether to stream the response.
        options: Optional generation parameters.
    """

    model: str = Field(..., description="Model identifier")
    prompt: str = Field(..., description="Input prompt")
    stream: bool = Field(False, description="Enable streaming")
    options: dict[str, Any] = Field(
        default_factory=dict, description="Generation options"
    )


class OllamaGenerateResponse(BaseModel):
    """Response model from Ollama generate API.

    Attributes:
        model: The model used for generation.
        response: The generated text.
        done: Whether generation is complete.
        eval_count: Number of tokens generated.
        prompt_eval_count: Number of prompt tokens processed.
        eval_duration: Duration of evaluation in nanoseconds.
        prompt_eval_duration: Duration of prompt evaluation in nanoseconds.
    """

    model: str = Field(..., description="Model identifier")
    response: str = Field(..., description="Generated text")
    done: bool = Field(..., description="Whether generation completed")
    eval_count: int = Field(0, description="Number of tokens generated")
    prompt_eval_count: int = Field(0, description="Number of prompt tokens")
    eval_duration: int = Field(0, description="Evaluation duration in nanoseconds")
    prompt_eval_duration: int = Field(
        0, description="Prompt evaluation duration in nanoseconds"
    )


class Ollama(LLMProvider):
    """Ollama LLM provider for local inference.

    Provides text generation and token counting via Ollama's local REST API.
    Token usage is tracked through Ollama's response metadata for accurate
    cost tracking without requiring external tokenizers.

    Attributes:
        name: Provider identifier ("ollama").
        description: Human-readable provider description.

    Example:
        ```python
        from openagent_eval.providers.llm.ollama import Ollama

        # Initialize provider
        provider = Ollama(
            base_url="http://localhost:11434",
            model="llama3.2",
            temperature=0.7,
            max_tokens=1024,
        )

        # Generate text
        response = await provider.generate("What is RAG?")
        print(response)

        # Count tokens
        token_count = await provider.get_token_count("Hello world")
        print(f"Token count: {token_count}")
        ```
    """

    name: str = "ollama"
    description: str = "Ollama local LLM inference provider"

    def __init__(
        self,
        config: Any | None = None,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.2",
        temperature: float = 0.7,
        max_tokens: int | None = None,
        timeout: float = 120.0,
    ) -> None:
        """Initialize the Ollama provider.

        Args:
            config: Optional LLMConfig (reads api_key, model, temperature, max_tokens).
            base_url: Ollama server URL. Defaults to http://localhost:11434.
            model: Model identifier for Ollama. Defaults to "llama3.2".
            temperature: Sampling temperature (0.0-2.0). Defaults to 0.7.
            max_tokens: Maximum tokens to generate. None for unlimited.
            timeout: Request timeout in seconds. Defaults to 120.0.
        """
        if config is not None:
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

        self._base_url = base_url.rstrip("/")
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._timeout = timeout
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=httpx.Timeout(self._timeout),
            headers={"Content-Type": "application/json"},
        )

    @property
    def model_name(self) -> str | None:
        """Return the configured Ollama model identifier."""
        return self._model

    def _build_generate_request(
        self, prompt: str, overrides: Mapping[str, Any], *, stream: bool
    ) -> OllamaGenerateRequest:
        """Build an Ollama /api/generate request model.

        ``stream`` is set by the calling method; a ``stream`` key in
        ``overrides`` is ignored.
        """
        model = overrides.get("model", self._model)
        temperature = overrides.get("temperature", self._temperature)
        max_tokens = overrides.get("max_tokens", self._max_tokens)

        options: dict[str, Any] = {"temperature": temperature}
        if max_tokens is not None:
            options["num_predict"] = max_tokens

        return OllamaGenerateRequest(
            model=model,
            prompt=prompt,
            stream=stream,
            options=options,
        )

    def _raise_mapped_http_error(
        self, exc: Exception, *, cause: Exception | None = None
    ) -> NoReturn:
        """Translate httpx exceptions into provider hierarchy."""
        if isinstance(exc, httpx.ConnectError):
            raise ProviderConnectionError(
                message=f"Failed to connect to Ollama server at {self._base_url}",
                provider_name=self.name,
                original_error=exc,
            ) from exc
        if isinstance(exc, httpx.HTTPStatusError):
            try:
                response_text = exc.response.text
            except httpx.ResponseNotRead:
                response_text = ""
            raise ProviderExecutionError(
                message=f"Ollama API error: {exc.response.status_code}",
                provider_name=self.name,
                original_error=exc,
                details={
                    "status_code": exc.response.status_code,
                    "response": response_text,
                },
            ) from (cause or exc)
        raise ProviderExecutionError(
            message=f"Unexpected error calling Ollama: {exc!s}",
            provider_name=self.name,
            original_error=exc,
        ) from exc

    def _parse_generate_response(
        self, response: Any, *, model: str
    ) -> OllamaGenerateResponse:
        """Parse a generate response and require that generation completed."""
        try:
            data = response.json()
            ollama_response = OllamaGenerateResponse(**data)
        except Exception as e:
            raise ProviderExecutionError(
                message=f"Failed to parse Ollama response: {str(e)}",
                provider_name=self.name,
                original_error=e,
            ) from e

        if not ollama_response.done:
            raise ProviderExecutionError(
                message="Ollama generation did not complete",
                provider_name=self.name,
                details={"model": model},
            )

        return ollama_response

    @retry_with_backoff()
    async def generate(self, prompt: str, **kwargs: Any) -> str:
        """Generate a response from the Ollama model.

        Args:
            prompt: The input prompt to send to Ollama.
            **kwargs: Optional overrides for model, temperature, max_tokens.

        Returns:
            The generated text response from the model.

        Raises:
            ProviderConnectionError: If unable to connect to Ollama server.
            ProviderExecutionError: If the API call fails or returns an error.
        """
        request = self._build_generate_request(prompt, kwargs, stream=False)
        model = request.model

        try:
            response = await self._client.post(
                "/api/generate",
                content=request.model_dump_json(),
                headers={"Content-Type": "application/json"},
            )
            response.raise_for_status()
        except Exception as e:
            self._raise_mapped_http_error(e)

        ollama_response = self._parse_generate_response(response, model=model)
        return ollama_response.response

    async def generate_stream(self, prompt: str, **kwargs: Any) -> AsyncIterator[str]:
        """Stream generated text chunks from Ollama's NDJSON ``/api/generate`` API.

        Args:
            prompt: The input prompt to send to Ollama.
            **kwargs: Optional overrides for model, temperature, max_tokens.

        Yields:
            Non-empty response text deltas emitted by Ollama.

        Raises:
            ProviderConnectionError: If unable to connect to Ollama server.
            ProviderExecutionError: If the API call or response parsing fails.
        """
        request = self._build_generate_request(prompt, kwargs, stream=True)

        try:
            async with self._client.stream(
                "POST",
                "/api/generate",
                content=request.model_dump_json(),
                headers={"Content-Type": "application/json"},
            ) as response:
                try:
                    response.raise_for_status()
                except httpx.HTTPStatusError as status_error:
                    try:
                        read_result = response.aread()
                        if inspect.isawaitable(read_result):
                            await read_result
                    except httpx.RequestError as read_error:
                        self._raise_mapped_http_error(status_error, cause=read_error)
                    raise
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError as e:
                        raise ProviderExecutionError(
                            message=f"Failed to parse Ollama stream chunk: {e!s}",
                            provider_name=self.name,
                            original_error=e,
                        ) from e
                    if not isinstance(data, dict):
                        raise ProviderExecutionError(
                            message="Unexpected Ollama stream chunk format",
                            provider_name=self.name,
                            details={"chunk": data},
                        )
                    error = data.get("error")
                    if error:
                        error_message = (
                            error.get("message") or str(error)
                            if isinstance(error, dict)
                            else str(error)
                        )
                        raise ProviderExecutionError(
                            message=f"Ollama API error: {error_message}",
                            provider_name=self.name,
                            details={"response": data},
                        )
                    chunk = data.get("response", "")
                    if isinstance(chunk, str) and chunk:
                        yield chunk
                    if data.get("done") is True:
                        return
                raise ProviderExecutionError(
                    message="Ollama generation did not complete",
                    provider_name=self.name,
                    details={"model": request.model},
                )
        except (ProviderConnectionError, ProviderExecutionError):
            raise
        except Exception as e:
            self._raise_mapped_http_error(e)

    async def get_token_count(self, text: str) -> int:
        """Count tokens using Ollama's tokenizer endpoint.

        Falls back to word-based approximation if the tokenizer endpoint
        is unavailable.

        Args:
            text: The text to count tokens for.

        Returns:
            The estimated number of tokens in the text.
        """
        try:
            response = await self._client.post(
                "/api/tokenize",
                json={"model": self._model, "content": text},
            )
            response.raise_for_status()
            data = response.json()
            return len(data.get("tokens", []))
        except Exception:
            # Fallback to word-based approximation
            return len(text.split())

    def generate_with_usage_sync(self, prompt: str, **kwargs: Any) -> LLMResponse:
        """Generate text and return a full LLMResponse synchronously.

        This is a blocking helper for callers that are not running inside an
        event loop. Async callers must use ``generate_with_usage`` (the
        coroutine that every LLM provider exposes).

        Args:
            prompt: The input prompt.
            **kwargs: Optional parameter overrides.

        Returns:
            LLMResponse with content, model, usage, provider, and latency.

        Note:
            This method is synchronous for convenience. For async contexts,
            use ``generate_with_usage`` instead.
        """
        # Build request payload
        model = kwargs.get("model", self._model)
        temperature = kwargs.get("temperature", self._temperature)
        max_tokens = kwargs.get("max_tokens", self._max_tokens)

        options: dict[str, Any] = {"temperature": temperature}
        if max_tokens is not None:
            options["num_predict"] = max_tokens

        request = OllamaGenerateRequest(
            model=model,
            prompt=prompt,
            stream=False,
            options=options,
        )

        with httpx.Client(
            base_url=self._base_url,
            timeout=httpx.Timeout(self._timeout),
        ) as client:
            try:
                start_time = time.monotonic()
                response = client.post(
                    "/api/generate",
                    content=request.model_dump_json(),
                    headers={"Content-Type": "application/json"},
                )
                response.raise_for_status()
                latency_ms = (time.monotonic() - start_time) * 1000
            except httpx.ConnectError as e:
                raise ProviderConnectionError(
                    message=f"Failed to connect to Ollama server at {self._base_url}",
                    provider_name=self.name,
                    original_error=e,
                ) from e
            except httpx.HTTPStatusError as e:
                raise ProviderExecutionError(
                    message=f"Ollama API error: {e.response.status_code}",
                    provider_name=self.name,
                    original_error=e,
                ) from e
            except Exception as e:
                raise ProviderExecutionError(
                    message=f"Unexpected error calling Ollama: {str(e)}",
                    provider_name=self.name,
                    original_error=e,
                ) from e

            ollama_response = self._parse_generate_response(response, model=model)

        # Extract token usage from Ollama response metadata
        prompt_tokens = ollama_response.prompt_eval_count
        completion_tokens = ollama_response.eval_count
        total_tokens = prompt_tokens + completion_tokens

        usage = TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )

        return LLMResponse(
            content=ollama_response.response,
            model=model,
            usage=usage,
            provider=self.name,
            latency_ms=latency_ms,
        )

    @retry_with_backoff()
    async def generate_with_usage(self, prompt: str, **kwargs: Any) -> LLMResponse:
        """Generate text and return a full LLMResponse asynchronously.

        This is the canonical usage-returning entry point and matches the
        ``async def generate_with_usage`` signature exposed by every other LLM
        provider, so the evaluation pipeline can ``await`` it uniformly. It
        generates text and extracts token usage from Ollama's response metadata
        for accurate cost tracking.

        Args:
            prompt: The input prompt.
            **kwargs: Optional parameter overrides.

        Returns:
            LLMResponse with content, model, usage, provider, and latency.
        """
        model = kwargs.get("model", self._model)
        temperature = kwargs.get("temperature", self._temperature)
        max_tokens = kwargs.get("max_tokens", self._max_tokens)

        options: dict[str, Any] = {"temperature": temperature}
        if max_tokens is not None:
            options["num_predict"] = max_tokens

        request = OllamaGenerateRequest(
            model=model,
            prompt=prompt,
            stream=False,
            options=options,
        )

        try:
            start_time = time.monotonic()
            response = await self._client.post(
                "/api/generate",
                content=request.model_dump_json(),
                headers={"Content-Type": "application/json"},
            )
            response.raise_for_status()
            latency_ms = (time.monotonic() - start_time) * 1000
        except httpx.ConnectError as e:
            raise ProviderConnectionError(
                message=f"Failed to connect to Ollama server at {self._base_url}",
                provider_name=self.name,
                original_error=e,
            ) from e
        except httpx.HTTPStatusError as e:
            raise ProviderExecutionError(
                message=f"Ollama API error: {e.response.status_code}",
                provider_name=self.name,
                original_error=e,
            ) from e
        except Exception as e:
            raise ProviderExecutionError(
                message=f"Unexpected error calling Ollama: {str(e)}",
                provider_name=self.name,
                original_error=e,
            ) from e

        ollama_response = self._parse_generate_response(response, model=model)

        # Extract token usage from Ollama response metadata
        prompt_tokens = ollama_response.prompt_eval_count
        completion_tokens = ollama_response.eval_count
        total_tokens = prompt_tokens + completion_tokens

        usage = TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )

        return LLMResponse(
            content=ollama_response.response,
            model=model,
            usage=usage,
            provider=self.name,
            latency_ms=latency_ms,
        )

    async def generate_with_usage_async(
        self, prompt: str, **kwargs: Any
    ) -> LLMResponse:
        """Deprecated alias for :meth:`generate_with_usage`.

        Retained for backward compatibility with callers written against the
        old Ollama-only name. New code should ``await generate_with_usage``,
        which matches every other provider.
        """
        return await self.generate_with_usage(prompt, **kwargs)

    async def close(self) -> None:
        """Close the HTTP client and clean up resources."""
        await self._client.aclose()

    async def __aenter__(self) -> Ollama:
        """Async context manager entry."""
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        """Async context manager exit."""
        await self.close()

    def __repr__(self) -> str:
        """Return developer-friendly representation."""
        return (
            f"Ollama(base_url={self._base_url!r}, model={self._model!r}, "
            f"temperature={self._temperature}, max_tokens={self._max_tokens})"
        )
