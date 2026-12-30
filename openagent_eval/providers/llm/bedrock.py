"""Amazon Bedrock text generation via the Converse API."""

from __future__ import annotations

import asyncio
import os
import time
from threading import Lock
from typing import TYPE_CHECKING, Any

from openagent_eval.exceptions.provider import (
    ProviderConnectionError,
    ProviderError,
    ProviderExecutionError,
)
from openagent_eval.providers.base.llm import LLMProvider
from openagent_eval.providers.base.retry import retry_after_seconds, retry_with_backoff
from openagent_eval.providers.models import LLMResponse, TokenUsage

if TYPE_CHECKING:
    from openagent_eval.config.models import LLMConfig


def _answer_text(message: dict[str, Any]) -> str:
    """Score only complete assistant text. Reasoning is separate from the answer."""
    if message["role"] != "assistant":
        raise ValueError("Expected an assistant response")
    parts: list[str] = []
    for block in message["content"]:
        if not isinstance(block, dict) or len(block) != 1:
            raise ValueError("Invalid content block")
        if "reasoningContent" in block:
            continue
        parts.append(block["text"])
    text = "".join(parts)
    if not text.strip():
        raise ValueError("Empty answer")
    return text


class Bedrock(LLMProvider):
    """Evaluate a model or inference profile with the AWS credential chain."""

    name = "bedrock"
    description = "Amazon Bedrock Converse"

    def __init__(
        self,
        config: LLMConfig | None = None,
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> None:
        if config is not None:
            if config.api_key is not None:
                raise ProviderError(
                    "Remove llm.api_key and configure AWS credentials for Bedrock.",
                    provider_name=self.name,
                )
            model = config.model
            temperature = config.temperature
            max_tokens = config.max_tokens
        if not model or not model.strip():
            raise ProviderError(
                "Provide a Bedrock model or inference profile ID.",
                provider_name=self.name,
            )
        self.model = model.strip()
        self.temperature = self._temperature(temperature)
        self.max_tokens = max_tokens
        self._client: Any = None
        self._client_lock = Lock()

    @property
    def model_name(self) -> str:
        """Return the configured Bedrock identifier, including any routing prefix."""
        return self.model

    def _temperature(self, value: float | None) -> float | None:
        if value is not None and (
            not isinstance(value, (int, float)) or not 0 <= value <= 1
        ):
            raise ProviderError(
                "Bedrock temperature must be between 0 and 1.", provider_name=self.name
            )
        return value

    def _service_error(self, response: dict[str, Any]) -> ProviderExecutionError:
        """Keep the status and delay for retries without logging the SDK message."""
        meta = response.get("ResponseMetadata", {})
        details = {"status_code": meta.get("HTTPStatusCode")}
        delay = retry_after_seconds(meta.get("HTTPHeaders", {}))
        if delay is not None:
            details["retry_after_seconds"] = delay
        code = response.get("Error", {}).get("Code", "ClientError")
        return ProviderExecutionError(
            f"Bedrock Converse failed ({code}).",
            provider_name=self.name,
            details=details,
        )

    def _converse(self, request: dict[str, Any]) -> dict[str, Any]:
        # Credential resolution can involve network I/O too. Keep it off the event loop.
        try:
            import boto3
            from botocore import exceptions as aws
            from botocore.config import Config
            from botocore.parsers import ResponseParserError
        except ImportError:
            raise ProviderError(
                'Install Bedrock support with pip install "openagent-eval[bedrock]".',
                provider_name=self.name,
            ) from None

        try:
            with self._client_lock:
                if self._client is None:
                    session = boto3.Session()
                    self._client = session.client(
                        "bedrock-runtime",
                        region_name=os.getenv("AWS_REGION") or session.region_name,
                        config=Config(
                            signature_version="v4",
                            ignore_configured_endpoint_urls=True,
                            # Allow the default evaluation window before a read timeout.
                            read_timeout=300,
                            retries={"total_max_attempts": 1},
                        ),
                    )
            response: dict[str, Any] = self._client.converse(**request)
            return response
        except aws.NoRegionError:
            raise ProviderError(
                "Set AWS_REGION, AWS_DEFAULT_REGION or a region in your AWS profile.",
                provider_name=self.name,
            ) from None
        except aws.ClientError as exc:
            raise self._service_error(exc.response) from None
        except ResponseParserError:
            raise ProviderExecutionError(
                "Bedrock returned an invalid response.", provider_name=self.name
            ) from None
        except (aws.ConnectionError, aws.HTTPClientError):
            raise ProviderConnectionError(
                "Could not reach Bedrock Runtime.", provider_name=self.name
            ) from None
        except aws.ParamValidationError:
            raise ProviderError(
                "Check the Bedrock model ID and request parameters.",
                provider_name=self.name,
            ) from None
        except aws.BotoCoreError as exc:
            # Provider errors appear in reports. Never include raw SDK messages.
            raise ProviderError(
                f"Check AWS credentials, profile and region ({type(exc).__name__}).",
                provider_name=self.name,
            ) from None

    async def generate(self, prompt: str, **kwargs: Any) -> str:
        """Generate the answer to an evaluation prompt."""
        return (await self.generate_with_usage(prompt, **kwargs)).content

    @retry_with_backoff()
    async def generate_with_usage(self, prompt: str, **kwargs: Any) -> LLMResponse:
        """Return a complete answer and Bedrock's reported usage for this call."""
        model = kwargs.get("model", self.model)
        request: dict[str, Any] = {
            "modelId": model,
            "messages": [{"role": "user", "content": [{"text": prompt}]}],
        }
        options = {
            "maxTokens": kwargs.get("max_tokens", self.max_tokens),
            "temperature": self._temperature(
                kwargs.get("temperature", self.temperature)
            ),
        }
        inference = {key: value for key, value in options.items() if value is not None}
        if inference:
            request["inferenceConfig"] = inference

        start = time.monotonic()
        result = await asyncio.to_thread(self._converse, request)
        stop = result.get("stopReason")
        if stop not in ("end_turn", "stop_sequence"):
            raise ProviderExecutionError(
                f"Bedrock returned an incomplete answer (stopReason: {stop}).",
                provider_name=self.name,
            )
        try:
            content = _answer_text(result["output"]["message"])
            usage = result["usage"]
            return LLMResponse(
                content=content,
                model=model,
                provider=self.name,
                latency_ms=(time.monotonic() - start) * 1000,
                usage=TokenUsage(
                    prompt_tokens=usage["inputTokens"],
                    completion_tokens=usage["outputTokens"],
                    total_tokens=usage["totalTokens"],
                ),
            )
        except (KeyError, TypeError, ValueError):
            raise ProviderExecutionError(
                "Bedrock returned invalid text or token usage.", provider_name=self.name
            ) from None

    async def get_token_count(self, text: str) -> int:
        """Estimate standalone text locally. Evaluations use the actual API counts."""
        return (len(text) + 3) // 4
