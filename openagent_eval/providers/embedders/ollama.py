"""Local dense embeddings through the Ollama REST API."""

from __future__ import annotations

from math import isfinite

import httpx
from pydantic import TypeAdapter, ValidationError

from openagent_eval.exceptions.provider import (
    ProviderConnectionError,
    ProviderError,
    ProviderExecutionError,
)
from openagent_eval.providers.embedders.base import Embedder

_VECTOR_BATCH = TypeAdapter(list[list[float]])


class OllamaEmbedder(Embedder):
    """Generate vectors with a locally running Ollama embedding model.

    A client is opened only for a non-empty embedding call and is reused
    across its batches. The embedding dimension is learned from the first
    successful response, without contacting the server at construction time.
    """

    name: str = "ollama"
    description: str = "Ollama local embedding model"
    SETTINGS_KEYS: frozenset[str] = frozenset({"base_url", "batch_size", "timeout"})

    def __init__(
        self,
        model: str = "nomic-embed-text",
        base_url: str = "http://localhost:11434",
        batch_size: int = 32,
        timeout: float = 120.0,
    ) -> None:
        """Configure the embedding model, server URL, batch size and timeout."""
        if not isinstance(model, str) or not model.strip():
            raise ProviderError("model must be a non-empty string", self.name)
        if not isinstance(base_url, str) or not base_url.strip():
            raise ProviderError("base_url must be a non-empty HTTP(S) URL", self.name)
        try:
            url = httpx.URL(base_url)
        except (httpx.InvalidURL, ValueError):
            raise ProviderError(
                "base_url must be a valid HTTP(S) URL", self.name
            ) from None
        if url.scheme not in {"http", "https"} or not url.host:
            raise ProviderError("base_url must be a valid HTTP(S) URL", self.name)
        # Reject even empty query/fragment delimiters; encoded delimiters
        # in the path or userinfo remain valid.
        if "?" in base_url or "#" in base_url:
            raise ProviderError(
                "base_url must not contain a query or fragment", self.name
            )
        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size <= 0
        ):
            raise ProviderError("batch_size must be a positive integer", self.name)
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
            raise ProviderError("timeout must be a positive finite number", self.name)
        try:
            valid_timeout = isfinite(timeout) and timeout > 0
        except OverflowError:
            valid_timeout = False
        if not valid_timeout:
            raise ProviderError("timeout must be a positive finite number", self.name)
        self.model_name = model
        # Keep userinfo out of request URLs (including HTTPX logs and errors)
        # while preserving HTTP Basic authentication for a secured server.
        self._base_url = str(url.copy_with(username=None, password=None)).rstrip("/")
        self._auth = (
            (url.username, url.password) if url.username or url.password else None
        )
        self._batch_size = batch_size
        self._timeout = timeout

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed texts in order, splitting large inputs into bounded batches."""
        if not texts:
            return []

        vectors: list[list[float]] = []
        async with httpx.AsyncClient(
            base_url=self._base_url, timeout=self._timeout, auth=self._auth
        ) as client:
            for start in range(0, len(texts), self._batch_size):
                batch = texts[start : start + self._batch_size]
                vectors.extend(await self._embed_batch(client, batch))

        dimension = len(vectors[0])
        if (self.dimension is not None and dimension != self.dimension) or any(
            len(vector) != dimension for vector in vectors
        ):
            raise ProviderExecutionError(
                "Ollama returned inconsistent embedding dimensions", self.name
            )
        self.dimension = dimension
        return vectors

    async def _embed_batch(
        self, client: httpx.AsyncClient, batch: list[str]
    ) -> list[list[float]]:
        try:
            response = await client.post(
                "/api/embed", json={"model": self.model_name, "input": batch}
            )
            response.raise_for_status()
        except httpx.RequestError as exc:
            # Transport error text can include credentials supplied to the client.
            raise ProviderConnectionError(
                f"Could not reach Ollama at {self._base_url} ({type(exc).__name__}). "
                "Make sure Ollama is running and the server URL is correct.",
                self.name,
            ) from None
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            message = f"Ollama embedding API returned HTTP {status}"
            if status == 404:
                message += (
                    f". Ensure the embedding model {self.model_name!r} is "
                    f"available (ollama pull {self.model_name}) and the server "
                    "supports /api/embed."
                )
            raise ProviderExecutionError(message, self.name) from None

        return self._parse_embeddings(response, len(batch))

    def _parse_embeddings(
        self, response: httpx.Response, count: int
    ) -> list[list[float]]:
        try:
            payload = response.json()
            if not isinstance(payload, dict):
                raise ValueError("Expected a JSON object")
            vectors = _VECTOR_BATCH.validate_python(
                payload.get("embeddings"), strict=True
            )
        except (ValueError, ValidationError) as exc:
            raise ProviderExecutionError(
                "Ollama returned an invalid embeddings response",
                self.name,
                original_error=exc,
            ) from exc
        if len(vectors) != count:
            raise ProviderExecutionError(
                "Ollama must return exactly one embedding per input", self.name
            )
        if any(
            not vector or not all(isfinite(value) for value in vector)
            for vector in vectors
        ):
            raise ProviderExecutionError(
                "Ollama returned an empty or non-finite embedding", self.name
            )
        return vectors
