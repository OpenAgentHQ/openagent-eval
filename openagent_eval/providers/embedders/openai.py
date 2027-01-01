"""Async OpenAI embeddings for client-side retrieval."""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING, Any

from openagent_eval.exceptions.provider import (
    ProviderConnectionError,
    ProviderError,
    ProviderExecutionError,
)
from openagent_eval.providers._api_keys import clean_api_key
from openagent_eval.providers.embedders.base import Embedder

if TYPE_CHECKING:
    from openai.types import Embedding


class OpenAIEmbedder(Embedder):
    """Embed documents and queries with the same OpenAI model and vector width."""

    name = "openai"
    description = "OpenAI text embeddings"
    SETTINGS_KEYS = frozenset({"dimensions"})
    # Even 32 maximum-length inputs (8,192 tokens each) fit under 300,000.
    _BATCH_SIZE = 32

    def __init__(self, model: str, dimensions: int | None = None) -> None:
        """Read the key from OPENAI_API_KEY only when this provider is selected."""
        if not model.strip():
            raise ProviderError("Set a non-empty embedding model", self.name)
        if dimensions is not None and (
            isinstance(dimensions, bool)
            or not isinstance(dimensions, int)
            or dimensions < 1
        ):
            raise ProviderError("dimensions must be a positive integer", self.name)
        key = clean_api_key(os.getenv("OPENAI_API_KEY"), self.name)
        if not key:
            raise ProviderConnectionError(
                "Set OPENAI_API_KEY for embeddings", self.name
            )
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:
            raise ProviderError(
                "OpenAI embeddings require the openai package. "
                "Install openagent-eval[providers].",
                self.name,
            ) from exc
        self.model_name = model
        self._client_type = AsyncOpenAI
        self._api_key = key
        self._requested_dimensions = dimensions
        self.dimension = dimensions

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed in batches, preserving input order even for reordered responses."""
        if not texts:
            return []
        if any(not isinstance(text, str) or not text for text in texts):
            raise ProviderError("Embedding inputs must be non-empty strings", self.name)

        options: dict[str, Any] = {}
        if self._requested_dimensions is not None:
            options["dimensions"] = self._requested_dimensions
        vectors: list[list[float]] = []
        try:
            # Embedders have no shutdown hook. Reuse one client across all batches.
            async with self._client_type(api_key=self._api_key) as client:
                for start in range(0, len(texts), self._BATCH_SIZE):
                    batch = texts[start : start + self._BATCH_SIZE]
                    response = await client.embeddings.create(
                        input=batch,
                        model=self.model_name,
                        encoding_format="float",
                        **options,
                    )
                    vectors.extend(self._ordered_vectors(response.data, len(batch)))
        except ProviderError:
            raise
        except Exception as exc:
            # SDK errors may quote request data. Reports only need the failure kind.
            raise ProviderExecutionError(
                f"OpenAI embedding request failed ({type(exc).__name__})", self.name
            ) from None
        return vectors

    def _ordered_vectors(self, rows: list[Embedding], size: int) -> list[list[float]]:
        """Indices refer to this batch. A missing or duplicate row would shift documents."""
        ordered = sorted(rows, key=lambda row: row.index)
        if len(ordered) != size or any(
            type(row.index) is not int or row.index != index
            for index, row in enumerate(ordered)
        ):
            raise ProviderExecutionError(
                "Invalid embedding response indices", self.name
            )
        width = self.dimension or len(ordered[0].embedding)
        if not width or any(
            len(row.embedding) != width or not all(map(math.isfinite, row.embedding))
            for row in ordered
        ):
            raise ProviderExecutionError(
                "Invalid embedding vector or dimension", self.name
            )
        self.dimension = width
        return [row.embedding for row in ordered]
