"""A dataset's own metadata must not be read as run status (#460)."""

from __future__ import annotations

from typing import Any

import pytest

from openagent_eval.config.models import (
    Config,
    DatasetConfig,
    LLMConfig,
    MetricsConfig,
    RetrieverConfig,
)
from openagent_eval.core.pipeline import Pipeline
from openagent_eval.providers.llm.mock import MockLLMProvider

_METADATA = {"failed": True, "error": "E42", "total_tokens": 9, "topic": "printers"}


class _BrokenLLM(MockLLMProvider):
    async def generate_with_usage(self, prompt: str, **kwargs: Any) -> Any:
        raise RuntimeError("model down")


def _pipeline(llm: MockLLMProvider) -> Pipeline:
    config = Config(
        dataset=DatasetConfig(path="data.json"),
        llm=LLMConfig(provider="mock", model="mock-model"),
        retriever=RetrieverConfig(provider="mock"),
        metrics=MetricsConfig(),
    )
    return Pipeline(config, retriever=None, llm=llm, metrics=[])


@pytest.mark.asyncio
async def test_reserved_fields_are_renamed_on_a_successful_item() -> None:
    item = {"question": "Q?", "context": "C.", "metadata": dict(_METADATA)}

    result = await _pipeline(MockLLMProvider()).execute([item])

    metadata = result.results[0].metadata
    assert "failed" not in metadata
    assert "error" not in metadata
    assert metadata["dataset_failed"] is True
    assert metadata["dataset_error"] == "E42"
    assert metadata["dataset_total_tokens"] == 9
    assert metadata["topic"] == "printers"
    assert item["metadata"] == _METADATA


@pytest.mark.asyncio
async def test_a_failed_item_keeps_the_real_error_and_the_dataset_field() -> None:
    item = {"question": "Q?", "context": "C.", "metadata": dict(_METADATA)}

    result = await _pipeline(_BrokenLLM()).execute([item])

    metadata = result.results[0].metadata
    assert metadata["failed"] is True
    assert "model down" in metadata["error"]
    assert metadata["dataset_error"] == "E42"
    assert "total_tokens" not in metadata
