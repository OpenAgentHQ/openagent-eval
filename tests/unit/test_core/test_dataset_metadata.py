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
from openagent_eval.core.agent_pipeline import AgentPipeline
from openagent_eval.core.pipeline import Pipeline
from openagent_eval.diagnosis.trajectory import extract_trace
from openagent_eval.providers.base.agent import Agent
from openagent_eval.providers.llm.mock import MockLLMProvider
from openagent_eval.types.agent import AgentStep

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


_AGENT_METADATA = {
    "steps": 3,
    "stop_reason": "x",
    "failed": True,
    "actual_tool_calls": [{"name": "recorded", "arguments": {}}],
}


class _AnsweringAgent(Agent):
    async def step(self, task: str, history: Any) -> AgentStep:
        return AgentStep(answer="done")


class _BrokenAgent(Agent):
    async def step(self, task: str, history: Any) -> AgentStep:
        raise RuntimeError("agent down")


async def _run_agent(agent: Agent) -> dict[str, Any]:
    config = Config(
        dataset=DatasetConfig(path="data.json"),
        llm=LLMConfig(provider="mock", model="mock-model"),
        retriever=RetrieverConfig(provider="mock"),
        metrics=MetricsConfig(),
    )
    item = {"question": "Q?", "metadata": dict(_AGENT_METADATA)}
    result = await AgentPipeline(config, agent=agent, metrics=[]).execute([item])
    return result.results[0].metadata


def _assert_dataset_fields_kept(metadata: dict[str, Any]) -> None:
    for key, value in _AGENT_METADATA.items():
        assert metadata[f"dataset_{key}"] == value


@pytest.mark.asyncio
async def test_agent_fields_are_renamed_on_a_successful_item() -> None:
    metadata = await _run_agent(_AnsweringAgent())

    _assert_dataset_fields_kept(metadata)
    assert metadata["actual_tool_calls"] == []
    assert metadata["steps"] == 1
    assert metadata["stop_reason"] == "answer"
    assert "failed" not in metadata


@pytest.mark.asyncio
async def test_a_failed_agent_item_does_not_report_the_dataset_calls() -> None:
    metadata = await _run_agent(_BrokenAgent())

    _assert_dataset_fields_kept(metadata)
    assert metadata["failed"] is True
    assert extract_trace({"metadata": metadata}).actual == []


@pytest.mark.parametrize(
    "metadata",
    [
        {"dataset_failed": "source", "failed": False},
        {"failed": False, "dataset_failed": "source"},
    ],
)
def test_renaming_keeps_a_field_that_already_has_the_new_name(
    metadata: dict[str, Any],
) -> None:
    renamed = _pipeline(MockLLMProvider())._dataset_metadata({"metadata": metadata})

    assert renamed == {"dataset_failed": "source", "dataset_dataset_failed": False}
