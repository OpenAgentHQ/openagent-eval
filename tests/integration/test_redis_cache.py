"""End-to-end check that a Redis response cache is shared between engines.

Uses fakeredis as the test Redis instance (#357).
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from openagent_eval.config.models import (
    Config,
    DatasetConfig,
    LLMConfig,
    MetricsConfig,
    RetrieverConfig,
)
from openagent_eval.core.cache import RedisCacheBackend
from openagent_eval.core.engine import Engine
from openagent_eval.providers.models import LLMResponse, TokenUsage

fakeredis = pytest.importorskip("fakeredis")
redis = pytest.importorskip("redis")

pytestmark = pytest.mark.integration


class _CountingLLM:
    name = "openai"
    model_name = "gpt-4o-mini"

    def __init__(self) -> None:
        self.calls = 0

    async def generate_with_usage(self, prompt: str, **_: Any) -> LLMResponse:
        del prompt
        self.calls += 1
        await asyncio.sleep(0)
        return LLMResponse(
            content=f"answer-{self.calls}",
            model=self.model_name,
            provider=self.name,
            usage=TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
            latency_ms=20.0,
        )


class _EmptyRetriever:
    name = "mock"

    async def retrieve(self, query: str, **_: Any) -> list[Any]:
        del query
        return []


def _config() -> Config:
    return Config(
        dataset=DatasetConfig(path="unused.json"),
        llm=LLMConfig(provider="openai", model="gpt-4o-mini"),
        retriever=RetrieverConfig(provider="mock"),
        metrics=MetricsConfig(retrieval=[], generation=["exact_match"]),
        cache=True,
        cache_backend="redis",
        cache_url="redis://cache.test:6379/0",
    )


async def _run(llm: _CountingLLM, dataset: list[dict[str, Any]]) -> Any:
    engine = Engine(_config(), retriever=_EmptyRetriever(), llm=llm)
    try:
        return await engine.run(dataset)
    finally:
        engine.shutdown()


async def test_two_machines_share_one_redis_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = fakeredis.FakeServer()
    monkeypatch.setattr(
        RedisCacheBackend,
        "_connect",
        staticmethod(lambda url: fakeredis.FakeRedis(server=server)),
    )
    dataset = [
        {"question": "Q1?", "ground_truth": "answer-1"},
        {"question": "Q2?", "ground_truth": "answer-2"},
    ]

    first_llm, second_llm = _CountingLLM(), _CountingLLM()
    first = await _run(first_llm, dataset)
    second = await _run(second_llm, dataset)

    assert first_llm.calls == 2
    assert second_llm.calls == 0
    assert first.summary["cache_misses"] == 2
    assert second.summary["cache_hits"] == 2
    assert second.summary["total_tokens"] == 0
    assert [r.answer for r in second.result.results] == [
        r.answer for r in first.result.results
    ]
    keys = fakeredis.FakeRedis(server=server).keys("openagent_eval:responses-v2:*")
    assert len(keys) == 2


async def test_unreachable_redis_still_completes_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = fakeredis.FakeServer()
    server.connected = False
    monkeypatch.setattr(
        RedisCacheBackend,
        "_connect",
        staticmethod(lambda url: fakeredis.FakeRedis(server=server)),
    )
    llm = _CountingLLM()
    result = await _run(llm, [{"question": "Q1?", "ground_truth": "answer-1"}])

    assert llm.calls == 1
    assert result.result.errors == []
    assert result.result.results[0].answer == "answer-1"
