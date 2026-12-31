"""Tests for local disk LLM response cache and Pipeline/Engine integration."""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

import pytest

from openagent_eval.config.models import (
    Config,
    DatasetConfig,
    LLMConfig,
    MetricsConfig,
    RetrieverConfig,
)
from openagent_eval.core.cache import ResponseCache
from openagent_eval.core.engine import Engine
from openagent_eval.core.pipeline import Pipeline
from openagent_eval.providers.llm.mock import MockLLMProvider
from openagent_eval.providers.models import LLMResponse, TokenUsage


class _CountingStubLLM:
    name = "openai"
    model_name = "gpt-4o-mini"

    def __init__(self, delay_seconds: float = 0.02) -> None:
        self.calls = 0
        self.delay_seconds = delay_seconds

    async def generate_with_usage(self, prompt: str, **_: Any) -> LLMResponse:
        del prompt
        self.calls += 1
        if self.delay_seconds > 0:
            await asyncio.sleep(self.delay_seconds)
        return LLMResponse(
            content=f"answer-{self.calls}",
            model=self.model_name,
            provider=self.name,
            usage=TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
            latency_ms=self.delay_seconds * 1000.0,
        )


class _StubRetriever:
    name = "mock"

    async def retrieve(self, query: str, **_: Any) -> list[Any]:
        del query
        return []


class TestResponseCacheUnit:
    """Unit tests for ResponseCache."""

    def test_round_trip_and_key_isolation(self, tmp_path: Path) -> None:
        cache = ResponseCache(cache_dir=tmp_path)
        usage = TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        cache.set("openai", "gpt-4o", "hello", "world", usage=usage, latency_ms=5.0)

        hit = cache.get("openai", "gpt-4o", "hello")
        assert hit is not None
        content, loaded_usage = hit
        assert content == "world"
        assert loaded_usage == usage

        assert cache.get("openai", "gpt-4o-mini", "hello") is None
        assert cache.get("anthropic", "gpt-4o", "hello") is None
        assert cache.get("openai", "gpt-4o", "other") is None

    def test_corrupt_cache_file_returns_none(self, tmp_path: Path) -> None:
        cache = ResponseCache(cache_dir=tmp_path)
        key = cache.build_key("openai", "gpt-4o", "broken")
        cache.cache_dir.mkdir()
        (cache.cache_dir / f"{key}.json").write_text(
            "{not valid json", encoding="utf-8"
        )
        assert cache.get("openai", "gpt-4o", "broken") is None

    def test_disabled_cache_never_writes_or_reads(self, tmp_path: Path) -> None:
        target = tmp_path / "disabled"
        cache = ResponseCache(cache_dir=target, enabled=False)
        cache.set("openai", "gpt-4o", "hi", "there")
        assert not target.exists()
        assert cache.get("openai", "gpt-4o", "hi") is None

    @pytest.mark.parametrize(
        ("payload", "expected"),
        [
            ('{"content": null}', None),
            ('{"content": []}', None),
            ('{"content": {}}', None),
            ('{"content": ""}', ("", None)),
        ],
    )
    def test_cache_validates_content_type(
        self, tmp_path: Path, payload: str, expected: tuple[str, None] | None
    ) -> None:
        cache = ResponseCache(cache_dir=tmp_path)
        key = cache.build_key("openai", "gpt-4o", "hello")
        cache.cache_dir.mkdir()
        (cache.cache_dir / f"{key}.json").write_text(payload, encoding="utf-8")
        assert cache.get("openai", "gpt-4o", "hello") == expected

    def test_clear_deletes_entries(self, tmp_path: Path) -> None:
        cache = ResponseCache(cache_dir=tmp_path)
        cache.set("openai", "gpt-4o", "p1", "a1")
        cache.set("openai", "gpt-4o", "p2", "a2")
        report = tmp_path / "evaluation-report.json"
        report.write_text("{}", encoding="utf-8")
        adjacent = cache.cache_dir / "unrelated.json"
        adjacent.write_text("{}", encoding="utf-8")
        assert cache.clear() == 2
        assert report.read_text(encoding="utf-8") == "{}"
        assert adjacent.read_text(encoding="utf-8") == "{}"
        assert cache.get("openai", "gpt-4o", "p1") is None


def _pipeline(
    tmp_path: Path, llm: Any, *, temperature: float = 0.1, cache: bool = True
) -> Pipeline:
    return Pipeline(
        Config(
            dataset=DatasetConfig(path="unused.json"),
            llm=LLMConfig(provider="mock", model="test", temperature=temperature),
            cache=cache,
            cache_dir=str(tmp_path),
        ),
        llm=llm,
    )


async def test_compatible_servers_do_not_share_cached_answers(tmp_path: Path) -> None:
    llm = _CountingStubLLM(delay_seconds=0)
    llm.name = "openai_compatible"
    for port in (8000, 8001, 8000):
        pipeline = _pipeline(tmp_path, llm)
        pipeline.config.llm = LLMConfig(
            provider=llm.name,
            model=llm.model_name,
            base_url=f"http://localhost:{port}/v1",
        )
        await pipeline.execute([{"question": "q"}])
    assert llm.calls == 2


async def test_cache_toggle_controls_lookups_and_writes(tmp_path: Path) -> None:
    llm = _CountingStubLLM(delay_seconds=0)
    pipeline = _pipeline(tmp_path, llm, cache=False)
    rows = [{"question": "q"}]
    disabled = await pipeline.execute(rows)
    assert disabled.summary["cache_misses"] == 0
    assert not (tmp_path / "responses-v2").exists()

    pipeline.config.cache = True
    cold = await pipeline.execute(rows)
    warm = await pipeline.execute(rows)
    assert cold.summary["cache_misses"] == 1
    assert warm.summary["cache_hits"] == 1
    assert warm.results[0].answer == cold.results[0].answer
    assert llm.calls == 2

    pipeline.config.cache = False
    disabled = await pipeline.execute(rows)
    assert disabled.summary["cache_hits"] == 0
    assert llm.calls == 3


async def test_cache_write_failure_preserves_provider_response(tmp_path: Path) -> None:
    cache_path = tmp_path / "regular-file"
    cache_path.touch()
    result = await _pipeline(cache_path, _CountingStubLLM(delay_seconds=0.025)).execute(
        [{"question": "q"}]
    )
    assert result.errors == []
    assert result.results[0].answer == "answer-1"
    assert result.results[0].metadata["total_tokens"] == 150
    assert result.results[0].metadata["latency_ms"] == 25.0


async def test_cache_write_failures_warn_once_per_run(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cache_path = tmp_path / "regular-file"
    cache_path.touch()
    pipeline = _pipeline(cache_path, _CountingStubLLM(delay_seconds=0))

    with caplog.at_level(logging.DEBUG, logger="openagent_eval.core.pipeline"):
        result = await pipeline.execute([{"question": f"q{i}"} for i in range(3)])
        again = await pipeline.execute([{"question": f"r{i}"} for i in range(2)])

    assert result.errors == again.errors == []
    writes = [
        r for r in caplog.records if "Could not write response cache" in r.getMessage()
    ]
    # Each run warns about its first failure.
    assert [r.levelno for r in writes] == [
        logging.WARNING,
        logging.DEBUG,
        logging.DEBUG,
        logging.WARNING,
        logging.DEBUG,
    ]


async def test_cache_reads_and_writes_run_off_the_event_loop(tmp_path: Path) -> None:
    pipeline = _pipeline(tmp_path, _CountingStubLLM(delay_seconds=0))
    cache = pipeline._response_cache()
    loop_thread = threading.get_ident()
    threads: list[int] = []
    for name in ("get", "set"):
        method = getattr(cache.backend, name)

        def record(*args: Any, _method: Any = method) -> Any:
            threads.append(threading.get_ident())
            return _method(*args)

        setattr(cache.backend, name, record)

    await pipeline.execute([{"question": "q"}])

    assert len(threads) == 2
    assert loop_thread not in threads


async def test_cache_distinguishes_mock_answers_for_same_question(
    tmp_path: Path,
) -> None:
    pipeline = _pipeline(tmp_path, MockLLMProvider())
    rows = [
        {"question": "q", "ground_truth": "first"},
        {"question": "q", "ground_truth": "second"},
    ]
    first = await pipeline.execute(rows)
    second = await pipeline.execute(rows)
    assert [row.answer for row in first.results] == ["first", "second"]
    assert first.summary["cache_misses"] == 2
    assert [row.answer for row in second.results] == ["first", "second"]
    assert second.summary["cache_hits"] == 2


@pytest.mark.parametrize(
    ("setting", "first", "second"),
    [
        ("temperature", 0.1, 0.9),
        ("max_tokens", 16, 32),
    ],
)
async def test_cache_distinguishes_effective_generation_settings(
    tmp_path: Path, setting: str, first: float, second: float
) -> None:
    llm = _CountingStubLLM(delay_seconds=0)
    rows = [{"question": "q"}]
    setattr(llm, setting, first)
    pipeline = _pipeline(tmp_path, llm)
    await pipeline.execute(rows)
    setattr(llm, setting, second)
    result = await pipeline.execute(rows)
    assert result.results[0].answer == "answer-2"
    assert result.summary["cache_misses"] == 1


async def test_overlapping_executions_keep_independent_cache_counts(
    tmp_path: Path,
) -> None:
    started, resume = asyncio.Event(), asyncio.Event()

    class PausedProvider(_CountingStubLLM):
        async def generate_with_usage(self, prompt: str, **kwargs: Any) -> LLMResponse:
            if "paused question" in prompt:
                started.set()
                await resume.wait()
            return await super().generate_with_usage(prompt, **kwargs)

    pipeline = _pipeline(tmp_path, PausedProvider(delay_seconds=0))
    pending = asyncio.create_task(pipeline.execute([{"question": "paused question"}]))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        second = await pipeline.execute([{"question": "new"}, {"question": "other"}])
    finally:
        resume.set()
        first = await pending
    assert first.summary["cache_misses"] == 1
    assert second.summary["cache_misses"] == 2


class TestPipelineResponseCache:
    """Integration tests for Engine/Pipeline response caching."""

    @pytest.mark.asyncio
    async def test_second_run_hits_cache_with_zero_api_tokens(
        self, tmp_path: Path
    ) -> None:
        dataset = [
            {"question": "Q1?", "ground_truth": "answer-1", "context": "ctx"},
            {"question": "Q2?", "ground_truth": "answer-2", "context": "ctx"},
        ]
        config = Config(
            dataset=DatasetConfig(path="unused.json"),
            llm=LLMConfig(provider="openai", model="gpt-4o-mini"),
            retriever=RetrieverConfig(provider="mock"),
            metrics=MetricsConfig(
                retrieval=[],
                generation=["exact_match"],
                performance=["latency"],
                cost=["token_count"],
            ),
            cache=True,
            cache_dir=str(tmp_path / "cache"),
        )

        llm = _CountingStubLLM(delay_seconds=0.025)
        engine = Engine(config, retriever=_StubRetriever(), llm=llm)
        try:
            first = await engine.run(dataset)
            second = await engine.run(dataset)
        finally:
            engine.shutdown()

        assert llm.calls == 2
        assert first.summary["cache_hits"] == 0
        assert first.summary["cache_misses"] == 2
        assert first.summary["cache_hit_rate"] == 0.0
        assert first.summary["total_tokens"] == 300

        assert second.summary["cache_hits"] == 2
        assert second.summary["cache_misses"] == 0
        assert second.summary["cache_hit_rate"] == pytest.approx(1.0)
        assert second.summary["total_tokens"] == 0
        assert (
            second.summary["average_latency_ms"] < first.summary["average_latency_ms"]
        )
        assert [r.answer for r in second.result.results] == [
            r.answer for r in first.result.results
        ]
        # Cached answers cost nothing, so a warm run is fully priced at $0
        # rather than reported as unpriced.
        assert all(r.metadata["cached"] for r in second.result.results)
        assert not any(r.metadata["cached"] for r in first.result.results)
        assert second.summary["total_estimated_cost_usd"] == 0.0
        assert second.summary["unpriced_items"] == 0
        assert first.summary["total_estimated_cost_usd"] > 0.0

        # Latency and token scores count real model calls only: a warm run
        # leaves them unscored instead of reporting a near-perfect cache read.
        assert set(first.summary["metrics_summary"]) == {
            "exact_match",
            "latency",
            "token_count",
        }
        assert set(second.summary["metrics_summary"]) == {"exact_match"}
        for item in second.result.results:
            assert set(item.metrics) == {"exact_match"}
            assert item.metadata["metric_skipped"] == {
                "latency": "Not scored: cached answer",
                "token_count": "Not scored: cached answer",
            }
        assert second.result.summary["skipped_metrics"] == {
            "latency": 2,
            "token_count": 2,
        }
        assert first.result.summary["skipped_metrics"] == {}
        assert second.summary["skipped_metrics"] == {"latency": 2, "token_count": 2}

        from openagent_eval.reports.json_report import JSONReport
        from openagent_eval.reports.markdown import MarkdownReport
        from openagent_eval.reports.terminal import TerminalReport

        note = "Not scored: latency (2 items), token_count (2 items)"
        assert note in MarkdownReport().generate(second)
        assert note in TerminalReport().generate(second)
        assert "Not scored" not in TerminalReport().generate(first)
        import json

        assert json.loads(JSONReport().generate(second))["summary"][
            "skipped_metrics"
        ] == {"latency": 2, "token_count": 2}

    @pytest.mark.asyncio
    async def test_cache_false_disables_caching_completely(
        self, tmp_path: Path
    ) -> None:
        dataset = [{"question": "Q1?", "ground_truth": "answer-1", "context": "ctx"}]
        cache_dir = tmp_path / "no-cache"
        config = Config(
            dataset=DatasetConfig(path="unused.json"),
            llm=LLMConfig(provider="openai", model="gpt-4o-mini"),
            retriever=RetrieverConfig(provider="mock"),
            metrics=MetricsConfig(retrieval=[], generation=[], performance=[], cost=[]),
            cache=False,
            cache_dir=str(cache_dir),
        )

        llm = _CountingStubLLM(delay_seconds=0.0)
        engine = Engine(config, retriever=_StubRetriever(), llm=llm)
        try:
            first = await engine.run(dataset)
            second = await engine.run(dataset)
        finally:
            engine.shutdown()

        assert llm.calls == 2
        assert first.summary["cache_hits"] == 0
        assert second.summary["cache_hits"] == 0
        assert not cache_dir.exists()


def test_cache_is_off_by_default() -> None:
    config = Config(
        dataset=DatasetConfig(path="unused.json"),
        llm=LLMConfig(provider="mock", model="test"),
    )
    assert config.cache is False


def test_reports_show_skips_when_no_metric_was_scored() -> None:
    """A fully cached run that only gates latency still says what was skipped."""
    from types import SimpleNamespace

    from openagent_eval.core.pipeline import PipelineResult
    from openagent_eval.reports.markdown import MarkdownReport
    from openagent_eval.reports.terminal import TerminalReport

    config = Config(
        dataset=DatasetConfig(path="unused.json"),
        llm=LLMConfig(provider="mock", model="mock"),
        retriever=RetrieverConfig(provider="mock"),
    )
    report = SimpleNamespace(
        config=config,
        result=PipelineResult(),
        summary={
            "total_items": 1,
            "metrics_summary": {},
            "skipped_metrics": {"latency": 1},
        },
        metadata={},
    )
    note = "Not scored: latency (1 item)"
    assert note in MarkdownReport().generate(report)
    assert note in TerminalReport().generate(report)


@pytest.mark.asyncio
async def test_failed_item_does_not_carry_dataset_skip_metadata(
    tmp_path: Path,
) -> None:
    """A dataset field named metric_skipped can't break the run summary."""

    class _FailingLLM:
        name = "mock"
        model_name = "mock"

        async def generate_with_usage(self, prompt: str, **_: Any) -> LLMResponse:
            raise RuntimeError("boom")

    pipeline = _pipeline(tmp_path, _FailingLLM(), cache=False)
    result = await pipeline.execute(
        [{"question": "q", "metadata": {"metric_skipped": 7}}]
    )

    assert result.results[0].metadata["failed"] is True
    assert result.results[0].metadata["metric_skipped"] == {}
    assert result.summary["skipped_metrics"] == {}


@pytest.mark.asyncio
async def test_failed_item_is_not_scored_by_call_metrics(tmp_path: Path) -> None:
    """A failed call gets no latency, token or cost score, not a 0.0 placeholder.

    In a cached run the placeholder could be the only latency value, so a gate
    like ``latency <= 0.2`` would pass on a call that never happened.
    """
    from openagent_eval.metrics.cost.estimate import CostEstimateMetric
    from openagent_eval.metrics.cost.tokens import TokenCountMetric
    from openagent_eval.metrics.generation.exact_match import ExactMatch
    from openagent_eval.metrics.performance.latency import LatencyMetric

    class _FailOnSecondLLM(_CountingStubLLM):
        async def generate_with_usage(self, prompt: str, **kwargs: Any) -> Any:
            if "Q2" in prompt:
                raise RuntimeError("provider down")
            return await super().generate_with_usage(prompt, **kwargs)

    config = Config(
        dataset=DatasetConfig(path="unused.json"),
        llm=LLMConfig(provider="openai", model="gpt-4o-mini"),
        cache=True,
        cache_dir=str(tmp_path),
    )
    metrics = [
        ("exact_match", ExactMatch()),
        ("latency", LatencyMetric()),
        ("token_count", TokenCountMetric()),
        ("cost_estimate", CostEstimateMetric()),
    ]
    dataset = [
        {"question": "Q1", "ground_truth": "answer-1"},
        {"question": "Q2", "ground_truth": "x"},
    ]
    llm = _FailOnSecondLLM(delay_seconds=0)
    pipeline = Pipeline(config, llm=llm, metrics=metrics)
    await pipeline.execute(dataset[:1])  # warm the cache for Q1

    result = await pipeline.execute(dataset)

    cached, failed = result.results
    assert cached.metadata["cached"] is True
    assert failed.metadata["failed"] is True
    assert failed.metrics == {"exact_match": 0.0}
    assert failed.metadata["metric_skipped"] == {
        "latency": "Not scored: item failed",
        "token_count": "Not scored: item failed",
        "cost_estimate": "Not scored: item failed",
    }
    # Neither item has a latency score: one was cached, one failed.
    assert "latency" not in result.summary["metrics"]
    assert result.summary["skipped_metrics"]["latency"] == 2
    assert result.summary["metrics"]["exact_match"] == pytest.approx(0.5)
    assert len(result.errors) == 1
