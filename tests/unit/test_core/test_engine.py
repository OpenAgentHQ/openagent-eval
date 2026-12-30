"""Tests for the core module."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest

from openagent_eval import __version__
from openagent_eval.cli.utils.helpers import execute_evaluation
from openagent_eval.core.engine import Engine
from openagent_eval.core.executor import Executor
from openagent_eval.core.pipeline import EvaluationResult, Pipeline, PipelineResult
from openagent_eval.core.registry import Registry
from openagent_eval.exceptions import ConfigurationError, PluginNotFoundError
from openagent_eval.exceptions.metric import MetricNotFoundError
from openagent_eval.exceptions.provider import ProviderError

if TYPE_CHECKING:
    from openagent_eval.config.models import Config


class TestRegistry:
    """Tests for the plugin registry."""

    def test_register_metric(self) -> None:
        """Test registering a metric."""
        registry = Registry()

        class FakeMetric:
            name = "fake_metric"

        registry.register_metric("fake_metric", FakeMetric)
        assert "fake_metric" in registry.list_metrics()

    def test_get_metric(self) -> None:
        """Test getting a registered metric."""
        registry = Registry()

        class FakeMetric:
            name = "fake_metric"

        registry.register_metric("fake_metric", FakeMetric)
        metric_class = registry.get_metric("fake_metric")
        assert metric_class is FakeMetric

    def test_get_metric_not_found(self) -> None:
        """Test getting a non-existent metric."""
        registry = Registry()
        with pytest.raises(PluginNotFoundError):
            registry.get_metric("nonexistent")

    def test_register_provider(self) -> None:
        """Test registering a provider."""
        registry = Registry()

        class FakeProvider:
            name = "fake_provider"

        registry.register_provider("fake_provider", FakeProvider)
        assert "fake_provider" in registry.list_providers()

    def test_get_provider_not_found(self) -> None:
        """Test getting a non-existent provider."""
        registry = Registry()
        with pytest.raises(PluginNotFoundError):
            registry.get_provider("nonexistent")


class TestExecutor:
    """Tests for the async executor."""

    def test_init(self) -> None:
        """Test executor initialization."""
        executor = Executor(max_workers=2, timeout=60.0)
        assert executor.max_workers == 2
        assert executor.timeout == 60.0


class TestPipeline:
    """Tests for the evaluation pipeline."""

    def test_init(self, sample_config: Config) -> None:
        """Test pipeline initialization."""
        pipeline = Pipeline(sample_config)
        assert pipeline.config is sample_config

    @pytest.mark.asyncio
    async def test_execute(
        self, sample_config: Config, sample_dataset: list[dict]
    ) -> None:
        """Test pipeline execution."""
        pipeline = Pipeline(sample_config)
        result = await pipeline.execute(sample_dataset)
        assert isinstance(result, PipelineResult)
        assert len(result.results) == len(sample_dataset)

    @pytest.mark.asyncio
    async def test_execute_empty_dataset(self, sample_config: Config) -> None:
        """Test pipeline execution with empty dataset."""
        pipeline = Pipeline(sample_config)
        result = await pipeline.execute([])
        assert isinstance(result, PipelineResult)
        assert len(result.results) == 0

    @pytest.mark.asyncio
    async def test_item_error_records_error_type(self, sample_config: Config) -> None:
        """C3: per-item failures must record the real exception type under
        'error_type' (not the legacy 'type' key) so reports don't collapse to
        'Unknown'."""
        pipeline = Pipeline(sample_config)

        class BoomError(Exception):
            pass

        async def _boom(*_: object, **__: object) -> object:
            raise BoomError("retrieval failed")

        pipeline._retrieve = _boom  # type: ignore[assignment]

        result = PipelineResult()
        await pipeline._evaluate_item({"question": "q"}, result)

        assert len(result.errors) == 1
        err = result.errors[0]
        assert err["error_type"] == "BoomError"
        assert "type" not in err


class TestEngine:
    """Tests for the evaluation engine."""

    def test_init(self, sample_config: Config) -> None:
        """Test engine initialization."""
        engine = Engine(sample_config)
        assert engine.config is sample_config
        assert isinstance(engine.registry, Registry)
        assert isinstance(engine.executor, Executor)
        assert isinstance(engine.pipeline, Pipeline)

    def test_init_raises_when_llm_cannot_be_built(
        self, sample_config: Config, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A missing LLM must not produce a run that scores empty answers."""

        def _missing_sdk(config: object) -> None:
            raise ImportError("No module named 'openai'")

        monkeypatch.setattr("openagent_eval.core.engine.get_llm_provider", _missing_sdk)

        with pytest.raises(ProviderError, match="No module named 'openai'"):
            Engine(sample_config)

    @pytest.mark.asyncio
    async def test_run(self, sample_config: Config, sample_dataset: list[dict]) -> None:
        """Test engine execution."""
        engine = Engine(sample_config)
        report = await engine.run(sample_dataset)
        assert report.config is sample_config
        assert report.summary["total_items"] == len(sample_dataset)
        assert report.metadata["version"] == __version__
        engine.shutdown()

    def test_parallel_engine_reused_across_event_loops(self) -> None:
        """A parallel Engine can run under consecutive asyncio.run() calls."""
        from openagent_eval.config.models import (
            Config,
            DatasetConfig,
            LLMConfig,
            RetrieverConfig,
        )

        config = Config(
            dataset=DatasetConfig(path="d.json"),
            llm=LLMConfig(provider="mock", model="mock"),
            retriever=RetrieverConfig(provider="mock"),
            parallel=True,
            max_workers=1,
            metrics={"generation": ["exact_match"]},
        )
        engine = Engine(config)
        items = [
            {"question": "q1", "ground_truth": "a1"},
            {"question": "q2", "ground_truth": "a2"},
        ]

        first = asyncio.run(engine.run(items))
        second = asyncio.run(engine.run(items))

        assert first.summary["total_items"] == 2
        assert second.summary["successful_evaluations"] == 2

    @pytest.mark.asyncio
    async def test_run_summary_counts_success_and_failure(
        self,
        sample_config: Config,
        sample_dataset: list[dict],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """H10: successful_evaluations must not double-count failed items.

        Inject a PipelineResult with 2 results and 1 error; the summary must
        report 1 successful and 1 failed (not 2 successful + 1 failed).
        """
        injected = PipelineResult(
            results=[EvaluationResult(question="q", answer="a") for _ in range(2)],
            errors=[{"item": {}, "error": "boom", "error_type": "Boom"}],
        )

        async def _fake_execute(self: Pipeline, dataset: list[dict]) -> PipelineResult:
            return injected

        monkeypatch.setattr(Pipeline, "execute", _fake_execute)

        engine = Engine(sample_config)
        report = await engine.run(sample_dataset)
        assert report.summary["total_items"] == len(sample_dataset)
        assert report.summary["successful_evaluations"] == 1
        assert report.summary["failed_evaluations"] == 1
        engine.shutdown()


def test_invalid_metric_closes_constructed_retriever(sample_config, monkeypatch):
    retriever = AsyncMock()
    monkeypatch.setattr("openagent_eval.core.engine.get_retriever", lambda _: retriever)
    sample_config.metrics.retrieval = ["missing_metric"]
    with pytest.raises(MetricNotFoundError):
        Engine(sample_config)
    retriever.close.assert_awaited_once_with()


@pytest.mark.parametrize("fail_setup", [False, True])
def test_injected_retriever_stays_open(sample_config, fail_setup):
    shared = AsyncMock()
    if fail_setup:
        sample_config.metrics.retrieval = ["missing_metric"]
        with pytest.raises(MetricNotFoundError):
            Engine(sample_config, retriever=shared)
    else:
        Engine(sample_config, retriever=shared).shutdown()
    shared.close.assert_not_called()


def test_cli_awaits_cleanup_on_setup_failure(sample_config, monkeypatch):
    finished = False

    async def close():
        nonlocal finished
        await asyncio.sleep(0)
        finished = True

    retriever = AsyncMock()
    retriever.close.side_effect = close
    monkeypatch.setattr("openagent_eval.core.engine.get_retriever", lambda _: retriever)
    sample_config.metrics.retrieval = ["missing_metric"]
    with pytest.raises(ConfigurationError) as error:
        execute_evaluation(sample_config, [])
    assert isinstance(error.value.__cause__, MetricNotFoundError)
    assert finished
    retriever.close.assert_awaited_once_with()


def test_shutdown_closes_retriever_once(sample_config, monkeypatch):
    retriever = AsyncMock()
    monkeypatch.setattr("openagent_eval.core.engine.get_retriever", lambda _: retriever)
    engine = Engine(sample_config)
    engine.shutdown()
    engine.shutdown()
    retriever.close.assert_awaited_once_with()


@pytest.mark.parametrize("fail", [False, True])
def test_cli_closes_retriever_on_evaluation_loop(sample_config, monkeypatch, fail):
    loops = []

    async def run(self, items):
        loops.append(asyncio.get_running_loop())
        if fail:
            raise RuntimeError("evaluation error")
        return "report"

    async def close():
        await asyncio.sleep(0)
        loops.append(asyncio.get_running_loop())

    retriever = AsyncMock()
    retriever.close.side_effect = close
    monkeypatch.setattr("openagent_eval.core.engine.get_retriever", lambda _: retriever)
    monkeypatch.setattr(Engine, "run", run)
    if fail:
        with pytest.raises(ConfigurationError, match="evaluation error"):
            execute_evaluation(sample_config, [])
    else:
        assert execute_evaluation(sample_config, []) == "report"
    assert len(loops) == 2
    assert loops[0] is loops[1]
    retriever.close.assert_awaited_once_with()


def test_cli_builds_the_engine_outside_the_event_loop(sample_config, monkeypatch):
    """A custom retriever may call asyncio.run() in its constructor."""

    def build(_config):
        asyncio.run(asyncio.sleep(0))
        return AsyncMock()

    monkeypatch.setattr("openagent_eval.core.engine.get_retriever", build)
    monkeypatch.setattr(
        Engine, "run", AsyncMock(side_effect=lambda _items: "report"), raising=True
    )
    created = []
    original = Engine.__init__

    def record(self, *args, **kwargs):
        original(self, *args, **kwargs)
        created.append(self)

    monkeypatch.setattr(Engine, "__init__", record)
    assert execute_evaluation(sample_config, []) == "report"
    assert created[0].retriever_error is None
