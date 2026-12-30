"""Main evaluation engine for OpenAgent Eval."""

from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Callable, Mapping
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from openagent_eval import __version__
from openagent_eval.core.agent_pipeline import AgentPipeline
from openagent_eval.core.executor import Executor
from openagent_eval.core.pipeline import Pipeline, PipelineResult
from openagent_eval.core.registry import Registry
from openagent_eval.exceptions import ConfigurationError
from openagent_eval.exceptions.metric import MetricNotFoundError
from openagent_eval.exceptions.provider import ProviderError
from openagent_eval.metrics import METRIC_REGISTRY, get_metric
from openagent_eval.providers.base.agent import Agent
from openagent_eval.providers.factory import get_llm_provider, get_retriever
from openagent_eval.utils.imports import import_object

if TYPE_CHECKING:
    from openagent_eval.config.models import Config
    from openagent_eval.metrics.base import BaseMetric
    from openagent_eval.providers.base.llm import LLMProvider


@dataclass
class EvaluationReport:
    """Complete evaluation report."""

    config: Config
    result: PipelineResult
    summary: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


class Engine:
    """Main evaluation engine that orchestrates the entire evaluation.

    The engine coordinates:
    - Provider construction (LLM + retriever) from configuration
    - Metric resolution from the metric registry
    - Pipeline execution (with optional parallelism via the Executor)
    - Report generation
    """

    @classmethod
    async def create(cls, config: Config) -> Engine:
        """Build from config and await cleanup before propagating setup errors.

        Prefer this over the synchronous constructor inside an event loop.
        Call ``await engine.aclose()`` after a successful run or run failure.
        """
        async with AsyncExitStack() as rollback:
            return cls(config, _rollback=rollback)

    def __init__(
        self,
        config: Config,
        retriever: Any | None = None,
        llm: Any | None = None,
        metrics: list[tuple[str, BaseMetric]] | None = None,
        agent: Agent | None = None,
        tools: Mapping[str, Callable[..., Any]] | None = None,
        *,
        _rollback: AsyncExitStack | None = None,
    ) -> None:
        """Initialize the engine.

        Args:
            config: The evaluation configuration.
            retriever: Optional injected ``Retriever`` (overrides config).
                The caller owns it and must close it, even if setup fails.
            llm: Optional injected ``LLMProvider`` (overrides config).
            metrics: Optional list of ``(name, metric)`` tuples (overrides config).
            agent: Optional injected ``Agent`` for ``pipeline: agent``
                (overrides ``config.agent.target``).
            tools: Optional agent tools, name to callable (overrides
                ``config.agent.tools``).

        Raises:
            ConfigurationError: If ``pipeline: agent`` has no agent to run.
        """
        self.config = config
        self._shutdown = False
        self._close_task: asyncio.Task[None] | None = None
        self.registry = Registry()
        rate_limits = (
            {config.llm.provider: config.llm.rate_limit}
            if config.llm.rate_limit is not None
            else None
        )
        self.executor = Executor(
            max_workers=config.max_workers,
            timeout=config.timeout,
            rate_limits=rate_limits,
        )
        self._agent: Agent | None = None
        self._retriever_error: str | None = None
        self.pipeline: Pipeline
        self._owns_retriever = retriever is None and config.pipeline != "agent"
        self._retriever = retriever
        try:
            if config.pipeline == "agent":
                # Agent mode needs no retriever or LLM provider of its own.
                self._llm = llm
                self._agent = agent if agent is not None else self._build_agent()
                self._metrics = (
                    metrics if metrics is not None else self._build_metrics()
                )
                self.pipeline = AgentPipeline(
                    config,
                    agent=self._agent,
                    tools=tools if tools is not None else self._build_tools(),
                    metrics=self._metrics,
                    executor=self.executor,
                )
                return
            if self._retriever is None:
                self._retriever = self._build_retriever()
            self._llm = llm if llm is not None else self._build_llm()
            self._metrics = metrics if metrics is not None else self._build_metrics()
            self.pipeline = Pipeline(
                config,
                retriever=self._retriever,
                llm=self._llm,
                metrics=self._metrics,
                executor=self.executor,
                retriever_error=self._retriever_error,
            )
        except Exception:
            # The caller never receives the engine if setup fails.
            if _rollback is None:
                self.shutdown()
            else:
                _rollback.push_async_callback(self.aclose)
            raise

    @property
    def retriever_error(self) -> str | None:
        """Why the configured retriever couldn't be created, if it couldn't."""
        return self._retriever_error

    async def run(
        self,
        dataset: list[dict[str, Any]],
        on_item_done: Callable[[int, int], None] | None = None,
    ) -> EvaluationReport:
        """Run the evaluation engine.

        Args:
            dataset: List of dataset items to evaluate.
            on_item_done: Called after each item with the number of items done
                and the total.

        Returns:
            EvaluationReport with results and summary.
        """
        # Pipelines that override execute() may not take the callback.
        if on_item_done is None:
            result = await self.pipeline.execute(dataset)
        else:
            result = await self.pipeline.execute(dataset, on_item_done=on_item_done)

        summary = {
            "total_items": len(dataset),
            "successful_evaluations": len(result.results) - len(result.errors),
            "failed_evaluations": len(result.errors),
            "metrics_summary": result.summary.get("metrics", {}),
            "total_tokens": result.summary.get("total_tokens", 0),
            "total_estimated_cost_usd": result.summary.get(
                "total_estimated_cost_usd", 0.0
            ),
            "unpriced_items": result.summary.get("unpriced_items", 0),
            "average_latency_ms": result.summary.get("average_latency_ms"),
            "cache_hits": result.summary.get("cache_hits", 0),
            "cache_misses": result.summary.get("cache_misses", 0),
            "cache_hit_rate": result.summary.get("cache_hit_rate", 0.0),
            "skipped_metrics": result.summary.get("skipped_metrics", {}),
            "metric_errors": result.summary.get("metric_errors", {}),
            "retrieval_failures": result.summary.get("retrieval_failures", 0),
            "retrieval_error": result.summary.get("retrieval_error"),
            "lower_is_better_metrics": result.summary.get(
                "lower_is_better_metrics", []
            ),
        }

        return EvaluationReport(
            config=self.config,
            result=result,
            summary=summary,
            metadata={
                "version": __version__,
                "engine": "openagent-eval",
                "pipeline": self.config.pipeline,
                "llm_provider": getattr(self._llm, "name", None),
                "retriever_provider": getattr(self._retriever, "name", None),
                **(
                    {"agent": getattr(self._agent, "name", None)}
                    if self._agent is not None
                    else {}
                ),
            },
        )

    def shutdown(self) -> None:
        """Stop the executor and close only the retriever built by this engine.

        In a running event loop, use ``await engine.aclose()`` to wait for cleanup.
        """
        if self._shutdown:
            return
        self._shutdown = True
        self.executor.shutdown()
        if not self._owns_retriever:
            return
        close = getattr(self._retriever, "close", None)
        if not callable(close):
            return

        async def close_retriever() -> None:
            try:
                result = close()
                if inspect.isawaitable(result):
                    await result
            except Exception as exc:
                # Do not mask evaluation failures or log connection details.
                logging.getLogger(__name__).warning(
                    "Retriever cleanup failed (%s)", type(exc).__name__
                )

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(close_retriever())
        else:
            self._close_task = loop.create_task(close_retriever())

    async def aclose(self) -> None:
        """Finish cleanup on the event loop that ran the evaluation."""
        self.shutdown()
        if self._close_task is not None:
            await self._close_task

    # ------------------------------------------------------------------ #
    # Construction helpers                                                #
    # ------------------------------------------------------------------ #

    def _build_retriever(self) -> Any | None:
        """Build the retriever from configuration."""
        try:
            return get_retriever(self.config.retriever)
        except Exception as e:  # pragma: no cover - depends on installed deps
            # A missing retriever (e.g. chromadb not installed) should not
            # crash generation-only evaluations; surface a clear warning.
            logging.getLogger(__name__).warning(
                "Retriever unavailable (%s); retrieval metrics will be skipped.", e
            )
            self._retriever_error = str(e)
            return None

    def _build_llm(self) -> LLMProvider:
        """Build the LLM provider from configuration.

        Raises:
            ProviderError: If the configured provider cannot be created. Running
                without it would score empty answers as if they were real.
        """
        try:
            return get_llm_provider(self.config.llm)
        except ProviderError:
            raise
        except Exception as e:
            raise ProviderError(
                message=f"Could not create the LLM provider: {e}",
                provider_name=self.config.llm.provider,
            ) from e

    def _build_agent(self) -> Agent:
        """Build the agent from ``config.agent.target``."""
        agent_config = self.config.agent
        if agent_config is None or agent_config.target is None:
            raise ConfigurationError(
                "pipeline 'agent' needs an agent: set agent.target to "
                "'module:Class', or pass agent= to Engine.",
                field="agent.target",
            )
        agent_cls = import_object(agent_config.target, field="agent.target")
        if not isinstance(agent_cls, type) or not issubclass(agent_cls, Agent):
            raise ConfigurationError(
                f"agent.target {agent_config.target} must be a subclass of "
                "openagent_eval.providers.base.agent.Agent.",
                field="agent.target",
            )
        missing = sorted(getattr(agent_cls, "__abstractmethods__", ()))
        if missing:
            raise ConfigurationError(
                f"agent.target {agent_config.target} doesn't implement "
                f"{', '.join(missing)}.",
                field="agent.target",
            )
        try:
            agent: Agent = agent_cls(**agent_config.settings)
        except Exception as e:
            raise ConfigurationError(
                f"Could not create agent {agent_config.target}: {e}",
                field="agent.settings",
            ) from e
        return agent

    def _build_tools(self) -> dict[str, Callable[..., Any]]:
        """Load the agent's tools from ``config.agent.tools``."""
        agent_config = self.config.agent
        if agent_config is None or agent_config.tools is None:
            return {}
        tools = import_object(agent_config.tools, field="agent.tools")
        if not isinstance(tools, Mapping):
            raise ConfigurationError(
                f"agent.tools {agent_config.tools} is a {type(tools).__name__}; "
                "it must be a dict of tool name to callable.",
                field="agent.tools",
            )
        return dict(tools)

    def _build_metrics(self) -> list[tuple[str, BaseMetric]]:
        """Resolve and instantiate all configured metrics from the registry."""
        names: list[str] = []
        names.extend(self.config.metrics.retrieval)
        names.extend(self.config.metrics.generation)
        names.extend(self.config.metrics.performance)
        names.extend(self.config.metrics.cost)
        names.extend(self.config.metrics.agent)

        resolved: list[tuple[str, BaseMetric]] = []
        for name in names:
            try:
                metric_cls = get_metric(name)
            except KeyError as e:
                raise MetricNotFoundError(
                    metric_name=name,
                    available_metrics=list(METRIC_REGISTRY.keys()),
                ) from e
            resolved.append((name, metric_cls()))
        return resolved
