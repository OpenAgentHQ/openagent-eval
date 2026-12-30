"""Multi-step agent evaluation pipeline.

Runs an ``Agent`` one step at a time for each dataset item, executes the
tools it calls, and scores the recorded trajectory with the same metrics,
executor and summary as the single-turn RAG ``Pipeline``. See
``docs/rfcs/0002-agent-pipeline.md`` for the design.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import json
import time
from typing import TYPE_CHECKING, Any

from openagent_eval.core.pipeline import (
    EvaluationResult,
    Pipeline,
    PipelineResult,
    _CacheStats,
    _cancel_requests,
    _estimate_item_cost_usd,
    _is_being_cancelled,
    _ItemTimeoutError,
    _raise_if_cancelled,
    _RunScorer,
    _ScoringStoppedError,
)
from openagent_eval.exceptions import ConfigurationError
from openagent_eval.providers.models import TokenUsage
from openagent_eval.types.agent import AgentStep, AgentTask

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from openagent_eval.config.models import Config
    from openagent_eval.metrics.base import BaseMetric
    from openagent_eval.providers.base.agent import Agent

#: Steps an agent may take per task when the config doesn't say.
DEFAULT_MAX_STEPS = 10

STOP_ANSWER = "answer"
STOP_MAX_STEPS = "max_steps"

#: Metrics that score retrieved contexts besides the configured retrieval
#: metrics. An agent run retrieves none, so these are skipped, not scored 0.0.
_CONTEXT_METRICS = frozenset({"faithfulness", "hallucination"})
_NO_CONTEXTS_SKIP_REASON = "Not scored: agent run has no retrieved contexts"


class AgentPipeline(Pipeline):
    """Evaluate a tool-calling agent over a dataset of tasks."""

    _RESERVED_METADATA_KEYS = Pipeline._RESERVED_METADATA_KEYS | {
        "actual_tool_calls",
        "pipeline",
        "steps",
        "stop_reason",
        "trajectory",
    }

    def __init__(
        self,
        config: Config,
        agent: Agent,
        tools: Mapping[str, Callable[..., Any]] | None = None,
        metrics: list[tuple[str, BaseMetric]] | None = None,
        executor: Any | None = None,
    ) -> None:
        """Initialize the agent pipeline.

        Args:
            config: The evaluation configuration.
            agent: The agent to evaluate.
            tools: Tool name to callable. Each call gets the tool call's
                arguments as keyword arguments and may be sync or async.
            metrics: Optional list of ``(name, metric)`` tuples.
            executor: Optional ``Executor`` used for parallel item evaluation.
        """
        super().__init__(config, metrics=metrics, executor=executor)
        self._agent = agent
        self._tools: dict[str, Callable[..., Any]] = dict(tools or {})
        agent_config = getattr(config, "agent", None)
        self.max_steps = (
            agent_config.max_steps if agent_config is not None else DEFAULT_MAX_STEPS
        )
        self._provider = getattr(agent, "provider", None) or config.llm.provider
        self._model = getattr(agent, "model_name", None) or config.llm.model
        _check_tools(self._tools)

    async def _evaluate_item(
        self,
        item: dict[str, Any],
        result: PipelineResult,
        cache_stats: _CacheStats | None = None,
        scorer: _RunScorer | None = None,
    ) -> EvaluationResult:
        """Run the agent on one task and score its trajectory.

        ``config.timeout`` covers the agent's steps and tools, not scoring
        or waiting to be scored. ``scorer`` is the run's scoring thread
        and stop flag.
        """
        del cache_stats  # agent steps are never cached
        trajectory: list[AgentStep] = []
        try:
            task = AgentTask(
                question=item.get("question", ""),
                metadata=dict(item.get("metadata") or {}),
            )
            stop_reason = await self._with_item_timeout(
                self._run_steps(task, trajectory)
            )
            return await self._score_trajectory(item, trajectory, stop_reason, scorer)
        except (_ItemTimeoutError, _ScoringStoppedError):
            raise
        except Exception as e:
            failed = self._failed_result(item, result, e)
            # Keep what the agent did before it failed, for debugging.
            failed.metadata.update(
                {
                    "pipeline": "agent",
                    "steps": len(trajectory),
                    "trajectory": [s.model_dump(mode="json") for s in trajectory],
                }
            )
            return failed

    def _failed_result(
        self, item: dict[str, Any], result: PipelineResult, error: Exception
    ) -> EvaluationResult:
        """Record a failed item, skipping metrics that need contexts."""
        failed = super()._failed_result(item, result, error)
        for name in self._context_metric_names():
            if failed.metrics.pop(name, None) is not None:
                failed.metadata["metric_skipped"][name] = _NO_CONTEXTS_SKIP_REASON
        return failed

    async def run_agent(self, task: AgentTask) -> tuple[list[AgentStep], str]:
        """Run the agent until it answers or reaches ``max_steps``.

        Returns:
            The trajectory and why it stopped (``answer`` or ``max_steps``).
        """
        trajectory: list[AgentStep] = []
        return trajectory, await self._run_steps(task, trajectory)

    async def _run_steps(self, task: AgentTask, trajectory: list[AgentStep]) -> str:
        """Run steps, appending each to ``trajectory``, and return the stop reason.

        Steps already taken stay in ``trajectory`` if a step raises.
        """
        cancels = _cancel_requests()
        for _ in range(self.max_steps):
            start = time.perf_counter()
            step = await self._agent.step(task, tuple(trajectory))
            _raise_if_cancelled(since=cancels)
            if not isinstance(step, AgentStep):
                raise TypeError(
                    f"Agent {getattr(self._agent, 'name', '?')!r} returned "
                    f"{type(step).__name__}, not an AgentStep"
                )
            if step.latency_ms is None:
                step = step.model_copy(
                    update={"latency_ms": (time.perf_counter() - start) * 1000.0}
                )
            if step.is_answer:
                trajectory.append(step)
                return STOP_ANSWER
            trajectory.append(await self._run_tool(step))
            _raise_if_cancelled(since=cancels)
        return STOP_MAX_STEPS

    async def _run_tool(self, step: AgentStep) -> AgentStep:
        """Execute the step's tool call unless the agent already did.

        An agent that sets ``tool_output`` or ``tool_error`` itself, even to
        ``None``, ran the tool already. Sync tools run in a worker thread so
        they don't block other items or the timeout.
        """
        if {"tool_output", "tool_error"} & step.model_fields_set:
            return step
        call = step.tool_call
        assert call is not None  # guaranteed by AgentStep validation
        tool = self._tools.get(call.name)
        if tool is None:
            known = ", ".join(sorted(self._tools)) or "none"
            return step.model_copy(
                update={"tool_error": f"Unknown tool {call.name!r} (tools: {known})"}
            )
        try:
            if _is_async_callable(tool):
                output = tool(**call.arguments)
            else:
                output = await asyncio.to_thread(tool, **call.arguments)
            if inspect.isawaitable(output):
                output = await output
        except Exception as e:
            if _is_being_cancelled():
                raise
            return step.model_copy(update={"tool_error": f"{type(e).__name__}: {e}"})
        return step.model_copy(update={"tool_output": _jsonable(output)})

    async def _score_trajectory(
        self,
        item: dict[str, Any],
        trajectory: list[AgentStep],
        stop_reason: str,
        scorer: _RunScorer | None,
    ) -> EvaluationResult:
        answer = (trajectory[-1].answer or "") if trajectory else ""
        actual_calls = [
            step.tool_call.model_dump(mode="json")
            for step in trajectory
            if step.tool_call is not None
        ]
        latencies = [s.latency_ms for s in trajectory if s.latency_ms is not None]
        latency_ms = round(sum(latencies), 3) if latencies else None
        prompt_tokens = sum(step.prompt_tokens for step in trajectory)
        completion_tokens = sum(step.completion_tokens for step in trajectory)
        usage = TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )
        context_metrics = self._context_metric_names()
        metrics, errors, methods, skipped = await self._run_in_scorer(
            scorer,
            functools.partial(
                self._run_metrics,
                {**item, "actual_tool_calls": actual_calls},
                answer,
                [],
                latency_ms,
                usage,
                provider=self._provider,
                model=self._model,
                metrics=[(n, m) for n, m in self._metrics if n not in context_metrics],
            ),
        )
        skipped.update(
            {
                name: _NO_CONTEXTS_SKIP_REASON
                for name, _ in self._metrics
                if name in context_metrics
            }
        )
        return EvaluationResult(
            question=item.get("question", ""),
            answer=answer,
            ground_truth=item.get("ground_truth"),
            contexts=[],
            metrics=metrics,
            metadata={
                **self._dataset_metadata(item),
                "pipeline": "agent",
                "steps": len(trajectory),
                "stop_reason": stop_reason,
                "trajectory": [step.model_dump(mode="json") for step in trajectory],
                **(
                    {"expected_tool_calls": item["expected_tool_calls"]}
                    if item.get("expected_tool_calls") is not None
                    else {}
                ),
                "actual_tool_calls": actual_calls,
                "latency_ms": latency_ms,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": usage.total_tokens,
                "estimated_cost_usd": _estimate_item_cost_usd(
                    prompt_tokens, completion_tokens, self._provider, self._model
                ),
                "cached": False,
                "metric_errors": errors,
                "metric_methods": methods,
                "metric_skipped": skipped,
                "retrieval_error": None,
            },
        )

    def _context_metric_names(self) -> frozenset[str]:
        """Configured metrics that score retrieved contexts."""
        metrics_config = getattr(self.config, "metrics", None)
        retrieval = getattr(metrics_config, "retrieval", None) or []
        return _CONTEXT_METRICS | frozenset(retrieval)


def _is_async_callable(tool: Callable[..., Any]) -> bool:
    """Whether calling ``tool`` returns a coroutine without blocking."""
    return inspect.iscoroutinefunction(tool) or inspect.iscoroutinefunction(
        getattr(tool, "__call__", None)  # noqa: B004 - async callable objects
    )


def _jsonable(value: Any) -> Any:
    """Keep a tool output as JSON, or its text when it isn't JSON-safe."""
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError):
        return str(value)


def _check_tools(tools: dict[str, Callable[..., Any]]) -> None:
    for name, tool in tools.items():
        if not isinstance(name, str) or not name.strip():
            raise ConfigurationError(
                f"Agent tool names must be non-empty strings, got {name!r}",
                field="agent.tools",
            )
        if not callable(tool):
            raise ConfigurationError(
                f"Agent tool {name!r} is a {type(tool).__name__}, not a callable",
                field="agent.tools",
            )
