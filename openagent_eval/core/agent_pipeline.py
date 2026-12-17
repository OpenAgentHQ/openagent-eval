"""Multi-step agent evaluation pipeline.

Runs an ``Agent`` one step at a time for each dataset item, executes the
tools it calls, and scores the recorded trajectory with the same metrics,
executor and summary as the single-turn RAG ``Pipeline``. See
``docs/rfcs/0002-agent-pipeline.md`` for the design.
"""

from __future__ import annotations

import inspect
import json
import time
from typing import TYPE_CHECKING, Any

from openagent_eval.core.pipeline import (
    EvaluationResult,
    Pipeline,
    PipelineResult,
    _CacheStats,
    _estimate_item_cost_usd,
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


class AgentPipeline(Pipeline):
    """Evaluate a tool-calling agent over a dataset of tasks."""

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
    ) -> EvaluationResult:
        """Run the agent on one task and score its trajectory."""
        del cache_stats  # agent steps are never cached
        try:
            task = AgentTask(
                question=item.get("question", ""),
                metadata=dict(item.get("metadata") or {}),
            )
            trajectory, stop_reason = await self.run_agent(task)
            return self._score_trajectory(item, trajectory, stop_reason)
        except Exception as e:  # pragma: no cover - defensive boundary
            return self._failed_result(item, result, e)

    async def run_agent(self, task: AgentTask) -> tuple[list[AgentStep], str]:
        """Run the agent until it answers or reaches ``max_steps``.

        Returns:
            The trajectory and why it stopped (``answer`` or ``max_steps``).
        """
        trajectory: list[AgentStep] = []
        for _ in range(self.max_steps):
            start = time.perf_counter()
            step = await self._agent.step(task, tuple(trajectory))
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
                return trajectory, STOP_ANSWER
            trajectory.append(await self._run_tool(step))
        return trajectory, STOP_MAX_STEPS

    async def _run_tool(self, step: AgentStep) -> AgentStep:
        """Execute the step's tool call unless the agent already did."""
        if step.tool_output is not None or step.tool_error is not None:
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
            output = tool(**call.arguments)
            if inspect.isawaitable(output):
                output = await output
        except Exception as e:
            return step.model_copy(update={"tool_error": f"{type(e).__name__}: {e}"})
        return step.model_copy(update={"tool_output": _jsonable(output)})

    def _score_trajectory(
        self, item: dict[str, Any], trajectory: list[AgentStep], stop_reason: str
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
        metrics, errors, methods, skipped = self._run_metrics(
            {**item, "actual_tool_calls": actual_calls},
            answer,
            [],
            latency_ms,
            usage,
            provider=self._provider,
            model=self._model,
        )
        return EvaluationResult(
            question=item.get("question", ""),
            answer=answer,
            ground_truth=item.get("ground_truth"),
            contexts=[],
            metrics=metrics,
            metadata={
                **item.get("metadata", {}),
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
            },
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
