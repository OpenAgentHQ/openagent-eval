"""Abstract base class for agents evaluated by the agent pipeline."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from openagent_eval.types.agent import AgentStep, AgentTask


class Agent(ABC):
    """A multi-step, tool-calling agent.

    The agent pipeline calls ``step`` repeatedly for each task. Each call
    gets the task and every step so far, including tool outputs, and returns
    the next step: one tool call or the final answer. One instance is shared
    by tasks that run in parallel, so keep per-task state in the trajectory,
    not on the instance.

    Example:
        ```python
        class WeatherAgent(Agent):
            name = "weather"
            description = "Looks up the weather, then answers"

            async def step(self, task, trajectory):
                if not trajectory:
                    return AgentStep(
                        tool_call=ToolCall(name="weather", arguments={"city": "Paris"})
                    )
                return AgentStep(answer=f"It is {trajectory[-1].tool_output}")
        ```
    """

    name: str
    description: str

    #: Optional provider and model, used to price reported token usage.
    provider: str | None = None
    model_name: str | None = None

    @abstractmethod
    async def step(self, task: AgentTask, trajectory: Sequence[AgentStep]) -> AgentStep:
        """Return the next step for *task* given the steps taken so far."""
