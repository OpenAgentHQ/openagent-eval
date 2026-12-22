"""Provider-independent models for multi-step agent evaluation."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from openagent_eval.types.tool_call import ToolCall


class AgentTask(BaseModel):
    """The task an agent is asked to complete for one dataset item."""

    model_config = ConfigDict(extra="forbid")

    question: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentStep(BaseModel):
    """One step of an agent trajectory: a tool call or the final answer.

    The agent returns either ``tool_call`` or ``answer``. After a tool call,
    the pipeline records the tool's result in ``tool_output``, or the reason
    it failed in ``tool_error``. An agent that runs its own tools can fill in
    ``tool_output`` or ``tool_error`` itself; setting either one, even to
    ``None``, tells the pipeline not to run the tool again.
    """

    model_config = ConfigDict(extra="forbid")

    thought: str | None = None
    tool_call: ToolCall | None = None
    tool_output: Any = None
    tool_error: str | None = None
    answer: str | None = None
    latency_ms: float | None = Field(None, ge=0)
    prompt_tokens: int = Field(0, ge=0)
    completion_tokens: int = Field(0, ge=0)

    @model_validator(mode="after")
    def _one_action(self) -> "AgentStep":
        if (self.tool_call is None) == (self.answer is None):
            raise ValueError("An agent step needs exactly one of tool_call or answer")
        return self

    @property
    def is_answer(self) -> bool:
        """Whether this step ends the trajectory with an answer."""
        return self.answer is not None
