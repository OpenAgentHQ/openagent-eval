# RFC 0002: Multi-step agent pipeline

- **Status:** Proposed, with a first implementation in the same pull request
- **Authors:** OpenAgent Eval maintainers
- **Created:** 2026-12-17
- **Discussion:** Issue #353
- **Decision:** Pending maintainer review. Merging the implementation accepts this design.

## Summary

Add an `agent` pipeline mode next to the existing single-turn RAG pipeline. In agent mode, each dataset item is a task. OpenAgent Eval runs the user's agent one step at a time, executes the tools it calls, feeds the results back, and stops when the agent answers or a step limit is reached. The recorded trajectory then goes through the same metrics, executor, reports and threshold gates as a RAG run. The RAG pipeline is not changed.

## Motivation

`core/pipeline.py` evaluates one `retrieve → generate → score` pass per item. That can't evaluate an agent that calls tools over several steps, which is the main gap behind the project's agent positioning. The tool-call metric from #350 can already score a recorded trace, but users have to record the trace themselves. Agent mode records it during the run, so the same dataset can be re-run against a new agent version.

## Goals

- Run a multi-step, tool-calling agent per dataset item and record its trajectory.
- Reuse the existing `Executor` (parallelism, timeout, rate limits), metric execution, summaries, reports and gates.
- Keep the RAG pipeline's behaviour and tests unchanged. RAG stays the default.
- Make the trajectory available to later work: per-step blame attribution (#351) and N-way agent comparison (#356).

## Non-goals

- Adapters for specific agent frameworks. Users wrap their agent in a small class.
- Multi-turn conversations with a simulated user. A task is one question; the "turns" are agent steps.
- Changing the `LLMProvider` interface to support native tool calling.

## Design

### Interfaces

A new `Agent` ABC in `openagent_eval/providers/base/agent.py`:

```python
class Agent(ABC):
    name: str
    description: str

    @abstractmethod
    async def step(self, task: AgentTask, trajectory: Sequence[AgentStep]) -> AgentStep:
        """Return the next step: one tool call, or the final answer."""
```

`step` receives the task and every step so far, including tool outputs, and returns one new step. The agent keeps no per-task state between calls, because one instance is shared by items that run in parallel.

New models in `openagent_eval/types/agent.py`:

- `AgentTask`: `question` and the item's `metadata`.
- `AgentStep`: exactly one of `tool_call` (a `ToolCall`, the type from #350) or `answer`, plus optional `thought`, `latency_ms`, `prompt_tokens` and `completion_tokens`. The pipeline fills `tool_output` or `tool_error` after running the tool. An agent that runs its own tools can fill `tool_output` itself, and the pipeline then leaves the step as it is.

Tools are a mapping of tool name to a sync or async callable, called with the tool call's arguments as keyword arguments.

### Execution loop

For each item, `AgentPipeline` (a `Pipeline` subclass in `openagent_eval/core/agent_pipeline.py`):

1. Calls `agent.step(task, trajectory)`.
2. If the step is a tool call, runs the tool and records its output. An unknown tool or a tool that raises is recorded as the step's `tool_error`, so the agent can see and recover from it. It isn't an item failure.
3. Stops on an answer, or after `max_steps` steps with `stop_reason: max_steps` and an empty answer.
4. Scores the item with the configured metrics. The recorded tool calls are passed as `actual_tool_calls`, so `tool_call_correctness` compares them with the item's `expected_tool_calls`. Step latencies (the agent's own time, not tool time) and token counts are summed for `latency`, `token_count` and `cost_estimate`. Metrics that score retrieved contexts are skipped, since an agent run retrieves none.

An exception from the agent itself fails the item through the same path as a failed RAG item: it goes in `result.errors`, quality metrics get their worst score (0.0, or 1.0 where lower is better) and call metrics are skipped.

Each result's metadata adds `pipeline: agent`, `steps`, `stop_reason`, `trajectory` (the steps as JSON) and `actual_tool_calls`. Reports that don't know these keys ignore them.

### Configuration

```yaml
pipeline: agent          # default: rag
agent:
  target: my_agents.support:SupportAgent    # module:Class implementing Agent
  settings: {model: gpt-4o-mini}             # passed to the constructor
  tools: my_agents.support:TOOLS             # module:attribute, a dict of callables
  max_steps: 8                               # default 10
llm:
  provider: openai       # used to price the agent's reported token usage
  model: gpt-4o-mini
metrics:
  retrieval: []
  generation: [exact_match]
  agent: [tool_call_correctness]
```

`Engine` builds an `AgentPipeline` when `pipeline` is `agent`. It doesn't build a retriever or LLM provider in that mode, so no API key is needed unless the agent itself needs one. SDK users can pass `agent=` and `tools=` to `Engine` instead of import paths.

### Alternatives considered

1. **Let the agent run its whole loop and return a trace.** Simpler, but OpenAgent Eval couldn't enforce a step limit, time each step or attribute a failure to a step. The step interface still allows this: an agent can run its own tools and return filled-in steps.
2. **Native tool calling in `LLMProvider`.** Would tie agent evaluation to six provider SDKs and their tool schemas. Out of scope here; a built-in LLM-backed agent can be added later on top of the `Agent` interface.
3. **A separate `oaeval agent` command.** Would duplicate dataset loading, reporting and gates. A config switch keeps one `oaeval run` and `oaeval test`.

## Compatibility

`pipeline` defaults to `rag`, so existing configs, datasets and reports are unchanged. `Pipeline` only gains a shared helper for failed items, with the same output as before.

## Open questions

1. Should a step limit hit (`stop_reason: max_steps`) also count as a failed item, or only score low? This design scores it and keeps the run counting it as evaluated.
2. Should tools get a per-call timeout separate from the item `timeout`?
3. Should a built-in LLM-backed agent ship in a later release?
