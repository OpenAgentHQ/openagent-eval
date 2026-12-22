# Agent pipeline example

A scripted support agent that looks up orders and refunds damaged ones, so
you can try `pipeline: agent` without an API key.

From the repository root:

```bash
oaeval run examples/agent-pipeline/config.yaml
oaeval test examples/agent-pipeline/config.yaml -t tool_call_correctness:gte:1
```

- `support_agent.py` has the agent (`SupportAgent`) and its tools (`TOOLS`).
- `tasks.jsonl` has three tasks with the tool calls each one should make.
- The third task asks about an order that doesn't exist. The lookup tool
  raises, the agent sees the error on its next step, and answers that it
  couldn't find the order.
