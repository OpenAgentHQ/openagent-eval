# Use it from a coding agent

The OpenAgent Eval plugin teaches your coding agent to set up, run and explain evaluations. You can then ask for things like "test my RAG app" or "why did the score drop?".

It contains four skills, written in the open [Agent Skills](https://agentskills.io) format, so they work in Claude Code and in other agents that read `SKILL.md` files. The plugin has no hooks, servers or scripts.

## Install

Install the tool, version 2.0.0 or later, in your project's Python environment first:

```bash
pip install openagent-eval
```

=== "Claude Code"

    ```bash
    claude plugin marketplace add OpenAgentHQ/openagent-eval
    claude plugin install openagent-eval@openagenthq
    ```

=== "Codex, Cursor, Gemini CLI and others"

    The open-source [`skills`](https://github.com/vercel-labs/skills) installer needs Node.js. It asks which agents to install for:

    ```bash
    npx skills add OpenAgentHQ/openagent-eval
    ```

=== "By hand"

    Copy the folders in [`plugins/openagent-eval/skills`](https://github.com/OpenAgentHQ/openagent-eval/tree/main/plugins/openagent-eval/skills) into the folder where your agent looks for skills.

## What you get

| Skill | Use it to |
|---|---|
| `oaeval-setup` | Write a dataset and config for your RAG system or agent |
| `oaeval-run` | Run the evaluation, check that it really measured something, and explain the scores |
| `oaeval-diagnose` | Find out whether search, the model or the documents caused a bad score |
| `oaeval-ci` | Fail a build when quality drops |

Your agent picks the right skill from what you ask. In Claude Code you can also run one directly, for example `/openagent-eval:oaeval-setup`.

## Other ways to connect an agent

- The [MCP server](mcp.md) gives your assistant tools to run evaluations and read reports. The plugin gives it instructions, and you can use both.
- For agents that read documentation from the web, [`llms.txt`](https://openagenthq.github.io/openagent-eval/llms.txt) lists the main pages.

## Cost and privacy

`oaeval` runs on your machine and sends questions and retrieved text to the model provider in your config. The skills tell the agent to ask before it makes paid calls, installs packages or sends your documents to a provider. An agent can still make mistakes, so read a command before you approve it.
