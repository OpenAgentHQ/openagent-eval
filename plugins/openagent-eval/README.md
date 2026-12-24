# OpenAgent Eval plugin

Ask your coding agent to test your RAG system (AI that answers from your documents) or AI agent. The plugin teaches it to use [OpenAgent Eval](https://github.com/OpenAgentHQ/openagent-eval), an open-source command-line tool that runs on your machine.

## What you can ask

| Skill | Ask for something like |
|---|---|
| `oaeval-setup` | "Set up an evaluation for my RAG app" |
| `oaeval-run` | "Run the evaluation and tell me if I can trust the scores" |
| `oaeval-diagnose` | "Why did the score drop?" or "Check my documents for problems" |
| `oaeval-ci` | "Fail the build when retrieval gets worse" |

## Install

In Claude Code:

```
/plugin install openagent-eval --marketplace OpenAgentHQ/openagent-eval
```

For other coding agents, see the [install guide](https://openagenthq.github.io/openagent-eval/coding-agents/).

## Before you start

Install OpenAgent Eval 1.0.0 or later in your project's Python environment (Python 3.11+):

```bash
pip install openagent-eval
```

You can try everything offline with the built-in mock model. Real models need that provider's API key in your environment.

## What it runs, sends and stores

- The plugin is only instructions. It has no hooks, servers or scripts, and collects no data.
- Your agent runs `oaeval` commands on your machine, with the permissions you give it.
- `oaeval` sends questions and retrieved text to the model provider named in your config. The contradiction check in `oaeval audit` and the `oaeval synth` command send excerpts of your documents. The skills tell the agent to ask you first.
- Your API keys stay in your environment. The skills tell the agent never to read, print or save them.
- Reports are saved in `./reports` and contain your questions and answers.

## Support

Report a problem at <https://github.com/OpenAgentHQ/openagent-eval/issues>. Licensed under Apache 2.0.
