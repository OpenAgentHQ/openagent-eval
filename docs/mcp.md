# MCP server

`oaeval mcp` starts a local [MCP](https://modelcontextprotocol.io) server. It lets a coding assistant run your evaluations, find out why items failed, and check whether a change helped.

## Set up

```bash
pip install "openagent-eval[mcp]"
```

In Claude Code:

```bash
claude mcp add openagent-eval -- oaeval mcp --project-dir /path/to/project
```

In clients that use a JSON file:

```json
{
  "mcpServers": {
    "openagent-eval": {
      "command": "oaeval",
      "args": ["mcp", "--project-dir", "/path/to/project"],
      "env": {"OPENAI_API_KEY": "..."}
    }
  }
}
```

Some clients don't pass your shell's environment to the server. If `check_config` reports a missing API key, set it in `env`. If the client can't find `oaeval`, use its full path.

## Tools

| Tool | What it does |
| --- | --- |
| `check_config` | Shows the item count, provider, model, metrics and anything that would stop a run |
| `start_evaluation` | Starts an evaluation in the background and returns its `run_id` |
| `get_run` | Shows progress, or the summary once the run has finished |
| `cancel_run` | Stops a run without saving a report |
| `list_reports` | Lists saved reports, newest first |
| `get_report` | Shows scores, measurement problems and the lowest-scoring items |
| `compare_reports` | Shows which metrics and items got better or worse |
| `diagnose_report` | Finds which component caused the failures |

Each run starts a new process, so it always uses your current code and config. One evaluation runs at a time, and closing the client stops it. The server deletes its temporary files when it stops, or the next time it starts if it was killed. Configs with `variants` need `oaeval run`.

## Limits

Set these when you start the server. Tools can't change them.

| Option | Default | Description |
| --- | --- | --- |
| `--project-dir` | Current directory | Project to evaluate. Configs outside it are refused |
| `--reports-dir` | The config's `report.output_dir` | Where reports are read and saved |
| `--max-items` | 50 | Most items per run. RAG runs with the `mock` or `ollama` provider have no limit |
| `--allow-agent-code` | Off | Allows `pipeline: agent`, which runs Python code named in the config |
| `--read-only` | Off | Removes `start_evaluation` and `cancel_run` |

These limits prevent accidents. They aren't a sandbox: an assistant that can run shell commands can still run `oaeval run`.

## What leaves your machine

The server makes no network calls. An evaluation calls the providers in your config, as `oaeval run` does. The questions, answers, contexts and logs that a tool returns are sent to your client's model. API keys and provider settings aren't returned, but an error message or log may contain whatever your own code printed.
