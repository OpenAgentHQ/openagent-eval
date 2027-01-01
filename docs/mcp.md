# MCP server

`oaeval mcp` starts a local [MCP](https://modelcontextprotocol.io) server. It lets a coding assistant run your evaluations, find out why items failed, and check whether a change helped.

## Set up

```bash
pip install "openagent-eval[mcp]"
```

Then add the server to your client. Replace `/path/to/project` with your project's folder, and restart the client if it was open.

### Claude Code

```bash
claude mcp add openagent-eval -- oaeval mcp --project-dir /path/to/project
```

### Pi

```bash
pi mcp add openagent-eval -- oaeval mcp --project-dir /path/to/project
```

### OpenCode

Add this to `opencode.json`. Keep the `protocol` line: without it, OpenCode 2.6.5 can't connect ([#669](https://github.com/OpenAgentHQ/openagent-eval/issues/669)).

```json
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "servers": {
      "openagent-eval": {
        "type": "local",
        "protocol": "2026-07-28",
        "command": ["oaeval", "mcp", "--project-dir", "/path/to/project"]
      }
    }
  }
}
```

### Antigravity

With the Antigravity CLI:

```bash
agy mcp add openagent-eval -- oaeval mcp --project-dir /path/to/project
```

In the app, add the JSON below to `~/.gemini/config/mcp_config.json`.

### Claude Desktop and other clients

Most other clients use this JSON. If the file already lists servers, add only the `openagent-eval` entry.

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

Claude Desktop reads it from:

- **macOS:** `~/Library/Application Support/Claude/claude_desktop_config.json`
- **Windows:** `%APPDATA%\Claude\claude_desktop_config.json`

### API keys and paths

Some clients don't pass your shell's environment to the server. If `check_config` reports a missing API key, set it in `env` (`environment` in OpenCode). If the client can't find `oaeval`, use its full path.

### Which config is used

A tool call without `config_path` uses the file named in `OAEVAL_CONFIG`, if the server's environment sets that variable. Otherwise it uses the `config.yaml` or `oaeval.yaml` in the project folder. The file must be inside the project in both cases. Set the variable as an absolute path: a relative one starts at the folder the server was started in, not at `--project-dir`.

### Tested clients

| Client | Tested |
| --- | --- |
| Claude Code | Evaluations on Windows and macOS |
| Pi 1.9.0 | Connection only, on Windows |
| OpenCode 2.6.5 | Connection only, on Windows, with the `protocol` setting |

The other setups follow each client's documentation and haven't been tested yet. Tell us how yours went in [this discussion](https://github.com/orgs/OpenAgentHQ/discussions/668).

## Tools

| Tool | What it does |
| --- | --- |
| `check_config` | Shows the item count, provider, model and metrics, and problems such as missing packages or settings |
| `start_evaluation` | Starts an evaluation in the background and returns its `run_id` |
| `get_run` | Shows progress, or the summary once the run has finished |
| `cancel_run` | Stops a run without saving a report |
| `list_reports` | Lists saved reports, newest first |
| `get_report` | Shows scores, measurement problems and the lowest-scoring items |
| `compare_reports` | Shows which metrics and items got better or worse |
| `diagnose_report` | Finds which component caused the failures |

Each run starts a new process, so it always uses your current code and config. One evaluation runs at a time. Cancelling it or closing the client stops it, along with any processes your code started. The server deletes its temporary files when it stops, or the next time it starts if it was killed. Configs with `variants` need `oaeval run`.

Unlike `oaeval run`, a run stops before its first item if the retriever named in the config isn't available.

`compare_reports` uses only scores that both runs measured in the same way. `not_compared` lists what it left out, such as items that failed in one run, or a metric that used another scoring method.

## Limits

Set these when you start the server. Tools can't change them.

| Option | Default | Description |
| --- | --- | --- |
| `--project-dir` | Current directory | Project to evaluate. Configs outside it are refused |
| `--reports-dir` | `report.output_dir` of the project's config, or `reports` | Where reports are read and saved |
| `--max-items` | 50 | Most items per run, unless everything it calls is local |
| `--allow-agent-code` | Off | Allows `pipeline: agent`, which runs Python code named in the config |
| `--read-only` | Off | Removes `start_evaluation` and `cancel_run` |

Without `--reports-dir`, the folder follows the config the server finds in the project. Passing another `config_path` doesn't change it.

A run counts as local if its LLM (`mock` or `ollama`), retriever (`mock`, `bm25`, `memory`, `faiss` or `chroma`) and embedder run on your machine. It doesn't if a plugin replaces one of them, or if it uses a metric that calls OpenAI: `faithfulness` and `answer_relevancy` do when Ragas is installed, and `hallucination` does when DeepEval is.

LanceDB counts as local when its `uri` points to a folder such as
`./data/lancedb` and the rest of the run is local. A URI containing `://`,
such as `s3://bucket/db`, keeps the item limit.

Datasets, and the reports folder you choose, can be outside the project. `get_report` refuses files in the reports folder that link to somewhere else.

These limits prevent accidents. They aren't a sandbox: an assistant that can run shell commands can still run `oaeval run`.

## What leaves your machine

The server makes no network calls. An evaluation calls the providers in your config, as `oaeval run` does. The questions, answers, contexts and logs that a tool returns are sent to your client's model. API keys and provider settings aren't returned, but an error message or log may contain whatever your own code printed.
