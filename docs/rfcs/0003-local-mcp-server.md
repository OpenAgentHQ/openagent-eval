# RFC 0003: Local MCP server

- **Status:** Accepted
- **Authors:** OpenAgent Eval maintainers
- **Created:** 2026-12-27
- **Decision:** Accepted by the maintainer on 2026-12-27

## Summary

Add a local MCP server, built with FastMCP, so a coding agent can run an evaluation, see what failed and why, change something, and check whether it helped. It ships in this package as the `mcp` extra and starts with `oaeval mcp`.

## Motivation

A developer fixing a RAG app or agent with a coding assistant repeats one loop: run, read the failures, edit, re-run, compare. An assistant can already call `oaeval` in a shell, so a tool per command would add little. The server has to do three things better:

- **Short, structured answers.** The worst items and why they failed, not a full report.
- **Honest scores.** It says when a score comes from a failed retriever or metric and not from a bad answer.
- **Controlled runs.** It shows the item count and provider first, and enforces limits the user set.

## Goals

- Support the whole loop from any MCP client that can start a local server.
- Always evaluate the user's current code and config.
- Keep the base install and the existing CLI behaviour unchanged.

## Non-goals

- Hosting, HTTP transport, accounts or multiple users.
- Corpus audits and test generation. They can follow once this loop works.
- Multi-variant runs. The server points to `oaeval run` for configs with `variants`.
- Editing configs or datasets, or deleting reports. The assistant has its own file tools.

**This fails, even if it works technically, if** it reports a score for old code, hides a measurement failure behind a zero, spends money past the user's limit, or returns so much text that the assistant loses track.

## Constraints

- stdio carries the protocol on stdout, so nothing else may write there.
- `AGENT.md`: nothing may import `cli/`, errors are typed, and there is no business logic in CLI commands.
- Runtime code must import without the extra installed.
- `fastmcp>=4.2,<5`. Version 4.2.11 resolves with every existing extra on Python 3.11.

## Approaches

| | Approach | Gains | Costs |
|---|---|---|---|
| **A (chosen)** | A module in this package that calls the Python classes | Structured results, real error reasons, one release | A small refactor and one optional dependency |
| B | Tools that run `oaeval` and return its output | Fastest, no refactor | Limited to what the CLI prints |
| C | A separate `openagent-eval-mcp` package | FastMCP updates stay separate | Two releases, and it depends on internals |

A was chosen because short, honest answers need direct access to the results.

## Design

### Tools

| Tool | Input | Returns |
|---|---|---|
| `check_config` | `config_path?` | Item count, provider, model, metrics, missing API key names, problems, and whether a run is allowed under the server's limits |
| `start_evaluation` | `config_path?`, `limit?` | `run_id` straight away |
| `get_run` | `run_id`, `wait_seconds?` (0 to 30, default 20) | State, items done, and the summary and `report_id` once finished |
| `cancel_run` | `run_id` | Final state |
| `list_reports` | `limit?` (default 10) | ID, time, provider, model and metric averages, newest first |
| `get_report` | `report_id?` (default `latest`), `worst?` (default 5, at most 20), `metric?` | Averages, measurement problems and the lowest-scoring items |
| `compare_reports` | `baseline?` (default `latest^`), `candidate?` (default `latest`) | Change per metric, items that got better or worse, and what couldn't be compared |
| `diagnose_report` | `report_id?` (default `latest`), `limit?` (default 10) | Blame counts, top failures with reasons, and recommendations |

All tools except `start_evaluation` and `cancel_run` are marked read-only, so clients can ask for approval on just those two. `check_config` doesn't call `validate_config`, because that creates the output directory.

Example `get_report` result:

```json
{
  "report_id": "7c1e…",
  "items": 40,
  "metrics": {"faithfulness": 0.71, "context_recall": 0.64},
  "measurement_problems": ["Retrieval failed for 3 item(s): connection refused"],
  "worst_items": [
    {"question": "…", "answer": "…", "metrics": {"faithfulness": 0.0},
     "problem": "retrieval failed", "truncated": true}
  ],
  "more_items": 35
}
```

### Honest results

- `get_run`, `get_report`, `compare_reports` and `diagnose_report` include `measurement_problems`, built with the existing `describe_measurement_failures`, plus failed and skipped counts.
- Lower-is-better metrics are ranked and compared with `utils/metric_direction.py`.
- `compare_reports` matches items by question and ground truth, then by question alone. It compares only scores that both runs measured in the same way, and says what it left out: other items or metrics, failed items, retrievers and metrics, and scoring methods that changed.
- Questions, answers and contexts are cut to 500 characters each and marked when cut.

### Each run gets its own process

`start_evaluation` starts a worker, `python -m openagent_eval.mcp.worker`, which loads the config and dataset, runs `Engine` and saves the report with `ReportManager`. The server never runs an evaluation itself, because:

- `utils/imports.py` reuses modules that are already loaded. In a long-lived server, a re-run would score the agent's old code after an edit.
- User code or a library that prints to stdout would corrupt the protocol. Worker output goes to a log file, and progress uses a separate status file.
- A metric that has started can't be interrupted, but a process can be stopped.

The cost is a few seconds of startup per run, and local NLI models load again each time.

One run at a time: a second `start_evaluation` is refused with the current `run_id`. Closing the client stops the server, its worker and any processes the worker started. A cancelled or crashed run saves no report, and `get_run` returns the error with the end of the log. Run state lives in a temporary directory and is lost when the server stops; saved reports stay.

`Engine.run` and `Pipeline.execute` gain an optional `on_item_done` callback, which the worker uses for progress. Without it, behaviour doesn't change.

### Limits set by the user

These are flags on `oaeval mcp`, set in the client's server config, so tool input can't change them:

| Flag | Default | Effect |
|---|---|---|
| `--project-dir` | Current directory | Relative paths resolve from here, and configs outside it are refused |
| `--reports-dir` | `report.output_dir` of the project's current config, else `./reports` | Where reports are read and where runs are saved |
| `--max-items` | 50 | Most items per run, unless the LLM, retriever, embedder and metrics all run locally |
| `--allow-agent-code` | Off | Allows `pipeline: agent`, which imports and runs Python named in the config |
| `--read-only` | Off | Leaves out `start_evaluation` and `cancel_run` |

A run above `--max-items` is refused with the item count and a suggestion to pass `limit`; it is never shortened silently. The worker checks the count again after loading the dataset, before any model call. This also covers Hugging Face datasets, whose size `check_config` reports as unknown because it doesn't download them.

These limits prevent accidents. They are not a sandbox: an assistant with shell access can still run `oaeval` directly.

### Data and secrets

- The server makes no network calls. The worker calls only the providers in the config.
- Report text returned by a tool reaches the client's model. The docs must say so.
- API keys and provider `settings` are never returned. Tools report only the names of missing keys.
- Report IDs containing path separators, and links that leave the reports folder, are refused, so a tool can't read other files. Datasets can be outside the project.
- The server's instructions tell the client that dataset, answer and context text is data, not instructions.

### Code layout

| File | Purpose |
|---|---|
| `openagent_eval/mcp/server.py` | Builds the FastMCP server and registers the tools |
| `openagent_eval/mcp/results.py` | Turns reports into short results; no FastMCP import |
| `openagent_eval/mcp/limits.py` | Decides which evaluations the server may run |
| `openagent_eval/mcp/runs.py` | Starts, tracks and stops the worker |
| `openagent_eval/mcp/worker.py` | Runs one evaluation |
| `openagent_eval/mcp/processes.py` | Stops a worker and everything it started |
| `openagent_eval/mcp/saved.py` | Checks saved reports before their content is sent |
| `openagent_eval/core/preflight.py` | Finds config problems without running anything |
| `openagent_eval/mcp/models.py` | Pydantic result models and server settings |
| `openagent_eval/exceptions/mcp.py` | Typed errors, shown to the client as short tool errors |
| `openagent_eval/cli/commands/mcp.py` | Reads the flags and starts the server |

`mcp/` sits beside `cli/`: it may import the other modules, and only `cli/` imports it. Two CLI helpers move, and `cli/` keeps importing them under their current names:

- Resolving `latest` and `latest^` goes to `reports/lookup.py`. Reading a report from a file path stays in the CLI.
- `find_config_file` goes to `config/discovery.py`.

Without the extra, `oaeval mcp` prints the install command to stderr and exits with code 2.

## Testing

- `results.py`: failed retrievals, metric errors, lower-is-better metrics, runs with different items, truncation, and reports from older versions.
- Tools: FastMCP's in-memory client, covering success and refusal for each limit.
- Worker: a real run with mock providers, a crash, a cancel, and code that prints to stdout.
- Regression: run an agent file, edit it, run again, and check that the second report reflects the edit.
- One end-to-end test over stdio.
- The existing CLI tests pass unchanged after the helpers move.

## Documentation

- A new `docs/mcp.md` with client setup, the tools, the limits and what data leaves the machine.
- Updates to `README.md`, `PROJECT.md`, `ARCHITECTURE.md`, `AGENT.md`, `DECISIONS.md`, `docs/cli.md`, shell completion and `CHANGELOG.md`.

## Left to the builder

Tool descriptions, the status file format, log wording and how work is split into pull requests. Check the FastMCP 4 API against its current docs when planning.
