# CLI Reference

OpenAgent Eval ships a [Typer](https://typer.tiangolo.com)-based command line interface named `oaeval`.

## Global options

| Option | Description |
| --- | --- |
| `--version`, `-V` | Show the installed version and exit |
| `--help` | Show help for any command |
| `--quiet`, `-q` | Suppress non-essential output |
| `--json` | Output machine-readable JSON |
| `--no-color` | Disable color output |
| `--verbose`, `-v` | Include debug and info logs from OpenAgent Eval on stderr |

```bash
oaeval --version
oaeval --help
oaeval --quiet run config.yaml
oaeval --json run config.yaml
oaeval --json audit ./docs --checks staleness > audit.json
```

## `oaeval init`

Create a `config.yaml` with default settings in the current directory.

```bash
oaeval init
oaeval init --config eval.yaml --force
oaeval init --interactive
```

| Option | Description |
| --- | --- |
| `--config`, `-c` | Path to create (default `config.yaml`) |
| `--force`, `-f` | Overwrite an existing file without prompting |
| `--interactive/--no-interactive` | Use interactive wizard or defaults (default: `--interactive`) |

The interactive wizard guides you through:
1. Dataset path selection
2. LLM provider selection (OpenAI, Anthropic, Gemini, Groq, OpenRouter)
3. Model selection based on provider
4. Retriever selection (Chroma, Qdrant, Pinecone, Weaviate, FAISS, Memory)
5. Metric preset (Quick, Standard, Comprehensive)
6. Output format selection

## `oaeval validate`

Validate configuration without running evaluation.

```bash
oaeval validate config.yaml
oaeval validate
```

| Argument | Description |
| --- | --- |
| `config_path` | Path to configuration file (optional, auto-discovered if not provided) |

The validate command checks:
- YAML syntax validity
- Configuration schema compliance
- API key availability
- That the dataset loads and its items are valid (Hugging Face Hub datasets are not downloaded or checked)
- Output directory accessibility
- Provider configuration
- Metric configuration

## `oaeval run`

Run an evaluation pipeline using a configuration file.

```bash
oaeval run config.yaml
oaeval run config.yaml --output html --verbose
oaeval run config.yaml --dry-run
oaeval run config.yaml --metrics faithfulness,answer_relevancy,latency
```

| Argument | Description |
| --- | --- |
| `config_path` | Path to the configuration file (optional, auto-discovered if not provided) |

| Option | Description |
| --- | --- |
| `--output`, `-o` | Override output format: `terminal`, `markdown`, `html`, `json` |
| `--verbose`, `-v` | Enable verbose output |
| `--dry-run` | Validate config and show evaluation plan without running |
| `--metrics`, `-m` | Comma-separated list of metrics to run (overrides config). Unknown names are ignored with a warning; if none is known, the command exits with code 2 |

A config with a `variants` list runs every variant on the same dataset and ranks them. See [`variants`](config-reference.md#variants).

```bash
oaeval run examples/variant-comparison/config.yaml
oaeval --json run examples/variant-comparison/config.yaml   # ranking as JSON
```

## `oaeval report`

View a stored evaluation report.

```bash
oaeval report latest
oaeval report exp-001 --output html
oaeval report latest --json
```

| Argument | Description |
| --- | --- |
| `report_id` | Report ID, or `latest` for the most recent run |

| Option | Description |
| --- | --- |
| `--output`, `-o` | Output format (default `terminal`) |
| `--output-dir`, `-d` | Reports directory (default `./reports`) |

## `oaeval compare`

Compare two experiments side by side.

```bash
oaeval compare exp-001 exp-002
oaeval compare exp-001 exp-002 --metrics faithfulness answer_relevancy
```

| Argument | Description |
| --- | --- |
| `experiment_a` | First experiment ID or path |
| `experiment_b` | Second experiment ID or path |

| Option | Description |
| --- | --- |
| `--metrics`, `-m` | Specific metrics to compare (default: all) |
| `--output-dir`, `-d` | Reports directory (default `./reports`) |

## `oaeval history`

Show a metric's value across locally saved runs, oldest first. The change
column compares each value with the previous run that recorded that metric.
Runs missing the metric are skipped. The command reads the existing JSON
files under `./reports`, including runs saved with `--output json`.

```bash
oaeval history hit_rate
oaeval history latency --output-dir results/
oaeval --json history faithfulness
```

## `oaeval benchmark`

Preview or submit an aggregate-only summary of one saved report to the
community benchmark repository. Submission is opt-in each time and never
happens during `oaeval run`. See [Community benchmarks](benchmarks.md) for
exactly what is sent.

```bash
oaeval benchmark preview latest --task general_qa   # print the payload, offline
oaeval benchmark submit latest --task general_qa    # confirm, then open the issue form
```

| Option | Description |
|--------|-------------|
| `--task`, `-t` | Task label from the fixed list (required) |
| `--output-dir`, `-d` | Reports directory (default `./reports`) |
| `--yes` | `submit` only: skip the prompt for this one command |

## `oaeval diagnose`

Attribute each failed item in a saved report to the component that caused it: retrieval, generation or chunking for RAG items. For items with tool-call traces (`expected_tool_calls` and `actual_tool_calls`, or the trajectory saved by `pipeline: agent`), it compares the calls step by step and names the first step that went wrong: a wrong tool, wrong arguments, a missing or extra call, a tool error, or the step limit. Those failures are blamed on `tool_call`.

If the model call failed, diagnosis reports a `generation_error` with the saved error message or, for an exception without a message, its type. It skips checks on the placeholder scores and contexts, even when the run did not measure answer relevancy.

If the retriever failed on an item, it gets a `retrieval_error` failure and retrieval is the primary blame. The contexts in that item come from the dataset, so the other retrieval checks and the chunking checks are skipped. The answer is still checked. The report shows the reason of the first `retrieval_error`; `--verbose` shows it for each failure. A wrong tool call stays the primary blame.

```bash
oaeval diagnose reports/<report-id>.json
oaeval diagnose reports/<report-id>.json --verbose     # each failure with its step
oaeval diagnose reports/<report-id>.json --threshold 0.5
```

| Option | Description |
| --- | --- |
| `--output`, `-o` | `terminal` (default) or `json` |
| `--threshold`, `-t` | Minimum confidence for a failure to be reported (default `0.3`) |
| `--verbose`, `-v` | Show each failure, its step and its reason |

## `oaeval audit`

Run `oaeval audit ./docs --checks staleness` to see the report in the terminal. Add `--output json` to get a JSON report. Any other value for `--output` exits with code 2 before the audit starts. Invalid corpus input (including unsupported single files and empty corpora) also exits with code 2 and a diagnostic on stderr; JSON mode leaves stdout empty on error. Redirected terminal reports omit animated progress; on non-Unicode output streams, characters that cannot be encoded are shown as readable escapes.

A check that can't run is skipped, and the report gives the reason. For example, `coverage` needs at least 4 documents. If none of the selected checks can run, there is no score to report: the command exits with code 6, and JSON mode leaves stdout empty. In the SDK, `CorpusAuditor.audit()` raises `CorpusAuditError`.

## `oaeval synth`

Generate test cases from a corpus (`--corpus`) or from inline text (`--text`). `--adversarial` adds adversarial cases. By default it generates all five types: `unanswerable`, `ambiguous`, `misleading`, `multi_hop` and `counterfactual`. `--types` limits them, and the LLM is only called for the types you list.

```bash
oaeval synth --corpus ./docs --count 20 --output dataset.json
oaeval synth --corpus ./docs --adversarial --types unanswerable,misleading
```

Use `--output` to save the dataset. The file format is `huggingface` by default. Pass `--format json` or `--format jsonl` to change it. An unknown format exits with code 2 before the command calls a model or writes a file.

If no test case is generated, for example because every LLM call failed, the command exits with code 1 and writes nothing. An existing output file is left as it is. The warnings logged above the error give the cause. If only some calls fail, the cases that were generated are saved and the command exits with code 0. The SDK returns an empty dataset instead of raising. The `mock` LLM provider doesn't return questions, so with it this command generates nothing.

## `oaeval list`

List previous evaluation runs.

```bash
oaeval list --limit 20
oaeval list --sort score --limit 5
oaeval list --search "data/questions" --sort date
```

| Option | Description |
| --- | --- |
| `--limit`, `-l` | Number of evaluations to show (default `10`) |
| `--output`, `-o` | Filter by output format |
| `--output-dir`, `-d` | Reports directory (default `./reports`) |
| `--sort`, `-s` | Sort by: `date`, `score`, or `cost` (default `date`) |
| `--reverse`, `-r` | Reverse sort order |
| `--search` | Search reports by config path or ID |

## `oaeval delete`

Delete evaluation reports.

```bash
oaeval delete exp-001
oaeval delete latest
oaeval delete "latest^"
oaeval delete all --force
```

| Argument | Description |
| --- | --- |
| `report_id` | Report ID, `latest` for the newest saved report, `latest^` for the previous report, or `all` |

| Option | Description |
| --- | --- |
| `--output-dir`, `-d` | Reports directory (default `./reports`) |
| `--force`, `-f` | Skip confirmation prompt |

In Windows `cmd.exe`, always type `"latest^"` with the double quotes. Without them, `cmd.exe` removes the `^` and the command deletes the newest report instead.

Positional deletion ignores unrelated JSON objects and only selects saved reports with
a nonempty report ID and a valid creation timestamp. If a report cannot be read or
dated, or multiple candidates have the selected creation time, the command refuses
to delete rather than guessing. Inspect the files and specify the report ID explicitly
if needed. An explicit ID can remove a damaged regular report file after the usual confirmation; its creation time is shown as `unknown` if it cannot be read or dated. `--force` skips confirmation but does not bypass the selection checks.

## `oaeval doctor`

Check the environment, installed dependencies, and API key availability.

```bash
oaeval doctor --verbose
oaeval doctor --check-api
```

| Option | Description |
| --- | --- |
| `--verbose`, `-v` | Show detailed information |
| `--check-api` | Test API connectivity (requires API keys) |

The doctor command checks:
- Python version compatibility
- Required dependencies
- API key availability
- API connectivity (with `--check-api`)
- Configuration file presence

Use this when something looks wrong after [installation](installation.md).

## `oaeval completion`

Generate shell completion script.

```bash
oaeval completion bash
oaeval completion zsh
oaeval completion fish
```

| Argument | Description |
| --- | --- |
| `shell` | Shell to generate completion for: `bash`, `zsh`, or `fish` |

### Installing completion

```bash
# Bash
oaeval completion bash >> ~/.bashrc

# Zsh
oaeval completion zsh >> ~/.zshrc

# Fish
oaeval completion fish > ~/.config/fish/completions/oaeval.fish
```

## `oaeval mcp`

Start a local MCP server so AI assistants can run and explain evaluations. Needs the `mcp` extra.

```bash
oaeval mcp --project-dir ./my-rag-app --max-items 20
```

See [MCP server](mcp.md) for client setup, tools and limits.

## Exit Codes

The CLI returns the following exit codes so scripts and CI/CD pipelines can check command results.

| Code | Meaning |
| --- | --- |
| `0` | Success |
| `1` | General or runtime error |
| `2` | Invalid CLI usage or configuration error |
| `3` | Dataset error, such as a missing or invalid dataset file |
| `4` | Provider error, such as an unknown provider name or a missing API key |
| `5` | Metric error, such as an unknown metric name |
| `6` | Corpus error: an audit failed, or none of its checks could run |

Two commands that check something have their own use for these codes. `oaeval validate` exits with code 2 for every problem it finds. `oaeval test` exits with code 1 when the evaluation fails or misses a threshold, and with code 2 for a configuration error.

## Config auto-discovery

OpenAgent Eval automatically finds your configuration file:

1. Explicit path via command argument
2. `OAEVAL_CONFIG` environment variable
3. `config.yaml` or `config.yml` in current directory
4. `oaeval.yaml` or `oaeval.yml` in current directory
5. Parent directories up to filesystem root

## Next steps

- Embed evaluations in tests via the [API Reference](api.md).
- See real commands in [Examples](examples/index.md).
