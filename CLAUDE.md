# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Follow the engineering handbook in `AGENT.md`, imported here:

@AGENT.md

OpenAgent Eval is a local-first CLI (`oaeval`) and SDK (`openagent_eval`) for evaluating RAG systems and agents. Python 3.11+, managed with `uv`.

## Commands

```bash
uv sync --extra corpus --extra bm25   # plain `uv sync` lacks numpy, which breaks test collection
uv run pytest                         # all tests
uv run pytest tests/unit/test_core/test_engine.py            # one file
uv run pytest tests/unit/test_core/test_engine.py -k <name>  # one test
uv run pytest tests/contract          # shared provider interface checks
uv run ruff check . && uv run ruff format .
uv run mypy openagent_eval/
uvx towncrier==26.9.0 build --draft --version preview   # preview changelog.d/ entries
uv run python scripts/changelog_validator.py            # after a release updates CHANGELOG.md
```

CI installs `--all-extras` (includes torch). It fails on any test (unit, contract or integration), coverage below 75%, `ruff check`, `ruff format --check` or `mypy`.

On Windows, set `PYTHONUTF8=1`: without it the changelog validator and the `oaeval --help` test fail on cp1252 output.

To run an evaluation without API keys, set both `llm.provider` and `retriever.provider` to `mock` (full config in `README.md`). Runs write JSON to `./reports`, which is gitignored.

## Architecture

Module paths below are relative to `openagent_eval/`.

`oaeval run` flow: `config/loader.py` (YAML to Pydantic `Config`, including legacy formats) → `datasets/factory.py` → `core/engine.py` (builds the LLM, retriever and metrics) → `core/pipeline.py` (per item: retrieve, generate, score) → `reports/manager.py` (saves the JSON that `report`, `compare`, `history` and `diagnose` work from). `oaeval test` runs the same engine with threshold gates from `cicd/`.

`corpus/` (audit), `diagnosis/` (blame attribution) and `synthesis/` (test data generation) are separate subsystems with their own commands, not pipeline stages.

### Failures become scores, not crashes

Check logs and report metadata before trusting a zero:

- `Engine` logs a warning and continues with `None` if the retriever can't be built, treating every item as a retrieval failure. An LLM that can't be built raises `ProviderError` instead.
- A retriever error falls back to the dataset's `context`, with the reason in `metadata["retrieval_error"]` and a count in the summary's `retrieval_failures`. Metrics listed under `metrics.retrieval` skip the item, because the fallback isn't what the retriever returned. It is deliberately left out of `result.errors`, because `successful_evaluations` is derived from that list's length.
- A metric that raises gets its worst score: 0.0, or 1.0 if its class sets `higher_is_better = False`, as `hallucination` does. The message goes in the item's `metadata["metric_errors"]`, with a count per metric in the summary.
- `oaeval test` and the pytest plugin fail on retrieval failures (when the config names a retriever or retrieval metrics) and metric errors. To check thresholds only, use `oaeval test --no-fail-on-error`, or `fail_on_error=False` in the SDK.
- Metrics such as `faithfulness` fall back from Ragas to NLI to word overlap depending on installed extras. `metadata["metric_methods"]` records which one ran.
- A metric can decline to score an item by returning `metadata["skipped"] = True`. The item then has no score for it, the reason goes in `metadata["metric_skipped"]`, and the run average and threshold gates cover only scored items. `cost_estimate` does this for unknown prices, and `latency` and `token_count` for cached answers. A failed item gets no score from `latency`, `token_count`, `cost_estimate` or any configured `performance`/`cost` metric; its other metrics get their worst score.
- The exception: one item exceeding `timeout` aborts the whole run with `MetricExecutionError`, whether `parallel` is on or off. The timeout is per item and covers retrieval and generation (or the agent's steps and tools), not scoring or waiting to be scored. A `TimeoutError` raised by a provider only fails that item.

### Extending

- **Metric**: subclass `BaseMetric`. `evaluate(**kwargs)` is synchronous and must return a score in [0, 1]. The pipeline calls it in one worker thread per run, so it doesn't block the event loop, and never runs two metrics at once, even in overlapping runs. If a run ends early, its remaining metrics don't start. `Engine` instantiates it with no arguments. Register it in `METRIC_REGISTRY` (`metrics/__init__.py`) **and** in the hardcoded category lists in `config/loader.py` and `_apply_metrics_override` in `cli/commands/run.py`; otherwise legacy configs and `--metrics` drop it.
- **LLM provider**: add it to `_LLM_PROVIDERS` in `providers/factory.py`, or register it under the `openagent_eval.providers` entry point (`docs/providers/adding-provider.md`). The pipeline calls `generate_with_usage`; the `LLMProvider` default derives usage from `get_token_count`, so override it when the API reports exact usage.
- **Retriever**: add it to `_RETRIEVER_PROVIDERS`. Declare `SETTINGS_KEYS` to have unknown settings caught.
- Add a contract test for each new provider (see `tests/contract/README.md`).
- **Entry points**: the engine resolves retrievers and LLM providers this way, with installed plugins taking precedence over built-ins. `core/registry.py` and `plugins/` exist for the other types, but evaluation runs don't consult them.

## Project rules

In addition to `AGENT.md`:

- Use Conventional Commits (`type(scope): description`), authored as the repository owner.
- No AI attribution in commits, PRs, issue comments or review comments: no AI `Co-Authored-By`, no "Generated by" or "Generated with" lines.
- Every PR must add a changelog entry as a new file, `changelog.d/<short-name>.<type>.md`, that says what changed and ends with the GitHub user who opened the PR, as `Description (@username)`. Don't edit `CHANGELOG.md` outside a release. See `changelog.d/README.md`. If a PR has no changelog entry, block it: don't approve or merge it until one is added.
- When opening a PR, fill in `.github/PULL_REQUEST_TEMPLATE.md`, including its changelog checklist item. Only tick items that are actually done.
- Runtime code must import without `pytest` installed, including `openagent_eval/cicd/plugin.py`.
- The version lives in both `pyproject.toml` and `openagent_eval/__init__.py`.
- `INSTRUCTIONS.md` has the formatting rules for issues, PRs and docs.
