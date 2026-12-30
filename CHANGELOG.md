# Changelog

All notable changes to OpenAgent Eval will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/).

Changes for the next release are listed in [`changelog.d/`](https://github.com/OpenAgentHQ/openagent-eval/tree/main/changelog.d).

---

## [Unreleased]

---

<!-- towncrier release notes start -->

## [2.0.0] - 2026-12-29

**Check the `metrics` section of your config before upgrading.** Naming any metric group now turns off the groups you leave out. A config that only named `generation` also ran the default retrieval, latency and token metrics in 1.x, and no longer does. To keep them, name every group you want. These are the defaults:

```yaml
metrics:
  retrieval: [context_precision, context_recall, mrr]
  generation: [faithfulness, answer_relevancy]
  performance: [latency]
  cost: [token_count]
```

Configs without a `metrics` section are not affected. A misspelled group name used to be ignored and is now an error. In `oaeval test`, a threshold fails if its metric no longer runs.

### Breaking

- Naming any metric group now disables omitted groups. To retain previous scores, explicitly list all desired groups. Omitting `metrics` or using `metrics: {}` keeps the defaults; `metrics: null` (including a bare `metrics:`) is invalid. Unknown groups are rejected, and validation and CI test commands require at least one metric. The run command warns, but continues, if the config selects no metrics. (#480) (@Harshit-2118)

### Added

- `Engine.run` accepts an `on_item_done` callback that reports progress after each item. (@himanshu231204)
- `oaeval mcp` starts a local MCP server, so AI assistants can run evaluations, find out why items failed and compare runs. Install it with `openagent-eval[mcp]`. Runs are limited to 50 items by default, unless everything they call is local, and agent evaluations need `--allow-agent-code`. (@himanshu231204)

### Changed

- `AGENT.md` points to `Release.md` for the release steps instead of a file that was never in the repository. (@himanshu231204)
- Reuse successful NLI pair scores between metrics while scoring one item without retaining the text across items or runs. (#481) (@Harshit-2118)
- Update the documented Python version requirement and list all 22 built-in metrics across five categories. (#528) (@kakashsunny)
- Changelog entries are now separate files in `changelog.d/`, merged into `CHANGELOG.md` at release, so pull requests no longer conflict over them. (#590) (@himanshu231204)
- Pull request checks finish sooner: lint, tests and the package build run in parallel, coverage is measured once, and the Docker image is built once and only when its inputs change. (#590) (@himanshu231204)
- Add the Bityodha Developers Discord invite to the README for community discussions and collaboration. (@himanshu231204)
- Upgrade the issue claim workflow from `actions/github-script@v7` to `actions/github-script@v9` so it runs on Node.js 24 instead of the deprecated Node.js 20. (@srimon12)

### Fixed

- Skip empty clusters in corpus coverage audits when documents have identical embeddings. (@Pybsama)
- Report failed model calls and their error messages in diagnosis even when answer relevancy was not measured. (@llllixin)
- Use only labelled update dates in the corpus staleness check (@jay23606)
- The corpus staleness audit now ignores numeric `updated_at`-style metadata values that are out of the platform's timestamp range, such as `1e20`, instead of aborting the audit with `OverflowError`. (@jay23606)
- Setup guides now run `uv sync --extra corpus --extra bm25`, so `uv run pytest` collects without a `numpy` import error. A new test keeps the guides in step. (@jay23606)
- Show standard Python logs from openagent_eval alongside Loguru messages with `--verbose`. (@iyuzhang)
- The `pgvector` retriever now scores L2 distances using `1 / (1 + distance)`. Distances of 1 or greater now produce distinct, positive scores. (#494) (@srimon12)
- `bleu` and `rouge` now fall back to simple scoring when HuggingFace `evaluate` cannot be imported or loaded. Errors from `compute()` and invalid scores still propagate to CI error handling. (#496) (@srimon12)
- Ignore a `chunk_size` or `chunk_overlap` in item metadata that isn't a number, instead of stopping the whole diagnosis. (#503) (@Nabeel-Ahmad07)
- The terminal report now renders bracketed text in questions literally, so a question such as `What is RAG in [section 2]?` is no longer cut off and `[/x]` no longer raises a markup error. (#510) (@Ranjan-R-2001)
- Include the required model in mock LLM documentation examples. (#519) (@MuhammadWaqas5775)
- Clarify how to report missed thresholds without failing a GitHub Actions job in the CI/CD guide. (@PHJ2000)
- Clarify plugin entry-point groups and discovery behavior in `docs/plugin-development.md`. (#541) (@sweetytweety2406-wq)
- `oaeval diagnose` now prioritises advice for known failures and warns when retrieval or generation scores are missing. `DiagnosisReport` and JSON output include per-component `diagnostic_coverage` counts even when recommendations are limited. The health score is unchanged. (#565) (@TraceAndTinker)
- `oaeval compare` now uses the full-run averages and item counts in a report summary, so text comparisons of truncated JSON reports agree with `--json` and pick the right winner. `--metrics` also filters summary metrics. (#584) (@srimon12)
- `oaeval diagnose` no longer says "System appears healthy" when items lower the health score without a listed failure. It now says how many had only failures below `--threshold`, and how many agent items could not be checked. (@himanshu231204)
- The `bm25`, `memory` and `faiss` retrievers accept integer document ids and convert them to strings. One integer id used to stop the whole index from building, so every query failed. (#531) (@PatrikPavlin)
- Diagnosis uses the retrieval metrics `hit_rate`, `mrr`, `recall_at_k`, `precision_at_k` and `ndcg`, and `hallucination`. A run that scored 0 on retrieval or 1.0 on hallucination used to be reported as healthy. (#535) (@PatrikPavlin)
- Reject unknown formats in `oaeval audit --output` and `oaeval synth --format` before auditing a corpus or calling a model. (#506) (@SpringYearn)
- `oaeval init` shows the real number of metrics in each preset: 5 for Quick, 7 for Standard and 11 for Comprehensive. It used to say 3, 5 and 9. (#538) (@PatrikPavlin)
- Remove literal `$PINECONE_API_KEY` from the Pinecone example in `docs/12_retrievers.md` and note that `PINECONE_API_KEY` should be exported instead. (#526) (@Song-d-s)
- Normalize Chroma relevance scores so the closest match gets the highest score: `normalize_distance` now converts cosine, L2 and inner-product distances into similarities. (@srimon12)
- Preserve literal brackets and line breaks when redirecting Markdown and HTML reports, without the terminal header or footer. (@Pybsama)
- `oaeval run --metrics` exits with code 2 and lists the valid metrics when none of the given names is known. It used to run the whole evaluation, including paid LLM calls, and score nothing. (#512) (@PatrikPavlin)
- Replace the invalid Discord invite on the documentation site with the working one. (@himanshu231204)
- Fix provider class names (`LLMProvider`, `Retriever`) in `docs/contributing.md` and replace `Evaluator` with `Engine` in `docs/04_architecture.md`. (@sweetytweety2406-wq)
- Fix `uvx` command in `docs/installation.md` to use `uvx --from openagent-eval oaeval`. (#521) (@sweetytweety2406-wq)

---

## [1.1.2] - 2026-12-29

**Upgrade if you use a hosted provider.** Then search your saved reports and logs for `Illegal header value`, and replace any API key you find there. Upgrading doesn't clean up old files.

### Security

- API keys no longer appear in error messages, logs or saved reports when a key contains a line break, a space or another character that can't be sent. This affected the OpenRouter provider and the Qdrant and Weaviate retrievers, the Gemini provider with some versions of its client, and error tracebacks from the OpenAI and Groq providers. Space around a key is now ignored, and other unusable characters are refused before any request. Config errors no longer quote the config's values. (@himanshu231204)

---

## [1.1.1] - 2026-12-25

**Scores can change** for `faithfulness` and `hallucination` on answers with lists, and for `LLMJudgeMetric` in evaluation runs, where it used to score 0.0. Check your thresholds if you use them.

### Changed

- Each release now publishes a Docker image with its version as the tag, such as `ghcr.io/openagenthq/openagent-eval:1.1.1`. The image also includes the OpenAI, Anthropic, Gemini and Groq clients and the BM25 retriever, so it can run real evaluations. (@himanshu231204)
- The README lists contributors with their photos, and its metrics, retrievers, commands and SDK example match the current release. It also says what's new and which Python version is required. (@himanshu231204)

### Fixed

- `faithfulness` and `hallucination` no longer treat the last item of a list as a claim of its own when they use the NLI check. A correct answer such as "The app supports English, Hindi, and Tamil" used to be scored as partly or fully made up. Scores can change for answers with lists. (#477) (@himanshu231204)
- `LLMJudgeMetric` now scores pipeline answers against the question or retrieved passages. It previously returned `0.0` without calling the judge. Custom criteria can use `premise_source="ground_truth"` to compare answers with a reference. (#460) (@TraceAndTinker)

---

## [1.1.0] - 2026-12-25

**Check your score thresholds before you upgrade.** This release corrects several metrics, so some CI gates may give a different result:

- Scores change for `answer_relevancy`, `safety` and `hallucination`, and for `faithfulness` on long contexts and on answers with lists or citations.
- Failed items and metrics that raise an error now count as 1.0 for `hallucination`, not 0.0.
- `LLMJudgeMetric` raises `MetricExecutionError` when the judge fails, instead of returning 0.0 or 0.5.
- The `evaluation` extra no longer installs DeepEval. The `elasticsearch` extra installs client 8 instead of 9.

### Changed

- The `elasticsearch` extra now installs the version 8 client, which works with Elasticsearch 8 and 9 servers. Version 8 servers rejected every query from the version 9 client that pip used to install. (#469) (@himanshu231204)
- `CLAUDE.md` now says that failed items and metrics that raise get the metric's worst score, not always 0.0. (#460) (@himanshu231204)

### Fixed

- The `elasticsearch` retriever now returns `k` documents in `knn` mode when `k` is above 10. It used to stop at 10 without a warning. (#470) (@himanshu231204)
- The `pgvector` retriever now reconnects and repeats the query when the server has dropped the connection, for example in a restart. Before, every later query in the run failed. (#471) (@himanshu231204)
- Metrics can now say that a lower score is better, with `higher_is_better = False` on the metric class. `hallucination` does, and each run's summary lists such metrics. (#460) (@himanshu231204)
- `oaeval compare` and variant rankings no longer count more hallucination as an improvement. Lower-is-better metrics are marked, and count as `1 - score` in the overall score. This also fixes comparisons of reports saved by older versions. `oaeval list --sort score` ranks runs the same way. (#460) (@himanshu231204)
- Failed items and metrics that raise an error now count as the metric's worst score: 0.0, or 1.0 where lower is better. Failed items still get no latency, token count or cost score. Before, they counted as 0.0, so a run where every LLM call failed got a perfect `hallucination` score. As a result, a gate such as `hallucination:lt:0.05` with `--no-fail-on-error` now fails when enough items failed, instead of passing. (#460) (@himanshu231204)
- Terminal, Markdown and HTML reports now show how many retrievals failed and why. They also mark metrics where lower is better, such as `hallucination`, and colour and average them correctly. (#460) (@himanshu231204)
- `oaeval run` can now load the `json` and `huggingface` files that `oaeval synth` writes. Only `jsonl` worked before. (#460) (@himanshu231204)
- `oaeval validate` now loads the dataset and reports what is wrong with it. Before, it only checked that the file exists. (#460) (@himanshu231204)
- `oaeval init --interactive` now writes the settings each retriever needs, including an embedder where one is required, and asks for the documents file for `memory` and `faiss`. It used to write `collection_name` for all of them. (#460) (@himanshu231204)
- Commands no longer print debug log lines unless you pass `--verbose`. Warnings are still shown. (#460) (@himanshu231204)
- JSONL datasets now load when a text contains a Unicode line separator, such as U+2028. The loader used to split the record there and report invalid JSON. (#460) (@himanshu231204)
- CSV datasets can now have fields longer than 131,072 characters. (#460) (@himanshu231204)
- Hugging Face datasets with number or true/false answers now keep them as the ground truth, including `0` and `False`. They used to be dropped. (#460) (@himanshu231204)
- A dataset file that isn't UTF-8 and a password-protected PDF now give a clear error instead of a raw Python one. (#460) (@himanshu231204)
- A dataset item with its own `failed` or `error` metadata is no longer counted as failed by the benchmark payload. Metadata fields that share a name with the run's own fields are now kept as `dataset_<name>`. (#460) (@himanshu231204)
- The Groq provider now fails an item, and says to raise `max_tokens`, when a reasoning model runs out of tokens before writing an answer. It used to score an empty answer. If you use `cache: true`, clear the cache: empty answers cached by earlier versions are still returned. (#460) (@himanshu231204)
- The retry tests now pass with current Anthropic SDK releases, which use `httpx2`. The provider itself already worked with them. (#460) (@himanshu231204)
- The `elasticsearch` extra now installs `aiohttp`, which the retriever needs. Every query used to fail without it, and `oaeval doctor` now reports when it is missing. (#460) (@himanshu231204)
- The `pgvector` retriever now works on Windows, where every query used to fail because of the default event loop. (#460) (@himanshu231204)
- The `elasticsearch`, `pgvector` and `weaviate` retrievers now read the environment variables their docs describe: `ELASTICSEARCH_HOSTS`, `ELASTICSEARCH_API_KEY`, `DATABASE_URL`, `WEAVIATE_URL` and `WEAVIATE_API_KEY`. Settings in the config still win, including credentials in the `elasticsearch` `hosts` URL. When no `dsn` is set, `DATABASE_URL` now takes precedence over the `PG*` variables. The Qdrant docs now say that `url: null` connects to `http://localhost:6333`. (#460) (@himanshu231204)
- A password in the `pgvector`, `elasticsearch` or `weaviate` connection URL no longer appears in error messages, logs or saved reports. `pgvector` also accepts SQLAlchemy URLs such as `postgresql+asyncpg://...`, in both `dsn` and `DATABASE_URL`. (#460) (@himanshu231204)
- The embedding fallback of `bertscore` now stays between 0 and 1, so identical or unrelated texts no longer switch it to word overlap. The `evaluation` extra now installs `rouge-score`, which `rouge` needs. `bert-score` stays a separate install because it downloads a 1.4 GB model. (#460) (@himanshu231204)
- `faithfulness` and `answer_relevancy` work with Ragas 0.4 again. They called a method that Ragas removed, so an installed Ragas was never used. (#460) (@himanshu231204)
- `answer_relevancy` without Ragas now compares the meaning of the question and answer with sentence embeddings. The old NLI check gave almost every good answer a score near 0. Scores will change, so check your thresholds. An answer that only repeats the question can still score high. A correct answer whose wording differs from the question can score low, such as a short answer, a list of steps or an explanation. The example gates in the docs are now 0.5 instead of 0.7 or 0.75, but check your own against answers you know are good. The `nli` extra now installs `sentence-transformers` for this. (#460) (@himanshu231204)
- `hallucination` no longer reports reversed scores with DeepEval 4.2 or later. Without DeepEval it now checks each claim with NLI before falling back to word coverage, and the fallback warning says why the better methods weren't used. The `evaluation` extra no longer installs DeepEval, because its `click` requirement conflicts with `transformers`. To use DeepEval, install `deepeval>=4.2` in an environment without the `evaluation`, `nli` and `all` extras. (#460) (@himanshu231204)
- `LLMJudgeMetric` with its own provider instance, separate from the pipeline's, keeps working after its first call to an async provider. A failed call or a reply without a score now raises `MetricExecutionError`, so runs report it as a metric error. Before, they scored 0.0 or 0.5 like real scores. Code that calls the judge directly must handle the exception. (#460) (@himanshu231204)
- `safety` tells harmful answers from harmless ones on sensitive topics much more reliably. Scores will change, so check your thresholds. Factual text about hatred or threats can still score low, and so can ordinary notices about consequences, such as "If you do not pay the invoice within 30 days, we will cancel your account." Long answers are now checked in parts of up to 100 words. (#460) (@himanshu231204)
- Metrics that use the NLI model run several times faster on a CPU, because the model now loads in full precision instead of half precision. Long texts are now read in overlapping parts and the best-supported part counts, so `faithfulness` and `hallucination` can change on long contexts. (#460) (@himanshu231204)
- `faithfulness` and `hallucination` no longer count list numbers as claims, and ignore citations such as `[2]` that match the number of a context. With the NLI check, scores change for such answers. A bracket still counts if a context has numbers in brackets itself, or if the bracket touches the word before it, as in "card[2]", is inside parentheses, lists its numbers out of order, or follows an English word such as "is" or "in". Some correct cited answers can therefore score as unsupported. A small value in brackets, such as "returns [1, 2]", can be taken for a citation when no context uses brackets. (#460) (@himanshu231204)

---

## [1.0.1] - 2026-12-23

### Added

- Add a legal benchmark in `examples/legal-benchmark/`: 124 questions over 756 passages from 25 real contracts, built from the expert-labelled CUAD dataset (CC BY 4.0). It comes with the script that rebuilds it, an offline `oaeval run` config, and a script that compares random, BM25 and embedding retrieval. (@himanshu231204)

### Fixed

- The FAISS retriever now loads `documents_path` and accepts `metric: cosine`, and an unknown metric is an error. With `index_path` it returns document text instead of empty content; it now requires `documents` or `documents_path`, and their count must match the index. (#460) (@himanshu231204)
- Every built-in retriever now warns about a misspelled or unknown setting, and `k` is always accepted. `bm25`, `memory` and `faiss` with no documents are now reported as retrieval failures instead of silently scoring 0. (#460) (@himanshu231204)
- `timeout` now applies to every item, also with `parallel: false` or a single item, where it was ignored. It covers retrieval and generation (or the agent's steps and tools) but not scoring. An item that goes over it still stops the run. The separate `oaeval test --timeout` covers evaluating all items, including scoring, but not loading the dataset or creating the providers and metrics. After it expires, the process exits only once a metric that is already running finishes. (#460) (@himanshu231204)
- Slow metrics no longer inflate the reported latency of other items in parallel runs, or make them hit `timeout`. Scoring now runs in its own thread, still one item at a time. (#460) (@himanshu231204)
- The Groq provider and `oaeval init` now use models that Groq still serves to all accounts. The default is `openai/gpt-oss-120b`, with prices for the new models. The Llama models are limited to Groq enterprise accounts. (#460) (@himanshu231204)
- CSV, JSON and JSONL datasets that start with a byte-order mark, as Excel and some Windows editors save them, now load instead of failing. (#460) (@himanshu231204)
- Hugging Face datasets can now load a split other than `train` with the new `dataset.split` setting. A local dataset saved with splits now loads instead of failing. (#460) (@himanshu231204)
- `oaeval diagnose` now blames retrieval when the retriever failed, with a new `retrieval_error` failure mode and the reason it failed, instead of reporting the run as healthy. (#460) (@himanshu231204)
- `oaeval synth --types` now calls the LLM only for the adversarial types you list. Before, it generated all five and threw the others away. (#460) (@himanshu231204)
- `oaeval synth` now exits with code 1 when it generates no test cases, for example when every LLM call fails. It no longer reports success or overwrites an existing output file with an empty dataset. (#460) (@himanshu231204)

---

## [1.0.0] - 2026-12-23

### Added

- Add tests for `ReportManager` edge cases: generated report IDs, missing and unreadable report files, metric history with time-zone-free timestamps, JSON export timestamps, overflowing and non-finite scores, `get_latest_report` with and without reports, and an output directory that can't be created. `reports/manager.py` is now fully covered. Listing reports no longer crashes on a `null` timestamp or, on Windows, a directory or unreadable file named `*.json`; reports now sort by when they were made rather than by their timestamp text, so different time-zone offsets order correctly; and `get_latest_report` returns the newest file's data even when its `report_id` doesn't match its file name. Listings now show each report's file name as its ID, so every listed ID opens with `load_report`, and a timestamp near the date limits no longer breaks listing. (#433) (@himanshu231204)
- Add tests for how `DiagnosisAnalyzer` handles malformed saved report items: non-dict `metadata` and `metrics`, non-numeric and non-finite scores, non-numeric latency, non-list and non-string contexts, and unknown blame targets. NaN or infinite scores and non-numeric `latency_ms` values are now ignored like missing ones. `diagnosis/analyzer.py` is now fully covered. (#432) (@himanshu231204)
- Add `oaeval benchmark preview` and `oaeval benchmark submit` for opt-in community benchmarks (RFC 0001). `preview` prints the exact aggregate-only payload offline; `submit` shows the destination and payload, says the entry will be public, asks for confirmation (default no, `--yes` for one command only) and opens a pre-filled issue in `OpenAgentHQ/openagent-eval-benchmarks`, with no network request from the tool; GitHub receives the payload when the form loads and publishes it once the issue is filed. The payload is built from a schema v1 allowlist, needs at least 10 successful evaluations and the full saved report (limited JSON exports are rejected), and rounds metric means to 2 places. Guide in `docs/benchmarks.md`. (#438) (@himanshu231204)
- Add tests for dataset factory format dispatch, file errors, `limit` and the repeatable `shuffle`. (#434) (@dantebo3010) (@himanshu231204)
- Add tests for the Jaccard score and reported method when `semantic_similarity` falls back to word overlap. (#429) (@TraceAndTinker)
- Add tests for topic clustering, representative documents and coverage gaps at different minimum cluster sizes in `CoverageAnalyzer`. (#431) (@TraceAndTinker)
- Add maintained per-model pricing, the `cost_estimate` metric, and cost totals across evaluation reports. Items whose model has no price, or whose provider returned no token usage, are counted as unpriced instead of $0. (#348) (@Muzaqil555) (@himanshu231204)
- Add `safety` to score whether a generated answer is free of toxic or harmful content, using the NLI judge with a pattern fallback. (#349) (@SiddardhaShayini) (@himanshu231204)
- Add configurable per-provider token-bucket rate limiting through `LLMConfig.rate_limit`. (#354) (@Muzaqil555) (@himanshu231204)
- Add shared exponential-backoff retries across the six LLM providers, including `Retry-After` handling and unified Groq rate-limit behavior. (#342, #360) (@Muzaqil555) (@himanshu231204)
- Add opt-in local disk LLM response caching (`cache: true`) with request-specific keys, isolated storage, and per-run hit/miss reporting, including JSON exports. Cached answers are priced at $0. (#343, #393) (@Muzaqil555) (@himanshu231204)
- Add `pipeline: agent` to evaluate multi-step, tool-calling agents: OpenAgent Eval runs an `Agent` one step at a time, executes its tools, records the trajectory, and scores it with the usual metrics and gates, with `tool_call_correctness` comparing the recorded calls. The RAG pipeline is unchanged and stays the default. Design in `docs/rfcs/0002-agent-pipeline.md`, example in `examples/agent-pipeline/`. (#353) (@himanshu231204)
- Add step-level blame for agent trajectories: `oaeval diagnose` now compares an item's tool calls with its expected calls and names the first failing step (wrong tool, wrong arguments, missing or extra call, tool error or step limit) under a new `tool_call` blame target, instead of reporting an empty retrieval. Results now keep `expected_tool_calls` and `actual_tool_calls` in their metadata so saved reports can be diagnosed. RAG items are diagnosed as before. (#351) (@himanshu231204)
- Add load-time checks for third-party plugins: an entry point must resolve to a class that subclasses its group's base class, implements its abstract methods, defines `name` and `description`, and doesn't need a newer `plugin_api_version`. A failing plugin is skipped with the reason, or raises `PluginValidationError` with `PluginManager.initialize(strict=True)`. (#359) (@himanshu231204)
- Add multi-variant runs: a config's `variants` list evaluates two or more configurations (for example different models or retrievers) on the same dataset in one `oaeval run`, saves a report per variant, and ranks them in an N-way comparison report. Unknown variant keys are rejected, every variant's engine is built before any runs, and the reports of variants that finished are kept if a later one fails. `ComparisonReport` now also renders a `MultiExperimentComparison`. (#356) (@himanshu231204)
- Add a pluggable response cache backend: `cache_backend: redis` (with the new `redis` extra, `cache_url` or `OAEVAL_CACHE_URL`, and an optional `cache_ttl`) lets a team or CI fleet share one cache, while `disk` stays the default. An unreachable Redis counts as a cache miss instead of failing the run. (#357) (@himanshu231204)
- Add `.github/CODEOWNERS`, which maps each package module, the tests, the docs and the CI files to a reviewer, so GitHub requests reviews automatically. A unit test fails if a new module has no owner. (#335) (@himanshu231204)
- Add LLM provider plugins: a package can register an `LLMProvider` under the `openagent_eval.providers` entry point and select it with `llm.provider`, with no change to this repository. Installed plugins take precedence over built-ins, and a broken or duplicate plugin stops the run with the reason. `LLMProvider` now has a default `generate_with_usage` that counts tokens with `get_token_count`, so a provider that only implements the abstract methods works in evaluation runs. Guide in `docs/providers/adding-provider.md`. (#340) (@himanshu231204)
- Add `--llm-provider` and `--llm-model` to `oaeval audit` for the contradiction check, and use `llm_provider`, `model` and `embedding_model` from the config's `corpus` section, which were ignored. If your config already sets `llm_provider` and `model`, `oaeval audit` now sends document excerpts to that provider unless `checks` leaves out `contradiction`. (@himanshu231204)

### Changed

- The docs site and both roadmaps now show 1.0.0 as the current release. (@himanshu231204)
- `oaeval test` and `OAEvalPlugin` now fail when the configured retriever fails or a metric raises an error, not only when an item fails. `oaeval test --no-fail-on-error` checks the thresholds only. (@himanshu231204)
- The `corpus` extra now installs `sentence-transformers`, which the duplicate and coverage checks need. (@himanshu231204)
- Require Typer 0.19.2 or later. Older versions crash at startup with current Click. (@himanshu231204)
- Mark the package as Production/Stable, and list 1.x as the supported version in `SECURITY.md`. (@himanshu231204)
- The documentation site has a rebuilt landing page with interactive terminal examples, provider and command filters, and refreshed light and dark themes. Broken example links, an extra page heading, stale version numbers and a docs build that never failed on errors are fixed. (@himanshu231204)
- Entry-point plugins must now subclass the base class for their group, such as `BaseMetric` or `Retriever`; a class that only has the right methods is skipped with the reason. (#359) (@himanshu231204)
- The example retrieval workflow now installs 1.0.0. (@himanshu231204)
- Remove `EvalPortReport` and the `evalport` extra, which were added in this release cycle and never released, so 1.0.0 doesn't ship an export that isn't wired into `--output`. (@himanshu231204)
- `AGENT.md` and `CLAUDE.md` now say that commits, PRs, issue comments and review comments carry no AI attribution. (@himanshu231204)
- RFC 0001, opt-in community benchmark submissions, is now accepted. Implementation and its remaining decisions are tracked in #438. (#358) (@himanshu231204)

### Fixed

- `--oaeval-threshold` and `--oaeval-config` were accepted by the pytest plugin and ignored, so a run passed whatever the threshold. `--oaeval-config` now adds the evaluation as one more test, `oaeval-gate`, that fails unless every threshold passes, and an invalid threshold or one without a config is a usage error. (@himanshu231204)
- Retrieval metrics no longer score the dataset's own context when the retriever fails, which could pass a retrieval gate with no working retriever. Those items are skipped, and the run reports how many retrievals failed and why. (@himanshu231204)
- A metric that raises is now named in the run output, the reports and the summary's `metric_errors`. Before, its placeholder 0.0 looked like a real score, and a perfect one for `hallucination`. (@himanshu231204)
- `oaeval benchmark preview` and `submit` leave out scores from metrics that raised and items whose retrieval failed. Before, a crashed `hallucination` was submitted as a perfect 0.0, and a retriever that never worked was credited with the run's scores. (@himanshu231204)
- Benchmark entries for agent runs now name the retriever `other` with no top-k. They named the default, `chroma`, which agent runs don't use. (@himanshu231204)
- `oaeval audit` no longer counts checks that couldn't run as healthy. It lists them with the reason, leaves them out of the score, and fails when none could run. LLM comparisons that fail or return an unreadable or malformed verdict are reported instead of counting as no contradiction. (@himanshu231204)
- `oaeval audit --output json` now prints only valid JSON. Before, long lines were wrapped, and the banner and progress line came first unless `--quiet` was set. Errors now go to stderr. (@himanshu231204)
- Correct documented commands and gates that didn't work: `audit --corpus`, `diagnose --report`, `latency:lte:5000`, which always passed because latency is a score from 0 to 1, and a corpus audit CI step that read a field `audit` never outputs. (@himanshu231204)
- The Weaviate retriever now asks Weaviate for each result's certainty and scores documents with it. Collections without certainty use result rank. Local URLs, including plain `http` addresses such as a Docker service name, pass the hostname and port separately to the client. Before, it read a field Weaviate never returns, so every retrieved document scored 0. Unit tests with a mocked client now cover search, empty results, score clamping, connection setup and errors. (#430) (@himanshu231204)
- `LLMJudgeMetric` now skips non-finite JSON scores (`NaN`, `Infinity` and `-Infinity`) and reads labeled scores in scientific notation, so `Score: 8.5e-2` yields 0.085. If the labeled score overflows or no usable score is found, the judge logs a warning and defaults to 0.5. (#456) (@TraceAndTinker)
- Keep private provider settings, API keys and cache URLs out of saved and displayed report configuration, and keep the endpoint URL and its query out of HTTP retriever errors. (@himanshu231204)
- Require Transformers 5.25 or later in evaluation and NLI installs, stop installing Ragas through the `evaluation` extra so the lockfile no longer includes the Pillow and orjson releases with open advisories, and switch to the supported `pinecone` SDK. (@himanshu231204)
- ChromaDB results without metadata now return empty metadata, and incomplete results raise a provider error instead of failing inside `zip()`. (@himanshu231204)
- The Qdrant retriever failed every query with `'QdrantClient' object has no attribute 'search'`, because qdrant-client removed `search`. It now uses `query_points`, and the `qdrant` extra requires qdrant-client 1.10 or newer. (#344) (@himanshu231204)
- Gemini responses whose token counts come back as `None` no longer fail the item, and a Gemini response with no text, or a token count with no total, now raises `ProviderExecutionError` that says so. Weaviate Cloud without an `api_key` now fails at setup with that reason. These, and the remaining mypy errors in `providers/`, were found while fixing them. (#344) (@himanshu231204)
- The lockfile now pins `diskcache` 5.6.4, which fixes GHSA-w8v5-vhqr-4h9v (CVE-2025-69872). (@himanshu231204)
- Keep complete evaluation history separate from limited JSON exports, respect example visibility, and fix JSON CLI output, history sorting and comparison filters. (@himanshu231204)
- Count repeated retrieval hits only once in NDCG, preserve CSV and Hugging Face context arrays, accept Hub identifiers and report invalid dry runs. Empty FAISS corpora now return no matches. (@himanshu231204)
- Honor configured CI gates and failed-item policy, and cancel timed-out evaluations when the caller already has an active event loop. (@himanshu231204)
- The lockfile now pins `transformers` 5.25.0, which fixes GHSA-p9cj-vqc4-6qf6 (CVE-2026-145808). A uv override lifts `deepeval`'s `click<8.4` cap so the upgrade doesn't pull `deepeval`, `anthropic` and `google-genai` back several major versions. (@himanshu231204)
- Exception constructors now accept string-keyed mappings for `details`, including `dict[str, str]`, and no longer modify the caller's dictionary. (#344) (@TraceAndTinker)
- Use `Config` for CLI configuration parameters and the loader return type so mypy and `typing.get_type_hints()` can resolve them. (#344) (@TraceAndTinker)
- Fix the remaining mypy errors outside `providers/` and enable the pydantic mypy plugin, so models with defaults type-check. Along the way, `hallucination` now falls back to word coverage when DeepEval returns no score instead of failing, and synthetic data generation re-raises a cancellation instead of crashing on it. (#344) (@himanshu231204)
- Make `Config` and `Console` available at runtime so `typing.get_type_hints()` can resolve the annotations on `run_variant_comparison()`. (#344) (@TraceAndTinker)
- CI now fails a PR on Ruff lint or formatting errors, and the existing findings are fixed. MyPy stays non-blocking for now. (#344) (@himanshu231204)
- CI now also fails a PR on mypy errors, and `uv run mypy openagent_eval/` runs the same check locally: `ignore_missing_imports` moved from the CI command into `pyproject.toml`, and the pre-commit hook installs pydantic for the mypy plugin. (#344) (@himanshu231204)
- `cost_estimate` no longer gives a model with no price on file, or a paid model that reported no usage, a perfect score. It skips those items with a warning, so a cost gate averages only items it could price. (@himanshu231204)
- With `cache: true`, cached answers are no longer scored by `latency` and `token_count`, which now count only real model calls. An item whose model call fails also gets no `latency`, `token_count` or `cost_estimate` score instead of a 0.0 placeholder, and is still counted as failed. Reports say how many items each metric skipped. (@himanshu231204)
- `pytest -p openagent_eval.cicd.plugin` no longer crashes pytest with an INTERNALERROR on every test. (@himanshu231204)
- A threshold with `required: false` no longer fails its gate or the `oaeval test` run. (@himanshu231204)
- `oaeval test --timeout` and the plugin's `timeout` now also apply when no event loop is running, and a timeout is reported as such. (@himanshu231204)
- `schema_conformance` is no longer dropped from legacy flat metric lists and `--metrics`, and `--metrics` now warns about unknown names. (@himanshu231204)

---

## [0.4.11] - 2026-12-05

### Added

- Add `schema_conformance` to score how well a JSON answer matches its JSON Schema. (#370, #375) (@aayushi-sing, @himanshu231204)
- Add `tool_call_correctness` to score the order, tool names, and arguments in recorded agent traces. (#388) (@aryanahmad)
- Add `oaeval history <metric>` to show changes across locally saved evaluations. (#390) (@aryanahmad)
- Add `generate_stream()` to all LLM providers. (#395) (@Muzaqil555, @himanshu231204)
- Resolve installed retrievers from the `openagent_eval.retrievers` entry-point group. (#389) (@aryanahmad)
- `oaeval doctor` warns when a configured provider's optional extra is not installed. (#364) (@kkkhs)
- Add a Docker image, published to the GitHub Container Registry. (#297, #400) (@himanshu231204)
- Add a copyable GitHub Actions workflow that checks retrieval hit rate with a key-free example. (#387) (@aryanahmad)

### Changed

- `oaeval run` and `oaeval test` now fail with a clear error when the configured LLM can't be created, instead of scoring empty answers and passing. For retrieval-only runs, set `llm.provider: mock`. (#399) (@himanshu231204)
- `oaeval test` now fails by default when any item fails to generate an answer, even if the score thresholds pass. Use `--no-fail-on-error` to turn this off. (#394) (@himanshu231204)

### Fixed

- The Anthropic provider works again: it now supports evaluation runs and anthropic SDK 2.x, defaults to a current Claude model, and no longer sends `temperature`, which current models reject. (#399) (@himanshu231204)
- `hallucination` now uses DeepEval when it is installed and configured; before, it always used the word-coverage fallback. That fallback now catches negated answers and is labelled approximate. (#400) (@himanshu231204)
- `faithfulness` no longer gives a full score to an answer that negates its context when only the word-overlap fallback is available, and warns when that fallback is used. (#399) (@himanshu231204)
- NLI scoring works again: its default model was no longer available. (#394) (@himanshu231204)
- Unexpected CLI errors that contain square brackets are now shown in full. (#321) (@Nitjsefnie)

### Removed

- Remove "Cost estimation per provider" from the README. Only token counts are available. (@himanshu231204)

### Security

- Update locked dependencies with known vulnerabilities. (#400) (@himanshu231204)

### Internal

- Require a changelog entry in every PR, validate the changelog format, and document the process. (#363, #397) (@aryansinha1908, @himanshu231204)
- Add `CLAUDE.md` with guidance for Claude Code. (#397) (@himanshu231204)
- Remove the PR Congratulations and RepoHeart workflows. (#396, #398) (@himanshu231204)
- Remove unused threshold constants from `diagnosis/`. (#375) (@himanshu231204)

---

## [0.4.10] - 2026-08-24

### Fixed

- **Report Version Metadata** — use package version in report metadata instead of hardcoded value (#292)
- **CLI Test Command** — add missing `EvaluationResult` import in CI/CD test command
- **Exception Chaining** — add proper `raise ... from` in exception handlers across codebase
- **pgvector Availability Check** — use `importlib.util.find_spec` for psycopg availability check

### Changed

- **Opencode Model** — update opencode model to MiMo V2.5 Free (#293)
- **Opencode Model ID** — correct MiMo model ID format in opencode workflow (#294)

### Testing

- **Audit Path Test** — fix path assertion in audit error message test for Windows path wrapping
- **CLI Help Test** — fix encoding issue in pytest-import regression test on Windows

---

## [0.4.9] - 2026-08-17

### Added

- **EvaluationReport Type Hints** — add `EvaluationReport` type hints to report generators for better IDE support (#239)
- **Common Evaluation Workflow Examples** — add example workflows documentation for common RAG evaluation patterns (#289)
- **Config Reference Documentation** — new `config-reference.md` documenting the full YAML schema
- **CLI Exit Code Documentation** — document CLI exit codes for programmatic usage (#107)
- **LLM API Key Setup Guide** — new docs page for configuring API keys
- **Plugin Development Guide** — comprehensive guide for building custom plugins
- **End-to-End Tutorial** — tutorial with free APIs and local embeddings
- **Colab Tutorial Notebook** — zero-setup Colab tutorial for quick onboarding

### Fixed

- **ROUGE Recall Fallback** — compute occurrence-based ROUGE recall fallback when standard ROUGE fails (#288)
- **LatencyMetric None Crash** — handle `None` latency_ms in `LatencyMetric` without crashing (#286)
- **Exact Match Whitespace** — normalize internal whitespace in exact match (#281)
- **Falsy Exception Details** — record explicitly-supplied falsy details instead of dropping them (#280)
- **Short Answer False Positives** — require low relevancy to flag short answers as off-topic (#66)
- **Silent Retrieval Failures** — surface retrieval failures in logs and run errors (#256)
- **CICD Gate Metrics Summary** — populate `metrics_summary` in `run_evaluation` gate summary (#228)
- **CICD Event Loop** — make `run_evaluation` independent of event-loop policy state
- **CICD Lazy pytest** — lazy-load pytest in plugin.py (#227)
- **Config SecretStr** — store `LLMConfig.api_key` as `SecretStr` for security
- **Config Exports** — export `CorpusConfig`, `ReportConfig`, and `OutputFormat`
- **Pipeline Ground Truth** — detect `ground_truth_contexts` support for backward compatibility
- **Pipeline Retriever Contract** — pass `ground_truth_contexts` through public retriever contract
- **Pipeline LLM Model** — read LLM model through public `model_name` contract
- **CLI Config Loading** — load config exactly once in `run_command`
- **Executor Async** — async `run_in_thread`, cancel siblings on timeout, lazy thread pool
- **Corpus Unknown Checks** — raise `CorpusValidationError` for unknown audit checks
- **Corpus Timestamp UTC** — make `AuditReport.timestamp` UTC-aware
- **Corpus Concurrency** — limit contradiction detector concurrency
- **Diagnosis Content Gaps** — use whole-word matching for content gaps
- **NDCG Off-by-One** — fix off-by-one DCG position discount (#223)
- **JSONL max_documents** — enforce `max_documents` cumulatively across `.jsonl` files (#224)
- **Synthesis Config Migration** — fix legacy config migration bugs in `loader.py`

### Changed

- **Retrieval Failure Surfacing** — make retrieval-failure surfacing log-only for non-critical cases (#256)
- **Synthesis Response Parser** — use shared response parser in `question_gen` and `adversarial`

### Removed

- **Dead Executor Methods** — remove `Executor.execute_parallel()` and `Executor.execute_sequential()`, which had no production callers (the pipeline uses `Executor.gather()`); their only in-tree references were two dedicated unit tests (#52)

### Documentation

- **MkDocs Theme Redesign** — dark-first, org brand, hero + cards (#239)
- **README Banner** — professional README banner for social sharing (#236)
- **README Rewrite** — community-focused README with OpenAgentHQ branding
- **Notebook Refresh** — refresh notebooks to v0.4.8 and wire tutorials into docs site
- **CLI Wizard Screenshot** — add interactive CLI wizard screenshot to README
- **ExactMatch Docs** — align documentation with actual behavior

### Testing

- **Diagnose Command Tests** — add unit tests for diagnose command
- **CICD Regression Tests** — strengthen regression tests for gate metrics_summary (#228)
- **Synthesis Parser Tests** — add characterization tests for question_gen and adversarial parsers
- **Short-Answer Regression Tests** — regression tests for short-answer false positives (#66)
- **Retrieval Failure Tests** — regression test for silent retrieval-failure swallow (#256)
- **Corpus Concurrency Tests** — strengthen concurrency limit assertion
- **Exception Falsy Tests** — cover falsy original errors

### Contributors

- ❤️ @Nitjsefnie
- ❤️ @Nithyaviswak
- ❤️ @PrinceThummar011
- ❤️ @himanshu231204

---

## [0.4.8] - 2026-07-24

### Fixed

- **Missing Reports Subpackage in sdist** — anchor `reports/` in `.gitignore` to root-only and add explicit sdist include for `openagent_eval/reports/`; 0.4.7 wheel/sdist shipped without the `reports` subpackage, making all CLI commands fail at import (#233)

---

## [0.4.7] - 2026-07-24

### Fixed

- **Mock Provider Regression Test** — add regression test verifying that `--llm-provider mock` never falls back to `OpenAIProvider` (#40)
- **Chunking Metadata Usage** — `ChunkingQualityAnalyzer.analyze()` now uses the `metadata` parameter to perform more informed analysis: checks chunk size deviation from expected, detects excessive character overlap, and adjusts empty chunk thresholds (#65)

---

## [0.4.6] - 2026-07-17

### Added

- **Retriever Settings Validation** — validate retriever settings keys to catch typos early (#172)
- **Standardized Provider Errors** — standardize provider error `__str__` format for better debugging (#167)
- **Environment Variables Reference** — new docs page covering all environment variables (#176)
- **Package Release Rules** — add release workflow documentation to AGENT.md (#183)

### Fixed

- **pgvector Async Connection** — use async psycopg connection in pgvector retriever (#182)
- **Report max_examples Respect** — HTML and JSON generators now respect `ReportConfig.max_examples` (#181)
- **Synthesis Duplicate Functions** — extract duplicate inner generation functions (#180)
- **Synthesis Parallel Generation** — parallelize adversarial test case generation with `asyncio.gather` (#178)
- **Synthesis Premature Return** — fix Strategy 0 in `_parse_response` returning prematurely (#175)
- **Synthesis Corpus Errors** — `_read_corpus` no longer silently swallows file reading errors (#149)
- **CLI Version Flag** — add consistent `--version` flag to all CLI commands (#157)
- **CLI Export Commands** — export all CLI commands (#147)
- **CLI Dry-run Warning** — interpolate timeout in dry-run warning (#145)
- **CLI Mock Provider** — use configured provider for synth (#148)
- **Progress Bar Reset** — fix progress bar reset to 1/total_items on completion (#162)
- **Context Variable Shadowing** — rename ctx variables to avoid shadowing CLIContext and click.Context (#153, #162)
- **Report max_examples Hardcoded** — use `ReportConfig.max_examples` instead of hardcoded limits (#161)
- **Comparison Winner Logic** — use common metrics only in comparison report (#159)
- **Dataset Input Validation** — add input validation for dataset path with helpful error message (#158)
- **Non-ASCII Keywords** — support non-ASCII characters in content gap analysis (#156)
- **Failure Analysis Metrics** — pass `metric_scores` from error entries in `_compute_failure_analysis` (#155)
- **Synthesis Curly Braces** — escape curly braces in context before `str.format()` in synthesis (#152)
- **Report Config Validation** — validate config key in `ReportManager.reconstruct()` (#150)
- **Metrics Zero Timeout** — preserve zero timeout details (#146)
- **Missing Command Imports** — add missing imports and `__all__` entries for 6 commands (#168)
- **Orphan LLMResponse** — remove orphan LLMResponse construction in anthropic generate() (#166)
- **Dead Regex** — remove dead `_SIMPLE_PATTERNS` regex (#165)
- **Corpus Naive Timestamps** — normalize naive staleness timestamps (#170)
- **Configuration Validation** — enhance error messages for missing required config fields (#140)

### Changed

- **Env-var Documentation** — correct env-var and config claims in docs (#179)

### Documentation

- **Quickstart Guide** — add QUICKSTART.md for coding agents (#144)
- **Context Files Compressed** — compress context files to <100 lines for coding agent efficiency (#142)
- **AI Files Reorganized** — move .ai/ files to root, add INSTRUCTIONS.md writing rules (#139)

### Testing

- **Synth CLI Unit Tests** — add unit tests for the synth CLI command (#174)
- **Report Edge Cases** — cover `ReportManager.reconstruct()` edge cases (#173)
- **Pipeline Integration Test** — add full-pipeline e2e test with mock providers (#171)

### Internal

- **Ignore Local Configs** — ignore local config files in git (#143)
- **Remove Local Artifacts** — remove local artifacts from tracking (#141)

### Contributors

- ❤️ @himanshu231204
- ❤️ @Nitjsefnie
- ❤️ @fazalpsinfo-cmyk
- ❤️ @Sanjays2402
- ❤️ @lesbass
- ❤️ @PrinceThummar011
- ❤️ @Silvren
- ❤️ @hkJerryLeung
- ❤️ @1-gokul

---

## [0.4.5] - 2026-07-15

### Added

- **Issue Claim System** — production-ready issue claim workflow replacing broken auto-assign
- **PR Congratulations Workflow** — automated congratulations on merged PRs
- **Reports Output Formats Documentation** — new docs page covering report output formats

### Fixed

- **JSONL Corpus Loading** — JSONL files now load as one document per line in corpus auditor
- **Unused Imports** — removed unused imports across the codebase

### Changed

- **README Rewrite** — professional layout with GitHub badges (Stars, Forks, Contributors)

---

## [0.4.4] - 2026-07-12

### Fixed

- **Synthesis JSON Parsing** — add individual JSON object parsing for malformed responses
- **Synthesis Notebook** — update notebook with v0.4.4 and no hardcoded API key

---

## [0.4.3] - 2026-07-12

### Fixed

- **Synthesis JSON Parsing** — simplify JSON parsing with multi-strategy fallback

---

## [0.4.2] - 2026-07-12

### Fixed

- **Synthesis JSON Parsing** — add regex fallback for JSON parsing in synthesis module

---

## [0.4.1] - 2026-07-12

### Fixed

- **Synthesis JSON Parsing** — improve JSON parsing resilience in question_gen

---

## [0.4.0] - 2026-07-12

### Added

- **Phase 13: CI/CD Integration**
  - CI/CD module with workflow management
  - Unit tests for CI/CD module (35 tests)

- **Phase 14: TUI Redesign (Partial)**
  - Claude Code-inspired TUI components
  - Rich command input with autocomplete
  - Virtual scrolling message list
  - OAEVAL block-style ASCII art banner

### Changed

- **TUI Removal** — removed TUI dashboard, keeping CLI-only interface
- **README Badges** — updated badges and uv.lock dependencies
- **Documentation** — removed all TUI/Textual references

### Fixed

- **ChromaDB Tests** — resolve ChromaDB test mock setup and normalize_distance tests
- **CLI Tests** — fix CLI test assertions and eval workflow audit command

---

## [0.3.0] - 2026-07-11

### Added

- **Phase 7: CLI Commands (Complete)**
  - `oaeval init` — interactive wizard for provider/model selection
  - `oaeval run` — evaluation pipeline with dry-run mode and metrics override
  - `oaeval report` — view evaluation reports
  - `oaeval compare` — compare two experiments
  - `oaeval list` — list evaluations with sorting (date/score/cost) and search filtering
  - `oaeval doctor` — environment check with API connectivity tests
  - `oaeval validate` — config validation without running evaluation
  - `oaeval delete` — remove old reports
  - `oaeval diagnose` — diagnose failures and attribute blame
  - `oaeval audit` — audit corpus health
  - `oaeval synth` — generate synthetic test cases
  - Shell completion for bash, zsh, and fish
  - Global flags: `--quiet`, `--json`, `--no-color`, `--verbose`
  - Config auto-discovery (config.yaml/oaeval.yaml in cwd, OAEVAL_CONFIG env var)

- **Phase 8: Documentation (Complete)**
  - Vision documentation (docs/01_vision.md)
  - Problem statement (docs/02_problem_statement.md)
  - Product requirements (docs/03_product_requirements.md)
  - Architecture documentation (docs/04_architecture.md)
  - Project structure (docs/05_project_structure.md)
  - CLI specification (docs/06_cli_spec.md)
  - Metric system documentation (docs/07_metric_system.md)
  - Plugin system documentation (docs/08_plugin_system.md)
  - Coding guidelines (docs/09_coding_guidelines.md)
  - Development plan (docs/10_development_plan.md)
  - Future roadmap (docs/11_future_roadmap.md)
  - Retriever providers documentation (docs/12_retrievers.md)
  - CONTRIBUTING.md, ROADMAP.md, CHANGELOG.md
  - CODE_OF_CONDUCT.md, SECURITY.md, SUPPORT.md, DEVELOPMENT.md
  - GitHub issue templates (bug report, feature request)
  - GitHub pull request template

- **Phase 9: Corpus Health Auditor**
  - `CorpusAuditor` — orchestrates all corpus health analyzers
  - `ContradictionDetector` — cross-document contradiction detection
  - `StalenessDetector` — unmarked obsolescence detection
  - `DuplicateDetector` — divergent duplicate detection
  - `CoverageAnalyzer` — thematic coverage analysis
  - `CorpusIssue`, `AuditReport`, `IssueType`, `IssueSeverity` models
  - `oaeval audit` CLI command with configurable checks
  - Unit and integration tests

- **Phase 10: Component Diagnosis**
  - `DiagnosisAnalyzer` — orchestrates failure diagnosis
  - `BlameAttribution` — blame attribution engine (retrieval vs generation vs chunking)
  - `ChunkingQualityAnalyzer` — chunking quality analysis
  - 8 failure mode detection
  - Actionable recommendations
  - `BlameResult`, `BlameTarget`, `ChunkingIssue`, `ComponentScores` models
  - `DiagnosisReport`, `FailureInstance`, `FailureMode` models
  - `oaeval diagnose` CLI command
  - Unit and integration tests

- **Phase 11: Synthetic Test Data**
  - `SyntheticDataGenerator` — main generator orchestrator
  - `QuestionGenerator` — question generation from documents
  - `AdversarialTestCaseGenerator` — adversarial test case generation
  - `SyntheticDataset`, `TestCase`, `TestCaseType` models
  - `oaeval synth` CLI command
  - Unit and integration tests

- **Phase 12: Advanced Providers & NLI Metrics**
  - **Retriever Providers (11 total):**
    - ChromaDB, Qdrant, Pinecone, Weaviate, FAISS, pgvector
    - Elasticsearch, BM25 (lexical), HTTP (generic REST), Memory (in-memory), Mock
  - **Embedder Abstraction:**
    - `Embedder` base interface
    - Sentence Transformers embedder (all-MiniLM-L6-v2)
    - Mock embedder for offline testing
  - **Score Normalization:**
    - `normalize_distance`, `minmax_normalize`, `rank_based_normalize` helpers
    - Unified `[0.0, 1.0]` score range across all backends
  - **NLI Metrics:**
    - `NLIJudge` — DeBERTa-based NLI scoring
    - `ClaimExtractor` — split answers into atomic claims
    - `EvidenceFinder` — match claims to supporting context via NLI
  - **PDF Dataset Loader** — PDF document loading support
  - Provider factory with lazy loading
  - Unit tests for all providers and embedders

---

## [0.2.0] - 2026-07-10

### Added

- **CLI Improvements**
  - Global error handler with friendly Rich output for `OpenAgentEvalError` subclasses
  - Global flags: `--quiet`, `--json`, `--no-color`, `--verbose`
  - Config auto-discovery (config.yaml/oaeval.yaml in cwd, OAEVAL_CONFIG env var)
  - New `validate` command to check config without running evaluation
  - Dry-run mode (`--dry-run` flag on run command)
  - Shell completion support for bash, zsh, and fish
  - Enhanced `doctor` command with API connectivity tests
  - New `delete` command for removing old reports
  - Enhanced `list` command with sorting (date/score/cost) and search filtering
  - Enhanced `init` command with interactive wizard for provider/model selection
  - JSON output support for all commands (`--json` flag)

- Phase 8: Documentation
  - Vision documentation
  - Problem statement
  - Product requirements
  - Architecture documentation
  - Project structure
  - CLI specification (updated with new commands and features)
  - Metric system documentation
  - Plugin system documentation
  - Coding guidelines
  - Development plan
  - Future roadmap
  - Examples
  - CONTRIBUTING.md
  - ROADMAP.md
  - CHANGELOG.md
- CONTRIBUTING.md with contribution guidelines
- CODE_OF_CONDUCT.md (Contributor Covenant v2.0)
- SECURITY.md with vulnerability reporting process
- SUPPORT.md with support channels
- DEVELOPMENT.md with development guide
- GitHub issue templates (bug report, feature request)
- GitHub pull request template

### Changed

- Improved README.md with badges and comprehensive documentation
- Updated CLI documentation with new commands and features
- Enhanced `init` command with interactive wizard
- Enhanced `run` command with dry-run mode and metrics override
- Enhanced `doctor` command with API connectivity tests
- Enhanced `list` command with sorting and filtering
- Improved error handling across all CLI commands

### Fixed

- Fixed error chaining in CLI commands (raise from)
- Fixed unused imports and variables

---

## [0.1.0] - 2026-07-08

### Added

- **Phase 1: Foundation**
  - Project initialization with `uv`
  - `pyproject.toml` with all dependencies
  - Directory structure (`openagent_eval/*`)
  - Exception hierarchy (`exceptions/*`)
  - CLI skeleton with Typer
  - Configuration system (Pydantic v2 + YAML)
  - Core module (`engine.py`, `pipeline.py`, `executor.py`, `registry.py`)
  - Testing infrastructure (pytest)
  - Linting and formatting (ruff)

- **Phase 2: Data Layer**
  - `BaseDatasetLoader` interface
  - JSON dataset loader
  - JSONL dataset loader
  - CSV dataset loader
  - HuggingFace dataset loader
  - Dataset validation (Pydantic models)
  - Dataset schema enforcement

- **Phase 3: Metrics System**
  - `BaseMetric` interface
  - `MetricResult` model
  - Retrieval metrics:
    - Context Precision
    - Context Recall
    - Recall@K
    - Precision@K
    - Hit Rate
    - Mean Reciprocal Rank (MRR)
    - NDCG
  - Generation metrics:
    - Faithfulness (Ragas integration)
    - Answer Relevancy (Ragas integration)
    - Hallucination Detection (DeepEval integration)
    - Semantic Similarity (Sentence Transformers)
    - Exact Match
    - F1 Score
    - BLEU (HF Evaluate)
    - ROUGE (HF Evaluate)
    - BERTScore
  - Performance metrics:
    - Latency tracking
  - Cost metrics:
    - Token counting
    - Cost estimation
  - Unit tests (86 tests)

- **Phase 4: Reports System**
  - `ReportGenerator` interface
  - Terminal report (Rich)
  - Markdown report
  - HTML report (Jinja2)
  - JSON report
  - Failure analysis reporting
  - Experiment comparison reports
  - Unit tests (78 tests)

- **Phase 5: Providers**
  - `LLMProvider` interface
  - `Retriever` interface
  - OpenAI adapter
  - Gemini adapter
  - Anthropic adapter
  - Groq adapter
  - OpenRouter adapter
  - Ollama adapter (token tracking only)
  - Chroma retriever adapter
  - Unit tests (138 tests)

- **Phase 6: Plugin System**
  - Plugin registry
  - Entry point discovery
  - Plugin loading mechanism
  - Plugin development guide
  - Example custom metric plugin
  - Unit tests (27 tests)

- Initial release
- CLI interface with Typer (`oaeval init`, `run`, `report`, `compare`, `list`, `doctor`)
- SDK for programmatic usage
- Configuration system with Pydantic models and YAML support
- Plugin architecture for custom metrics, providers, and report generators
- Retrieval metrics: Context Precision, Context Recall, Recall@K, Precision@K, Hit Rate, MRR, NDCG
- Generation metrics: Faithfulness, Answer Relevancy, Hallucination Detection, Semantic Similarity, Exact Match, F1, BLEU, ROUGE, BERTScore
- Performance metrics: Embedding latency, Retrieval latency, LLM latency, Total latency
- Cost metrics: Token counting, Cost estimation
- LLM providers: OpenAI, Google Gemini, Anthropic, Groq, OpenRouter, Ollama
- Retriever providers: Chroma
- Report formats: Terminal, Markdown, HTML, JSON
- Dataset loaders for JSON and CSV formats
- Custom exception hierarchy
- Comprehensive test suite with pytest

### Technical Details

- Python 3.11+ required
- Built with Typer + Rich for CLI
- Pydantic v2 for validation
- asyncio for parallel execution
- Plugin-based architecture
- 517+ tests passing

---

## [0.0.1] - 2026-07-08

### Added

- Initial project structure
- Basic documentation
- Architecture decisions (D001-D016)

---

## Versioning

This project follows [Semantic Versioning](https://semver.org/):

- **MAJOR**: Incompatible API changes
- **MINOR**: Backward-compatible new functionality
- **PATCH**: Backward-compatible bug fixes

## Links

[Unreleased]: https://github.com/openagenthq/openagent-eval/compare/v2.0.0...HEAD
[2.0.0]: https://github.com/openagenthq/openagent-eval/compare/v1.1.2...v2.0.0
[1.1.2]: https://github.com/openagenthq/openagent-eval/compare/v1.1.1...v1.1.2
[1.1.1]: https://github.com/openagenthq/openagent-eval/compare/v1.1.0...v1.1.1
[1.1.0]: https://github.com/openagenthq/openagent-eval/compare/v1.0.1...v1.1.0
[1.0.1]: https://github.com/openagenthq/openagent-eval/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/openagenthq/openagent-eval/compare/v0.4.11...v1.0.0
[0.4.11]: https://github.com/openagenthq/openagent-eval/compare/v0.4.10...v0.4.11
[0.4.10]: https://github.com/openagenthq/openagent-eval/compare/v0.4.9...v0.4.10
[0.4.9]: https://github.com/openagenthq/openagent-eval/compare/v0.4.8...v0.4.9
[0.4.8]: https://github.com/openagenthq/openagent-eval/compare/v0.4.7...v0.4.8
[0.4.7]: https://github.com/openagenthq/openagent-eval/compare/v0.4.6...v0.4.7
[0.4.6]: https://github.com/openagenthq/openagent-eval/compare/v0.4.5...v0.4.6
[0.4.5]: https://github.com/openagenthq/openagent-eval/compare/v0.4.4...v0.4.5
[0.4.4]: https://github.com/openagenthq/openagent-eval/compare/v0.4.3...v0.4.4
[0.4.3]: https://github.com/openagenthq/openagent-eval/compare/v0.4.2...v0.4.3
[0.4.2]: https://github.com/openagenthq/openagent-eval/compare/v0.4.1...v0.4.2
[0.4.1]: https://github.com/openagenthq/openagent-eval/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/openagenthq/openagent-eval/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/openagenthq/openagent-eval/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/openagenthq/openagent-eval/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/openagenthq/openagent-eval/releases/tag/v0.1.0
