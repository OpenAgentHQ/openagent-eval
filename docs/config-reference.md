# Configuration Reference

This page documents the complete YAML configuration schema for OpenAgent Eval (`config.yaml`). OpenAgent Eval uses configuration files to define datasets, LLM providers, retrievers, evaluation metrics, report formatting, corpus audits, and global runtime parameters.

All configuration files are strictly validated using [Pydantic](https://docs.pydantic.dev/). If any required fields are missing, or if field values violate specified type constraints (such as invalid enum choices or out-of-range numerical values), a `ValidationError` will be raised at loading time.

## Quick Start Example

Below is a complete, annotated `config.yaml` example demonstrating all available top-level sections and common settings:

```yaml
# Dataset configuration
dataset:
  path: data/sample_qa.json
  format: json
  limit: 100
  shuffle: false

# LLM provider configuration
llm:
  provider: openai
  model: gpt-4o
  temperature: 0.0
  max_tokens: 1000

# Retriever configuration
retriever:
  provider: memory
  settings:
    documents_path: data/corpus.json
    k: 3
  embedder:
    provider: sentence_transformers
    model: all-MiniLM-L6-v2
    settings:
      device: cpu

# Metric evaluation configuration
metrics:
  retrieval:
    - context_precision
    - context_recall
    - mrr
  generation:
    - faithfulness
    - answer_relevancy
  performance:
    - latency
  cost:
    - token_count

# Report export configuration
report:
  output: terminal
  output_dir: ./reports
  include_examples: true
  max_examples: 10

# Optional corpus quality audit configuration
corpus:
  path: ./knowledge_base/
  checks:
    - contradiction
    - staleness
    - duplicate
    - coverage
  llm_provider: openai
  model: gpt-4o-mini
  max_documents: 1000
  similarity_threshold: 0.92
  staleness_days: 365
  embedding_model: all-MiniLM-L6-v2

# Global runtime options
verbose: false
parallel: true
max_workers: 4
timeout: 300.0
```

---

## `dataset`

The `dataset` section configures the input dataset used for evaluation. Datasets contain evaluation samples consisting of questions, answers, ground truth answers, and context documents.

| Field | Type | Default | Required | Description |
| --- | --- | --- | --- | --- |
| `path` | `str` | *None* | Yes | Path to the dataset file. |
| `format` | `str \| None` | `None` | No | Dataset format (`json`, `jsonl`, `csv`, `hf`). Auto-detected if omitted. |
| `limit` | `int \| None` | `None` | No | Maximum number of items to load (`>= 1`). |
| `shuffle` | `bool` | `false` | No | Whether to shuffle dataset items prior to evaluation. |
| `split` | `str \| None` | `None` | No | Hugging Face split to load (default: train). Only for `format: hf`. |

### Example

```yaml
dataset:
  path: data/sample_qa.json
  format: json
  limit: 50
  shuffle: true
```

A Hugging Face dataset can be a Hub name or a directory written by `save_to_disk`. Use `split` to choose which split to load:

```yaml
dataset:
  path: org/dataset-name
  format: hf
  split: test
```

A dataset saved without splits loads only when `split` is not set.

---

## `llm`

The `llm` section specifies the Large Language Model provider and configuration used for candidate generation and LLM-as-a-Judge metric evaluations.

| Field | Type | Default | Required | Description |
| --- | --- | --- | --- | --- |
| `provider` | `str` | *None* | Yes | Built-in providers are `openai`, `gemini`, `anthropic`, [`bedrock`](providers/llm/bedrock.md), `groq`, `openrouter`, `ollama` and `mock`. |
| `model` | `str` | *None* | Yes | Model identifier (e.g., `gpt-4o`, `gemini-2.5-flash-lite`, `claude-sonnet-5-5`). For Bedrock, use the full model or inference profile ID. |
| `api_key` | `SecretStr` \| `None` | `None` | No | For key-based providers, supply at least 10 characters or set the provider's environment variable. Bedrock uses AWS credentials and rejects an explicit key. |
| `temperature` | `float` \| `null` | `null` for Bedrock, otherwise `0.0` | No | Omit this field or use `null` for the Bedrock model default. Models that support temperature accept `0.0` to `1.0`. Other providers take a number from `0.0` to `2.0`. |
| `max_tokens` | `int \| None` | `None` | No | Maximum number of tokens to generate (`>= 1`). |

### Example

```yaml
llm:
  provider: openai
  model: gpt-4o
  temperature: 0.0
  max_tokens: 500
```

---

## `retriever`

The `retriever` section configures the document retrieval component. It supports server-side vector search backends as well as local in-memory vector indexing.

| Field | Type | Default | Required | Description |
| --- | --- | --- | --- | --- |
| `provider` | `str` | `"chroma"` | Yes | Retriever provider name (e.g., `chroma`, `memory`, `qdrant`, `pinecone`, `weaviate`, `faiss`, `pgvector`, `elasticsearch`, `opensearch`, `lancedb`, `bm25`, `http`, `mock`). |
| `settings` | `dict[str, Any]` | `{}` | No | Dictionary of provider-specific configuration settings. |
| `embedder` | `EmbedderConfig \| None` | `None` | No | Local embedder configuration for retrievers requiring client-side embeddings. Ignored by server-side backends. |

### `retriever.embedder`

Sub-configuration for local embedding generation used by retrievers such as `memory`, `faiss`, `qdrant`, `pinecone`, `pgvector`, and `lancedb`.

| Field | Type | Default | Required | Description |
| --- | --- | --- | --- | --- |
| `provider` | `str` | *None* | Yes | Embedder provider identifier (e.g., `sentence_transformers`, `mock`). |
| `model` | `str` | `"all-MiniLM-L6-v2"` | No | Embedding model identifier. |
| `settings` | `dict[str, Any]` | `{}` | No | Provider-specific embedder settings (e.g., `device: "cpu"` or `device: "cuda"`). |

### Example

```yaml
retriever:
  provider: memory
  settings:
    documents_path: data/corpus.json
    k: 3
  embedder:
    provider: sentence_transformers
    model: all-MiniLM-L6-v2
    settings:
      device: cpu
```

---

## `metrics`

The `metrics` section selects retrieval, generation, performance, cost, and agent metrics. Metric names must correspond to registered keys in `openagent_eval.metrics.METRIC_REGISTRY`.

The defaults below apply only when `metrics` is omitted or is an empty mapping (`metrics: {}`). Once any group is explicitly named, omitted groups are disabled. Unknown group names are rejected. Use `[]` to disable an explicitly named group, but `oaeval validate` and `oaeval test` require at least one configured metric across all groups. If no metrics are selected after applying `--metrics`, `oaeval run` warns before execution and continues without scoring.

| Field | Type | Default | Required | Description |
| --- | --- | --- | --- | --- |
| `retrieval` | `list[str]` | `["context_precision", "context_recall", "mrr"]` | No | Retrieval accuracy metrics to compute. |
| `generation` | `list[str]` | `["faithfulness", "answer_relevancy"]` | No | Generation quality metrics to compute. |
| `performance` | `list[str]` | `["latency"]` | No | Latency and speed performance metrics to track. |
| `cost` | `list[str]` | `["token_count"]` | No | Token usage and financial cost metrics to track. |
| `agent` | `list[str]` | `[]` | No | Metrics for recorded tool calls, such as `tool_call_correctness`. |

### Example

```yaml
metrics:
  retrieval:
    - context_precision
    - context_recall
    - mrr
  generation:
    - faithfulness
    - answer_relevancy
  performance:
    - latency
  cost:
    - token_count
```

---

### Scoring recorded tool calls

Enable `agent: [tool_call_correctness]` under `metrics`. Each labeled dataset
row supplies two ordered lists, `expected_tool_calls` and `actual_tool_calls`.
Each call has a case-sensitive `name` and an `arguments` JSON object, which
defaults to `{}`. Record the actual calls in your application before evaluation.

The metric compares calls at the same position. A wrong tool, a missing step,
or an extra step earns zero. A matching name earns half credit. The other half
is the fraction of argument keys across both calls whose JSON values match.
Object key order is immaterial and array order matters. Identically named calls
with no arguments earn full credit. The total is divided by the length of the
longer trace. Two explicit empty lists score 1.0. An absent trace scores 0.0.

The bundled example asks an assistant to search matter A for a notice. From
the repository root, run:

```bash
oaeval test examples/tool-call-correctness/config.yaml -t tool_call_correctness:gte:1
```

| Recorded call | Score |
| --- | --- |
| Search documents in matter A | 1.0 |
| Search documents in matter B | 0.5 |
| Draft a document in matter A | 0.0 |

The example uses mock providers and needs no API keys. The mean is 0.5, so
the command exits with status 1. Change the minimum to 0.5 to see it pass.

## `report`

The `report` section controls how evaluation summaries and output files are generated.

| Field | Type | Default | Required | Description |
| --- | --- | --- | --- | --- |
| `output` | `OutputFormat` | `"terminal"` | No | Output format for reports. Allowed values: `"terminal"`, `"markdown"`, `"html"`, `"json"`. 
| `output_dir` | `str` | `"./reports"` | No | Output directory path where generated reports will be stored. |
| `include_examples` | `bool` | `true` | No | Whether to include detailed itemized examples in generated reports. |
| `max_examples` | `int` | `10` | No | Maximum number of individual evaluation sample details to include (`>= 1`). |

### Example

```yaml
report:
  output: markdown
  output_dir: ./reports
  include_examples: true
  max_examples: 10
```

---

## `corpus`

The optional `corpus` section configures knowledge base quality audits to detect contradictions, stale files, semantic duplicates, and coverage gaps across document corpora.

| Field | Type | Default | Required | Description |
| --- | --- | --- | --- | --- |
| `path` | `str` | *None* | Yes | Path to the target corpus directory or document file. |
| `checks` | `list[str]` | `["contradiction", "staleness", "duplicate", "coverage"]` | No | Corpus health checks to run. Allowed values: `"contradiction"`, `"staleness"`, `"duplicate"`, `"coverage"`. |
| `llm_provider` | `str \| None` | `None` | No | LLM provider used for contradiction detection via LLM-as-a-Judge. Needs `model`; without an LLM the check is skipped. |
| `model` | `str \| None` | `None` | No | LLM model identifier used for contradiction evaluation. |
| `max_documents` | `int` | `1000` | No | Maximum number of corpus documents to audit (`>= 1`). If the corpus has more, the report has a warning. |
| `similarity_threshold` | `float` | `0.92` | No | Cosine similarity threshold for flagging semantic duplicates (`0.0` to `1.0`). |
| `staleness_days` | `int` | `365` | No | Document age threshold in days past which files are flagged as stale (`>= 1`). |
| `embedding_model` | `str` | `"all-MiniLM-L6-v2"` | No | Embedding model name used for duplicate detection. |

The contradiction check first compares pairs that share at least three distinct
words longer than four characters. If the comparison budget allows, it also
checks pairs that share two such words and differ only by a numeric
substitution or a change involving `no`, `not` or `never`. For example, it
compares “Maximum upload size is 10 MB.” with “Maximum upload size is 20 MB.”
The check uses lowercase, whitespace-separated word sets and can miss
paraphrases. These extra comparisons can increase LLM calls within the
existing limit. If no pair qualifies in a multi-document corpus, a warning
indicates that the LLM did not check for contradictions.

### Example

```yaml
corpus:
  path: ./knowledge_base/
  checks:
    - contradiction
    - staleness
    - duplicate
    - coverage
  llm_provider: openai
  model: gpt-4o-mini
  max_documents: 1000
  similarity_threshold: 0.92
  staleness_days: 365
  embedding_model: all-MiniLM-L6-v2
```

`oaeval audit --config config.yaml` uses this section. A check that can't run, such as `contradiction` without an LLM or `duplicate` and `coverage` without the `corpus` extra, is listed as skipped with the reason and left out of the health score. If none can run, the audit fails with exit code 3.

---

## `variants`

List two or more variants to evaluate several configurations on the same dataset with one `oaeval run`, and rank them. Each variant has a `name` and overrides other top-level fields of the config: `llm`, `retriever`, `corpus`, `parallel`, `max_workers`, `timeout`, `cache`, `cache_backend`, `cache_url`, `cache_ttl`, `cache_dir` and `verbose`. Any other key, such as a misspelled `retreiver`, is an error. Nested sections are merged, so `llm: {model: gpt-4o}` keeps the base `llm.provider` and `temperature`. A section that sets a different `provider` than the base replaces the base section instead, so `retriever: {provider: bm25}` doesn't inherit the base Chroma settings; list every setting the new provider needs. `dataset`, `metrics`, `report`, `pipeline` and `agent` can't be overridden, because every variant has to run the same items, metrics and pipeline to be compared.

| Field | Type | Default | Required | Description |
| --- | --- | --- | --- | --- |
| `variants` | `list` | `[]` | No | Two or more variants, or none. |
| `variants[].name` | `str` | | Yes | Unique label: letters, digits, `_`, `.` and `-`, starting with a letter or digit. |
| `variants[].<field>` | any | | No | Override for that top-level field of the base config, such as `llm`, `retriever` or `max_workers`. |

Every variant config is checked, and every variant's LLM, retriever and metrics are set up, before any item is evaluated, so a bad config or a provider without an API key fails before anything is spent. The variants then run one after another, each with its items in parallel as usual. `oaeval run` saves one JSON report per variant (with `metadata.variant` set) and a `comparison-<time>.txt` in `report.output_dir`, and prints the ranking. With `--json`, it prints the ranking, the winner and each report's path instead. If a variant fails while it runs, the reports of the variants that finished before it are still saved, the error lists their paths, and the command exits with code 1; no comparison is written.

`report.output` (or `--output`) works as in a single run: `markdown` and `html` also write that report for each variant next to its JSON report. `terminal` and `json` add no files, because the ranking is printed and the saved reports are JSON already.

Variants are ranked by the mean of the metrics that every variant scored. A metric some variants didn't score is shown but left out of that mean. Ties go to the variant with fewer failed items.

### Example

```yaml
llm:
  provider: openai
  model: gpt-4o-mini
variants:
  - name: mini
  - name: gpt-4o
    llm: {model: gpt-4o}
  - name: mini-top-10
    retriever:
      settings: {k: 10}
```

An offline version is in `examples/variant-comparison/`.

---

## `agent`

Set `pipeline: agent` to evaluate a multi-step, tool-calling agent instead of the single-turn RAG flow. Each dataset item's `question` is the agent's task. OpenAgent Eval calls the agent one step at a time, runs the tools it calls, and stops when it answers or reaches `max_steps`. The recorded tool calls are scored as `actual_tool_calls`, so `tool_call_correctness` compares them with each item's `expected_tool_calls`. No retriever or LLM provider is built in this mode; `llm.provider` and `llm.model` are only used to price the token usage the agent reports. The design is in [RFC 0002](rfcs/0002-agent-pipeline.md).

| Field | Type | Default | Required | Description |
| --- | --- | --- | --- | --- |
| `pipeline` | `str` | `rag` | No | Top-level field: `rag` or `agent`. |
| `agent.target` | `str` | *unset* | Yes, unless an agent is passed to `Engine` | Agent class as `module:Class` or `path/to/file.py:Class`. It must subclass `openagent_eval.providers.base.agent.Agent`. |
| `agent.settings` | `dict` | `{}` | No | Keyword arguments for the agent class. |
| `agent.tools` | `str` | *unset* | No | A dict of tool name to callable, as `module:attribute` or `path/to/file.py:attribute`. Tools may be sync or async and get the call's arguments as keyword arguments. |
| `agent.max_steps` | `int` | `10` | No | Most steps per task (`1` to `100`). An agent that hasn't answered by then gets an empty answer and `stop_reason: max_steps`. |

A tool that doesn't exist or raises doesn't fail the item: the error is recorded on the step as `tool_error`, and the agent sees it on its next step. An exception from the agent itself fails the item.

Each result's metadata adds `steps`, `stop_reason`, `trajectory` and `actual_tool_calls`. A dataset metadata field with the same name as one OpenAgent Eval writes is kept as `dataset_<name>`.

Sync tools run in a worker thread, so a slow tool doesn't hold up other items when `parallel` is on, and `timeout` still applies to it. An agent that runs a tool itself sets `tool_output` or `tool_error` on its step (even to `null`), and OpenAgent Eval doesn't run that tool again.

`latency` counts the time spent in the agent's own steps (or the `latency_ms` each step reports), not the time its tools take. Token counts are what the agent reports on each step.

An agent run retrieves no contexts, so metrics that score them (the configured `retrieval` metrics, `faithfulness` and `hallucination`) are skipped with `Not scored: agent run has no retrieved contexts` rather than scored 0.0. This includes the default retrieval and generation metrics when the config has no `metrics:` block.

If the agent raises, the item fails as usual and its metadata keeps the steps recorded so far in `trajectory`.

### Example

```yaml
pipeline: agent
agent:
  target: examples/agent-pipeline/support_agent.py:SupportAgent
  tools: examples/agent-pipeline/support_agent.py:TOOLS
  max_steps: 5
llm:
  provider: mock
  model: mock-model
metrics:
  retrieval: []
  generation: [exact_match]
  agent: [tool_call_correctness]
```

A runnable version is in `examples/agent-pipeline/`.

---

## `global`

Global settings configure overall execution and concurrency behavior. These fields are defined directly at the top level of `config.yaml`.

| Field | Type | Default | Required | Description |
| --- | --- | --- | --- | --- |
| `verbose` | `bool` | `false` | No | Enable detailed log output during evaluation. |
| `parallel` | `bool` | `true` | No | Enable parallel processing of dataset items. Items are still scored one at a time, in a separate thread, so slow metrics don't add to the latency of model calls. |
| `max_workers` | `int` | `4` | No | Maximum number of items evaluated in parallel (`>= 1`). Event loops that share an `Executor` each get this limit. |
| `timeout` | `float` | `300.0` | No | Time limit per item in seconds (`>= 1.0`), whether `parallel` is on or off. It covers retrieval and generation (or the agent's steps and tools), not scoring or waiting to be scored. An item that goes over it stops the whole run with an error. |
| `cache` | `bool` | `false` | No | Cache LLM responses so a repeated request is answered without calling the provider. Cached answers are priced at $0 and aren't scored by `latency` or `token_count`. |
| `cache_backend` | `str` | `disk` | No | Where cached responses are stored: `disk` (one file per entry under `cache_dir`) or `redis` (a cache shared by a team or CI fleet; install the `redis` extra). |
| `cache_dir` | `str` | `.cache/openagent_eval` | No | Directory for the `disk` backend. |
| `cache_url` | `str` | *unset* | No | Redis URL for the `redis` backend. Falls back to `OAEVAL_CACHE_URL`, then `redis://localhost:6379/0`. Kept out of saved reports. |
| `cache_ttl` | `int` | *unset* | No | Seconds each Redis entry is kept (`>= 1`). Unset keeps entries until they are cleared. |

### Example

```yaml
verbose: false
parallel: true
max_workers: 4
timeout: 300.0
cache: false
```

### Shared Redis cache

```bash
pip install 'openagent-eval[redis]'
export OAEVAL_CACHE_URL="redis://cache.internal:6379/0"
```

```yaml
cache: true
cache_backend: redis
cache_ttl: 604800  # one week
```

Connecting to Redis and each command time out after 2 seconds; a longer `socket_timeout` or `socket_connect_timeout` in the URL is capped at 2 seconds. Cache reads and writes run in worker threads, so a slow Redis doesn't hold up other items. If Redis can't be reached or doesn't answer, the run logs one warning, turns the cache off for the rest of the run and calls the provider as usual, so an outage costs one timeout rather than one per item. The next run tries Redis again. A failed write is logged once per run and doesn't change the result. A malformed `cache_url` or `OAEVAL_CACHE_URL`, or one with a query option Redis doesn't support, stops the run with a configuration error before it starts. The error never repeats the URL.
