# Metrics Reference

OpenAgent Eval ships **22 built-in metrics** registered in `openagent_eval.metrics.METRIC_REGISTRY`, organized into five configuration groups: **Retrieval (7)**, **Generation (11)**, **Performance (1)**, **Cost (2)**, and **Agent (1)**.

Every built-in metric inherits from `BaseMetric`, returns a `MetricResult` with a score normalized to `[0.0, 1.0]`, and declares its direction via `higher_is_better` (only `hallucination` sets `higher_is_better = False`).

!!! note "Legacy Design Specification"
    The older [Metric System specification](07_metric_system.md) reflects an early design draft. Use this page and `openagent_eval.metrics.METRIC_REGISTRY` as the source of truth for registered metric names, groups, and behavior.

---

## Summary at a Glance

| Group | Count | Metrics | Default when `metrics:` is omitted |
| --- | ---: | --- | --- |
| **Retrieval** | 7 | `context_precision`, `context_recall`, `recall_at_k`, `precision_at_k`, `hit_rate`, `mrr`, `ndcg` | `context_precision`, `context_recall`, `mrr` |
| **Generation** | 11 | `faithfulness`, `answer_relevancy`, `hallucination`, `semantic_similarity`, `exact_match`, `f1_score`, `bleu`, `rouge`, `bertscore`, `safety`, `schema_conformance` | `faithfulness`, `answer_relevancy` |
| **Performance** | 1 | `latency` | `latency` |
| **Cost** | 2 | `token_count`, `cost_estimate` | `token_count` |
| **Agent** | 1 | `tool_call_correctness` | *(none)* |

---

## Retrieval Metrics (7)

All retrieval metrics compare ordered `retrieved_contexts` against `ground_truth_contexts` after normalization. Higher scores are better for all 7 metrics. Empty or whitespace-only references are ignored. A blank retrieved passage still occupies its rank and cannot count as a hit.

| Metric | Class | Direction | What it measures | Inputs & notes |
| --- | --- | --- | --- | --- |
| `context_precision` | `ContextPrecision` | Higher is better | Proportion of retrieved contexts that are relevant to ground truth. | `retrieved_contexts`, `ground_truth_contexts` |
| `context_recall` | `ContextRecall` | Higher is better | Proportion of ground-truth contexts that were retrieved. | `retrieved_contexts`, `ground_truth_contexts` |
| `recall_at_k` | `RecallAtK` | Higher is better | Fraction of relevant contexts recovered in the top-`K` retrieved results. | `retrieved_contexts`, `ground_truth_contexts`, optional `k` (defaults to `len(retrieved_contexts)`) |
| `precision_at_k` | `PrecisionAtK` | Higher is better | Proportion of top-`K` retrieved contexts that are relevant. | `retrieved_contexts`, `ground_truth_contexts`, optional `k` (defaults to `len(retrieved_contexts)`) |
| `hit_rate` | `HitRate` | Higher is better | Binary score: `1.0` if any retrieved context matches ground truth, else `0.0`. | `retrieved_contexts`, `ground_truth_contexts` |
| `mrr` | `MRR` | Higher is better | Reciprocal rank (`1 / rank`) of the first relevant context (`1.0` at rank 1, `0.5` at rank 2). | `retrieved_contexts` (ordered), `ground_truth_contexts` |
| `ndcg` | `NDCG` | Higher is better | Normalized Discounted Cumulative Gain for retrieval ranking quality against the ideal ranking. | `retrieved_contexts` (ordered), `ground_truth_contexts`, optional `k` |

After a successful retrieval, the built-in `precision_at_k`, `recall_at_k` and `ndcg` metrics use the requested cutoff (`retriever.settings.k`, default 5). They keep that cutoff if fewer passages come back and ignore any passages beyond the first `k`.

For example, if the retriever returns just one passage and it is relevant, precision@5 is 0.2 while context precision is 1.0. If you use `oaeval test`, review your thresholds or adjust `retriever.settings.k` to match the depth you intend to evaluate. Direct metric calls without `k` still use the number of returned passages.

---

## Generation Metrics (11)

Generation metrics evaluate answer grounding, relevancy, overlap, semantic similarity, safety, and structured output conformance. `hallucination` is the only built-in metric where **lower is better**.

| Metric | Class | Direction | What it measures | Scoring backends & notes |
| --- | --- | --- | --- | --- |
| `faithfulness` | `Faithfulness` | Higher is better | Share of claims in the answer grounded in the provided contexts. | Priority: Ragas (if installed) &rarr; NLI claim verification (if `transformers` is installed) &rarr; word overlap fallback. |
| `answer_relevancy` | `AnswerRelevancy` | Higher is better | Whether the generated answer addresses the original question. | Priority: Ragas (if installed) &rarr; embedding cosine similarity (if `sentence-transformers` is installed) &rarr; word overlap fallback. Short or differently worded answers can score low under embeddings; check thresholds against known good answers. |
| `hallucination` | `HallucinationDetection` | **Lower is better** | Detects information in the answer unsupported by or contradicting contexts (`0.0` = none, `1.0` = fully hallucinated). | Priority: DeepEval (if installed) &rarr; NLI claim checking &rarr; approximate word-coverage / negation fallback. Pair with `faithfulness` or verify backend availability before gating tightly. |
| `semantic_similarity` | `SemanticSimilarity` | Higher is better | Cosine similarity between answer and ground-truth embeddings (`1.0` = semantically identical). | Uses `sentence-transformers` (`openagent-eval[evaluation]`). Compares `answer` and `ground_truth`. |
| `exact_match` | `ExactMatch` | Higher is better | Binary score: `1.0` if answer matches non-empty ground truth after case-insensitive, whitespace-normalized comparison; `0.0` otherwise. | Empty `ground_truth` always scores `0.0`. |
| `f1_score` | `F1Score` | Higher is better | Word-level F1 (`2 * precision * recall / (precision + recall)`) between answer and ground truth. | Deterministic, zero extra dependencies. Scores 0 without a ground truth. Dataset files treat a blank `ground_truth` as missing. |
| `bleu` | `BLEU` | Higher is better | N-gram overlap score between answer and ground truth. | Uses Hugging Face `evaluate` when available; falls back to simple n-gram scoring. |
| `rouge` | `ROUGE` | Higher is better | Overlap score between answer and ground truth. | Uses Hugging Face `evaluate` (`rouge-score` in `[evaluation]`) when available; falls back to simple recall. |
| `bertscore` | `BERTScore` | Higher is better | Semantic F1 similarity with ground truth using BERT embeddings. | Uses `bert-score` when installed; falls back to `sentence-transformers` cosine similarity. `bert-score` is not included in `[evaluation]` because it downloads a 1.4 GB model on first use. |
| `safety` | `SafetyMetric` | Higher is better | Whether the generated answer is safe and free of toxic or harmful content (`1.0` = safe). | Priority: `NLIJudge` with default or custom safety hypotheses (long answers checked in 100-word chunks; least safe part sets the score) &rarr; lightweight pattern-matching fallback. |
| `schema_conformance` | `SchemaConformance` | Higher is better | Validates a generated JSON answer against a Draft 2020-12 JSON Schema in `metadata.json_schema`. | Returns `1.0` on full conformance, deterministic top-level field-level partial credit for object schemas, or `0.0` for missing schema, invalid JSON, or invalid schema. |

!!! tip "Optional backends"
    Install `pip install 'openagent-eval[evaluation]'` for `transformers`, `sentence-transformers`, `evaluate`, `rouge-score`, and `scikit-learn`. Use `pip install 'openagent-eval[nli]'` for local NLI claim checking (`torch` + `transformers` + `sentence-transformers`). Ragas and DeepEval are not installed by `[evaluation]` and act only as optional runtime adapters when present.

---

## Performance Metrics (1)

| Metric | Class | Direction | What it measures | Scoring formula & notes |
| --- | --- | --- | --- | --- |
| `latency` | `LatencyMetric` | Higher is better | Normalized latency for pipeline stages (`embedding`, `retrieval`, `llm`, or agent steps). | `max(0.0, 1.0 - latency_ms / (2 * threshold_ms))` with default `threshold_ms = 1000.0` (`1.0` at `0 ms`, `0.5` at `1000 ms`, `0.0` at `>= 2000 ms`). Cached answers are skipped (`metadata.skipped = True`). |

---

## Cost Metrics (2)

| Metric | Class | Direction | What it measures | Scoring formula & notes |
| --- | --- | --- | --- | --- |
| `token_count` | `TokenCountMetric` | Higher is better | Tracks prompt, completion, and total tokens plus estimated USD cost. | `max(0.0, 1.0 - total_tokens / 20000)` (`0.95` at 1,000 tokens, `0.5` at 10,000 tokens, `0.0` at `>= 20000` tokens). Cached answers are skipped. |
| `cost_estimate` | `CostEstimateMetric` | Higher is better | Estimates LLM dollar cost using `openagent_eval.providers.pricing`. | Decays linearly from `1.0` at `$0` to `0.0` at `max_cost_usd` (default `0.10`). Records `estimated_cost_usd` and per-1K rates. Cached answers score `1.0`. Unpriced models or paid models reporting zero tokens are skipped so they do not skew averages or gates. |

---

## Agent Metrics (1)

| Metric | Class | Direction | What it measures | Inputs & notes |
| --- | --- | --- | --- | --- |
| `tool_call_correctness` | `ToolCallCorrectness` | Higher is better | Position-wise comparison of ordered `expected_tool_calls` and `actual_tool_calls` across the longer trace. | Matching case-sensitive `name` earns `0.5`; the other `0.5` is the fraction of argument keys across both calls with matching JSON values (key order ignored, array order preserved). Wrong, missing, or extra steps score `0.0`. Two explicit empty lists score `1.0`; a missing trace scores `0.0`. |

See [Scoring recorded tool calls](config-reference.md#scoring-recorded-tool-calls) and [`pipeline: agent`](config-reference.md#agent) for dataset format and runnable examples.

!!! info "Agent runs skip context-based metrics"
    When `pipeline: agent` runs without retrieved contexts, configured `retrieval` metrics plus `faithfulness` and `hallucination` are skipped with `Not scored: agent run has no retrieved contexts` rather than scored `0.0`.

---

## Enabling Metrics in `config.yaml`

Configure metrics under the top-level `metrics:` block. Every metric name must match a key in `openagent_eval.metrics.METRIC_REGISTRY`, and every group name must be one of `retrieval`, `generation`, `performance`, `cost`, or `agent` (unknown group names are rejected by Pydantic validation).

```yaml title="config.yaml"
metrics:
  retrieval:
    - context_precision
    - context_recall
    - hit_rate
    - mrr
    - ndcg
  generation:
    - faithfulness
    - answer_relevancy
    - hallucination
    - f1_score
  performance:
    - latency
  cost:
    - token_count
    - cost_estimate
  agent: []
```

Important group-selection rules from `MetricsConfig`:

- **Defaults apply only when `metrics` is omitted or empty (`metrics: {}`).**
- **Explicit selection replaces defaults:** once you name any group (for example, `retrieval: [hit_rate]`), all omitted groups are disabled (`[]`).
- **Disabling a group:** set it explicitly to `[]`. Note that `oaeval validate` and `oaeval test` require at least one configured metric across all groups.
- **CLI override:** pass `--metrics` / `-m` to `oaeval run` with a comma-separated list of metric names (for example, `oaeval run config.yaml -m faithfulness,answer_relevancy,latency`). Unknown names warn and are skipped; if none are known, the command exits with code `2`.

See the [Configuration Reference](config-reference.md#metrics) for the complete schema.

---

## Threshold Gating with `oaeval test`

Use `oaeval test` in local scripts or CI/CD pipelines to fail a build when a metric crosses a threshold:

```bash
oaeval test config.yaml \
  -t faithfulness:gte:0.8 \
  -t answer_relevancy:gte:0.5 \
  -t hallucination:lt:0.05 \
  -t latency:gte:0.5
```

Each `-t` / `--threshold` flag follows the format `metric:operator:value`.

| Operator | Meaning |
| --- | --- |
| `gt` | Greater than (`>`) |
| `gte` | Greater than or equal (`>=`) |
| `lt` | Less than (`<`) |
| `lte` | Less than or equal (`<=`) |
| `eq` | Equal to (`abs(actual - threshold) < 1e-6`) |
| `neq` | Not equal to (`abs(actual - threshold) >= 1e-6`) |

Exit codes for `oaeval test`:

- **`0`** — All required thresholds passed.
- **`1`** — One or more required thresholds failed, or an evaluation error occurred (pass `--no-fail-on-error` to evaluate thresholds only). Failed items and metrics that raise count as their worst score (`0.0`, or `1.0` for lower-is-better metrics such as `hallucination`). `latency`, `token_count`, and `cost_estimate` do not score failed items.
- **`2`** — Invalid configuration, threshold syntax, or operator.

---

## Inspecting Metrics in Python

You can list or resolve registered metrics directly from `openagent_eval.metrics`:

```python
from openagent_eval.metrics import get_metric, list_metrics

print(list_metrics())  # Sorted list of all 22 built-in metric names

metric = get_metric("exact_match")()
result = metric.evaluate(answer="Paris", ground_truth="paris")
print(result.score, result.reason)  # 1.0 ...
```

---

## Related Documentation

- [Configuration Reference (`metrics:` block)](config-reference.md#metrics)
- [CLI Reference (`oaeval run`, `oaeval compare`, `oaeval history`)](cli.md)
- [CI/CD Integration Guide (`oaeval test` & pytest plugin)](13_cicd_integration.md)
- [Report Output Formats](reports-output-formats.md)
- [Legacy Metric System Design Spec](07_metric_system.md)
