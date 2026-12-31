---
name: oaeval-run
description: Run an OpenAgent Eval (oaeval) evaluation and explain the scores correctly. Use when someone wants to run an existing evaluation config, read or summarise an oaeval report, compare models, retrievers or prompts, or asks whether a RAG or agent score is good or can be trusted.
---

# Run an evaluation and explain it

A score only counts if the run really measured it. Check that before reporting any number.

## 1. Run it

If the run will use a paid model, say so and ask first. Each question makes at least one call, and some metrics make more.

The config alone doesn't show this. With `pipeline: agent`, read the code that `agent.target` points to: it can call a paid model even when `llm.provider` is `mock`.

```bash
oaeval run config.yaml
```

`oaeval run` exits 0 even when every retrieval failed, so the exit code proves nothing. The output ends with the report's path, `reports/<id>.json`.

## 2. Check the run before the scores

Read `summary` in the report JSON:

| Field | If it isn't 0 or empty |
|---|---|
| `retrieval_failures`, `retrieval_error` | The retriever broke. Retrieval metrics have no score for those questions, and answers used the dataset's own `context` instead |
| `metric_errors` | That metric crashed on those questions. They got its worst score, 0.0 or 1.0 for `hallucination`, which isn't a real result |
| `failed_evaluations` | Those questions failed completely |
| `skipped_metrics` | The metric scored only some questions, or none. Its average covers only the scored ones |

Also look at a few entries in `results`:

- `metadata.metric_methods` shows how a metric was scored. `faithfulness` and `answer_relevancy` fall back to simple word overlap when no NLI model is installed. Say so, and don't compare scores made by different methods.
- If every retrieval score is 0 but nothing failed, suspect the setup: a wrong setting name, an empty index, or `ground_truth_contexts` that don't match the indexed text.

If something is wrong, report that first and fix it before discussing quality.

## 3. Explain the scores

Scores run from 0 to 1. Higher is better, except for `hallucination`, where lower is better.

| Metric | Question it answers |
|---|---|
| `hit_rate` | Did search find at least one right passage? |
| `context_recall` | How many of the right passages did it find? |
| `context_precision` | How much of what it found was right? |
| `mrr`, `ndcg` | Were the right passages near the top? |
| `faithfulness` | Is the answer supported by the retrieved text? |
| `answer_relevancy` | Does the answer address the question? |
| `f1_score`, `semantic_similarity` | How close is the answer to the expected one? |
| `latency` | A speed score, not milliseconds. The real time is `average_latency_ms` |

Lead with the finding, then the numbers and how many questions they cover. Show two or three real failures from `results`. With only a few dozen questions, small differences can be chance, so say that. There is no universal pass mark: compare with a baseline or the cost of a wrong answer.

If search scores are low, fix search before the prompt or model.

## 4. Compare options

To compare models or retrievers on the same questions, add `variants` to the config and run it once:

```yaml
dataset:
  path: eval/questions.jsonl
llm:
  provider: mock
  model: mock-model
retriever:
  provider: bm25
  settings:
    documents_path: eval/documents.json
metrics:
  retrieval: [hit_rate, mrr]
  generation: []
variants:
  - name: top-3
    retriever:
      settings: {k: 3}
  - name: top-10
    retriever:
      settings: {k: 10}
```

To compare two saved runs, use their report IDs from `oaeval list`:

```bash
oaeval compare REPORT_ID_A REPORT_ID_B
```

Read the metric values, not only the winner line, which averages all metrics together. Only compare runs that used the same dataset, metrics and scoring methods.

To make a version to share, save the HTML report to a file. Without the redirect it is only printed:

```bash
oaeval report latest --output html > report.html
```

It contains questions and answers, so check with the user before sending it anywhere.
