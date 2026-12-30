---
name: oaeval-ci
description: Add OpenAgent Eval (oaeval) quality gates to CI so a build fails when a RAG system or AI agent gets worse. Use when someone wants evaluation in GitHub Actions, GitLab CI or another pipeline, a pytest check for RAG quality, regression tests for retrieval or answers, or help choosing thresholds.
---

# Gate CI on quality

## 1. Start from a run that works

You need a config that already gives trustworthy scores. If there isn't one, use the `oaeval-setup` and `oaeval-run` skills first.

The steps below run the evaluation several times. If a run uses a paid model, including one that the app calls itself, tell the user how many runs you plan and wait for their approval.

Run the evaluation more than once to see how much the scores move.

## 2. Choose thresholds

A threshold is `metric:operator:value`, with `gt`, `gte`, `lt`, `lte`, `eq` or `neq`:

```bash
oaeval test config.yaml -t hit_rate:gte:0.8 -t mrr:gte:0.5
```

- Set each value a little worse than the current score, so normal variation passes and a real change for the worse fails. Show the user the current score beside it.
- For most metrics, that means a little below the current score. `hallucination` is better when lower, so set it a little above: with a current score of 0.03, use `hallucination:lt:0.05`.
- `latency` is a score from 0 to 1, not milliseconds. 0.5 means 1000 ms. `latency:gte:0.5` is a real gate, while a millisecond value would always pass or always fail.
- Every metric you gate on must be listed in the config's `metrics`.

| Exit code | Meaning |
|---|---|
| 0 | Every threshold passed |
| 1 | A threshold failed, or the run couldn't measure everything because an item, the retriever or a metric failed |
| 2 | The configuration is wrong |

A skipped metric doesn't fail the run. If a metric scored only some questions, the threshold covers only those, so check `summary.skipped_metrics` in the report.

Don't add `--no-fail-on-error` to turn a build green. It ignores broken retrievers and crashed metrics.

## 3. Prove the gate can fail

Before you hand it over, run it once with a threshold that can't be met and check that it exits 1. A gate nobody has seen fail isn't a gate. This is a full run too, so with a paid model, make sure the user's approval covers it.

```bash
oaeval test config.yaml -t hit_rate:gt:1
```

## 4. Add it to the pipeline

GitHub Actions, for a retrieval check that needs no API key:

```yaml
name: RAG evaluation
on: [pull_request]
permissions:
  contents: read
jobs:
  evaluate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: pip install "openagent-eval[bm25]==2.0.0"
      - run: oaeval test config.yaml -t hit_rate:gte:0.8
```

- Pin the version, so a new release can't change scores unnoticed.
- For a paid model, pass its key from the CI secret store as an environment variable, never in the config. Tell the user what each run will cost, and consider a smaller dataset for pull requests and the full one on a schedule. Pull requests from forks don't get secrets.
- Don't upload `reports/` from a public repository unless the user agrees. Reports contain the questions and answers.

For pytest instead, load the plugin explicitly:

```bash
pytest -p openagent_eval.cicd.plugin --oaeval-config config.yaml --oaeval-threshold hit_rate:gte:0.8
```

It adds one test, `oaeval-gate`, that fails unless every threshold passes.
