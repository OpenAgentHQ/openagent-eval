---
name: oaeval-diagnose
description: Find out why a RAG system or AI agent scores badly, using OpenAgent Eval (oaeval). Use when evaluation scores are low or dropped, when answers are wrong or made up, when someone asks whether search or the model is at fault, or wants to check a document collection for duplicate, outdated or contradictory content.
---

# Find what went wrong

## 1. Rule out a broken run

Open the report JSON in `reports/` and check `summary.retrieval_failures`, `summary.metric_errors` and `summary.failed_evaluations`. If any isn't 0 or empty, fix that first, because the scores don't show how good the system is.

## 2. Let the tool assign blame

```bash
oaeval diagnose reports/REPORT_ID.json --verbose
```

It takes a file path, not a report ID. Use `oaeval list` to find the ID. For a tool-calling agent, it names the first step that went wrong.

## 3. Confirm it in real examples

Read the worst items in `results` and compare `question`, `contexts`, `answer` and `ground_truth`:

| What you see | Likely cause | Try |
|---|---|---|
| The right passage isn't in `contexts` | Search | Raise `k`, add keyword or hybrid search, change the embedding model |
| The right passage is there, but low in the list | Ranking | Add a reranker |
| The passage is cut in the middle | Chunking | Larger chunks or more overlap |
| The right passage is there, but the answer is wrong | Model or prompt | Tighten the prompt, try another model |
| The answer is right, but the score is low | The metric or the expected answer | Fix the dataset or choose a better metric |
| The answer isn't in the documents at all | Missing content | Add the document |

State how many items show each pattern. Don't blame one component from a single example.

## 4. Check the documents

```bash
oaeval audit PATH_TO_DOCUMENTS --checks staleness,duplicate,coverage
```

- The duplicate and coverage checks need the `openagent-eval[corpus]` extra, which is a large install because it includes PyTorch. Ask before installing it.
- Checks that couldn't run are listed as skipped. The health score doesn't cover them, so report them.
- The contradiction check sends document excerpts to a model provider. Run it only if the user agrees, with `--checks contradiction` and both `--llm-provider` and `--llm-model`. A config with `corpus.llm_provider` and `corpus.model` turns it on too.

## 5. Prove the fix

If the run uses a paid model, including one that the app calls itself, ask before each rerun.

Change one thing, rerun the same dataset, and compare the two reports with `oaeval compare`. Its improved and regressed counts already treat a lower `hallucination` as better, but the delta column is the plain difference. Report what improved and what got worse. If a fix only helps the questions you looked at, say so.
