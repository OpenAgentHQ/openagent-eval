---
name: oaeval-setup
description: Set up OpenAgent Eval (oaeval) for a RAG system, search backend or AI agent. Use when someone wants to evaluate, test, benchmark or measure the quality of a RAG app, retriever or tool-calling agent and has no working evaluation config yet, or needs a test dataset.
---

# Set up an evaluation

Produce a small dataset and a `config.yaml` that measure the user's real system, and prove both work.

## 1. Check the tool

```bash
oaeval --version
```

These steps need 2.0.0 or later. If the command is missing, ask before installing `openagent-eval` into the project's Python environment.

`oaeval doctor` shows which API keys are set without printing them. Never read, print or write a key into a file. Providers read keys from environment variables such as `OPENAI_API_KEY`.

## 2. Find out what to measure

Read the project first. Work out how it searches, which model answers, and whether it calls tools. Then pick one path:

| The user has | Use |
|---|---|
| A search API, or an index in a supported store | `pipeline: rag` with that retriever. OpenAgent Eval calls their search, then writes answers with the model in the config |
| A complete app whose own answers matter | `pipeline: agent` with a small wrapper around the app |
| A tool-calling agent | `pipeline: agent`, scored with `tool_call_correctness` |

Tell the user which path you picked. In a `rag` run the app's own prompt and answer code are not used, so the generation scores describe the configured model, not the app.

## 3. Write the dataset

One JSON object per line in `eval/questions.jsonl`:

```json
{"question": "How long is the notice period?", "ground_truth": "30 days", "ground_truth_contexts": ["Either party may end this agreement with 30 days written notice."]}
```

- `question` is required. `ground_truth` is the correct answer.
- `ground_truth_contexts` holds the passages that contain the answer. Retrieval metrics need it, and each passage must match the text of an indexed chunk, so copy it from the index.
- For agents, add `expected_tool_calls`, a list of `{"name": ..., "arguments": {...}}`.

Take questions and answers from the user's real documents. Never invent an answer. Mark any you wrote yourself and ask the user to check them. Start with about 10 to 20 questions, including some that are hard to find.

`oaeval synth` can draft questions with a model. It costs money and sends document text to the provider, so ask first, then review what it wrote.

## 4. Write the config

Keyword search over a JSON list of `{"content": ..., "id": ...}` documents. Runs offline and needs the `openagent-eval[bm25]` extra:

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
    k: 5
metrics:
  retrieval: [hit_rate, context_recall, mrr]
  generation: []
```

The user's own search API, with a real model:

```yaml
dataset:
  path: eval/questions.jsonl
llm:
  provider: openai
  model: gpt-4o-mini
retriever:
  provider: http
  settings:
    url: http://localhost:8080/api/search
    method: POST
    query_field: q
    k_field: limit
    results_path: hits
    content_path: text
metrics:
  retrieval: [hit_rate, context_recall, mrr]
  generation: [faithfulness, answer_relevancy]
```

A complete app or an agent:

```yaml
pipeline: agent
agent:
  target: eval/my_app.py:MyApp
dataset:
  path: eval/questions.jsonl
llm:
  provider: openai
  model: gpt-4o-mini
metrics:
  generation: [f1_score]
```

An agent run doesn't call the model in `llm`. It uses `llm` only to price the tokens the agent reports, so set the provider and model that the app really uses. With `mock`, a paid app is reported as costing $0. If the app doesn't report tokens, the cost is unknown, so tell the user that.

The wrapper for an app that returns a finished answer is one step:

```python
from openagent_eval.providers.base.agent import Agent
from openagent_eval.types.agent import AgentStep

from my_project import answer_question


class MyApp(Agent):
    name = "my-app"
    description = "Calls the real app"

    async def step(self, task, trajectory):
        return AgentStep(answer=answer_question(task.question))
```

If the app gives its token usage, pass it to `AgentStep` as `prompt_tokens` and `completion_tokens`.

`oaeval` doesn't put the project folder on Python's import path. If the app isn't installed as a package, run from the project root with `PYTHONPATH` set:

```bash
PYTHONPATH=. oaeval run config.yaml
```

For an agent that calls tools, return one `AgentStep(tool_call=...)` per call, then a step with the answer. Set `metrics.agent` to `[tool_call_correctness]`. Then choose who runs the tools:

- **OpenAgent Eval runs them.** Set `agent.tools` to a dict of tool name to function. Without it, every call fails with `Unknown tool`, and `tool_call_correctness` can still be 1.0 because it only checks the names and arguments.

    ```yaml
    pipeline: agent
    agent:
      target: eval/my_app.py:MyApp
      tools: eval/my_app.py:TOOLS
    dataset:
      path: eval/questions.jsonl
    llm:
      provider: openai
      model: gpt-4o-mini
    metrics:
      agent: [tool_call_correctness]
    ```

- **The app already ran them.** Put the result in the same step, as `AgentStep(tool_call=..., tool_output=...)`, or `tool_error=...` if it failed. Otherwise the tool would run a second time.

Check these for every config:

- `provider: mock` returns each question's `ground_truth` as the answer. It is fine for testing search, but its generation scores mean nothing.
- `chroma` needs `persist_directory` as well as `collection_name`. Without it, it opens a new, empty index.
- Always set `llm.model` yourself. Check that the provider still offers it, because models are retired.
- Other LLM providers: `anthropic`, `gemini`, `groq`, `openrouter`, `ollama`.
- Other retrievers: `chroma`, `qdrant`, `pinecone`, `weaviate`, `pgvector`, `elasticsearch`, `faiss`, `memory`. Their settings are at <https://openagenthq.github.io/openagent-eval/providers/retrievers/>. That page can list retrievers newer than the installed version.
- Copy setting names exactly. A misspelled retriever setting is ignored, with only a warning in the log.
- Name every metric group you want. Naming one group under `metrics` turns off the groups you leave out.

## 5. Prove it works

```bash
oaeval validate config.yaml
oaeval run config.yaml --dry-run
```

These check the config and the dataset, but not the retriever or the app, so also do a short real run:

1. If the run will use a paid model, including one that the app calls itself, tell the user and wait for their approval.
2. Set `dataset.limit: 3` in the config.
3. Run it and check the result with the `oaeval-run` skill. Three questions only show that the setup works, so don't report them as the system's score.
4. Put `dataset.limit` back as it was, or remove it if you added it. Otherwise every later run covers only three questions.
5. Ask again before a paid run on the full dataset.

Add `reports/` to `.gitignore`, because reports contain the questions and answers.
