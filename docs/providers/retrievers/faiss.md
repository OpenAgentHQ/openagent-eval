# FAISS

FAISS (Facebook AI Similarity Search) is a local, in-process vector index. It
**requires an embedder** and builds the index from a list of documents or a file.

## When should you use this?

Use it for fast, dependency-light local vector search without a database server.

## Prerequisites

- Install FAISS:
  ```bash
  pip install "openagent-eval[faiss]"
  ```
  (installs `faiss-cpu` + `numpy`)
- An embedder (e.g. `sentence_transformers`) — **required**.

## Step 1 — Install

```bash
pip install "openagent-eval[faiss]"
```

## Step 2 — Configure

Provide your corpus via `documents` (inline list) or `documents_path` (JSON/JSONL):

```yaml title="config.yaml"
retriever:
  provider: faiss
  settings:
    documents_path: data/corpus.json
    metric: cosine            # l2 (default) | ip | cosine
    k: 5
  embedder:
    provider: sentence_transformers
    model: all-MiniLM-L6-v2
```

`data/corpus.json` is a list of `{"content": "...", "metadata": {...}, "id": "..."}`.

## Step 3 — Run

```bash
oaeval run config.yaml
```

## Python SDK example

```python title="eval_faiss.py"
import asyncio

from openagent_eval.config.models import Config, RetrieverConfig, EmbedderConfig
from openagent_eval.core.engine import Engine

config = Config(
    dataset={"path": "data/questions.json"},
    llm={"provider": "mock", "model": "mock"},
    retriever=RetrieverConfig(
        provider="faiss",
        settings={"documents_path": "data/corpus.json", "metric": "cosine", "k": 5},
        embedder=EmbedderConfig(
            provider="sentence_transformers", model="all-MiniLM-L6-v2"
        ),
    ),
    metrics={"retrieval": ["context_precision", "context_recall", "mrr"]},
)

engine = Engine(config)
report = asyncio.run(engine.run(dataset))
print(report.summary["metrics_summary"])
```

## All configuration options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `documents` | `list[dict] \| null` | `null` | Inline corpus items. |
| `documents_path` | `str \| null` | `null` | JSON/JSONL corpus file (used if `documents` absent). |
| `embedder` | `Embedder` | — | **Required.** |
| `index_path` | `str \| null` | `null` | Load a prebuilt `.index` file. Needs the documents too. |
| `metric` | `str` | `l2` | `l2`, `ip` (inner product) or `cosine`. Case does not matter. |
| `k` | `int` | `5` | Default number of results. |

## Use a prebuilt index

The index file stores vectors, not text. Give the documents too, in the same
order you added them to the index. The number of documents must match the
number of vectors in the index.

Don't give the vectors your own ids (`IndexIDMap`, `add_with_ids`). An id that
matches no document position is an error. An id that matches the wrong position
isn't detected and returns the wrong document.

```yaml title="config.yaml"
retriever:
  provider: faiss
  settings:
    index_path: data/corpus.index
    documents_path: data/corpus.json
    metric: cosine
  embedder:
    provider: sentence_transformers
    model: all-MiniLM-L6-v2
```

With `metric: cosine`, only the query is normalized. Build the index as an inner
product index (`IndexFlatIP`) from normalized vectors.

`metric` must match the type of the index: `l2` for an L2 index (`IndexFlatL2`),
`ip` or `cosine` for an inner product index. A mismatch isn't detected. The run
completes, but the scores are wrong.

## Troubleshooting

- **`ImportError: faiss`** — run `pip install "openagent-eval[faiss]"`.
- **`ProviderConnectionError: embedder is required`** — add `retriever.embedder`.
- **Empty results** — confirm `documents` / `documents_path` point to real text.

## Related

- Choose an embedder in [../embedders/index.md](../embedders/index.md).
- Pair with an LLM from [../llm/index.md](../llm/index.md).
