# LanceDB

LanceDB is a vector database that stores its data in a local folder, so there is
no server to run. The retriever searches a table that already exists. It
**requires an embedder** for the query.

## When should you use this?

Use it to evaluate a saved index. The documents are already embedded in the
table, so a run only has to embed the questions.

## Prerequisites

- A LanceDB table with a text column and a vector column.
- An embedder (e.g. `sentence_transformers`) — **required**. Use the same model
  that embedded the documents in the table.

## Step 1 — Install

```bash
pip install "openagent-eval[lancedb]" sentence-transformers
```

`sentence-transformers` is for the embedder in the examples below.

## Step 2 — Create a table and a dataset

Skip the table if you already have one. This script creates a small table, and a
dataset with one question about it:

```python title="build_table.py"
import asyncio
import json
from pathlib import Path

import lancedb

from openagent_eval.providers.embedders.sentence_transformers import (
    SentenceTransformerEmbedder,
)

texts = ["Paris is the capital of France.", "The Nile is a river in Africa."]
questions = [
    {
        "question": "What is the capital of France?",
        "ground_truth": "Paris",
        "ground_truth_contexts": [texts[0]],
    }
]


async def main() -> None:
    vectors = await SentenceTransformerEmbedder(model="all-MiniLM-L6-v2").embed(texts)
    db = await lancedb.connect_async("./data/lancedb")
    await db.create_table(
        "docs",
        [
            {"id": str(i), "content": text, "vector": vector}
            for i, (text, vector) in enumerate(zip(texts, vectors, strict=True))
        ],
    )
    Path("data/questions.json").write_text(json.dumps(questions), encoding="utf-8")


asyncio.run(main())
```

```bash
python build_table.py
```

## Step 3 — Configure

Run `oaeval init` and choose **LanceDB** to start with the folder and table
from the example above. Set `uri` and `table` to your existing database and
choose the same embedding model you used to build the index. Run
`oaeval validate config.yaml` to check your configuration and dataset.

The `mock` LLM needs no API key. Swap it for a real one to score the answers too.

```yaml title="config.yaml"
dataset:
  path: data/questions.json

llm:
  provider: mock
  model: mock

retriever:
  provider: lancedb
  settings:
    uri: ./data/lancedb
    table: docs
    # metric: cosine          # cosine | l2 | dot
    # content_column: content
    # vector_column: vector
    # id_column: id
  embedder:
    provider: sentence_transformers
    model: all-MiniLM-L6-v2

metrics:
  retrieval:
    - context_precision
    - context_recall
    - mrr
```

## Step 4 — Run

```bash
oaeval run config.yaml
```

## Python SDK example

This uses the table and dataset from step 2.

```python title="eval_lancedb.py"
import asyncio

from openagent_eval.config.models import Config, EmbedderConfig, RetrieverConfig
from openagent_eval.core.engine import Engine
from openagent_eval.datasets.factory import load_dataset

config = Config(
    dataset={"path": "data/questions.json"},
    llm={"provider": "mock", "model": "mock"},
    retriever=RetrieverConfig(
        provider="lancedb",
        settings={"uri": "./data/lancedb", "table": "docs"},
        embedder=EmbedderConfig(
            provider="sentence_transformers", model="all-MiniLM-L6-v2"
        ),
    ),
    metrics={"retrieval": ["context_precision", "context_recall", "mrr"]},
)


async def main() -> None:
    engine = Engine(config)
    try:
        report = await engine.run(load_dataset(config.dataset))
    finally:
        engine.shutdown()
    print(report.summary["metrics_summary"])


asyncio.run(main())
```

## All configuration options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `uri` | `str` | — | **Required.** Folder that holds the LanceDB database. |
| `table` | `str` | — | **Required.** Table to search. |
| `metric` | `str` | `cosine` | `cosine`, `l2` or `dot`. Case does not matter. |
| `content_column` | `str` | `content` | Column holding the document text. |
| `vector_column` | `str` | `vector` | Column holding the embeddings. |
| `id_column` | `str` | `id` | Column holding the document id. The table may have no such column. |

The other columns of the table are returned as document metadata.

If the table has a vector index, set `metric` to the distance type the index was
built with. With another metric, LanceDB ignores the index and searches every
row, which gives correct results but is slower on a large table.

## Troubleshooting

- **`LanceDB folder not found`** — check `uri`. A relative path starts from the
  folder you run `oaeval` in.
- **`Failed to open LanceDB table`** — check `table`. The message says if the
  table wasn't found.
- **`has no column`** — set `content_column` or `vector_column` to one of the
  columns that the message lists.
- **`LanceDB search failed`** with a dimension mismatch — the embedder isn't the
  model that embedded the documents.
- **The run crashes on an Apple Silicon Mac** — the `sentence_transformers`
  embedder can crash when questions run in parallel. Add `parallel: false` at the
  top level of `config.yaml` to run them one at a time.
- **`ImportError: lancedb`** — run `pip install "openagent-eval[lancedb]"`.

## Related

- Try it in your browser with the
  [LanceDB tutorial notebook](../../examples/lancedb.md).
- Choose an embedder in [../embedders/index.md](../embedders/index.md).
- Want to index documents on each run instead? See [FAISS](faiss.md) or
  [Memory](memory.md).
- Pair with an LLM from [../llm/index.md](../llm/index.md).
