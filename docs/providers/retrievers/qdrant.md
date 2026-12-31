# Qdrant

Qdrant is a high-performance vector database (self-hosted or Qdrant Cloud). It
**requires an embedder** because it stores and searches dense vectors you supply.

## When should you use this?

Use it when you already run Qdrant in production or need a scalable vector store.

## Prerequisites

- Install the client:
  ```bash
  pip install "openagent-eval[qdrant]"
  ```
- An embedder (e.g. `sentence_transformers`) — **required**.
- A Qdrant instance (Docker or Cloud).

## Step 1 — Install

```bash
pip install "openagent-eval[qdrant]"
```

## Step 2 — Configure

```yaml title="config.yaml"
retriever:
  provider: qdrant
  settings:
    collection_name: my_docs
    url: http://localhost:6333
    # api_key: <your-qdrant-key>     # for Qdrant Cloud
    distance: Cosine                  # Cosine | Euclid | Dot | Manhattan
    timeout: 30                       # Qdrant request timeout in seconds
  embedder:
    provider: sentence_transformers
    model: all-MiniLM-L6-v2
```

## Step 3 — Run

```bash
oaeval run config.yaml
```

## Python SDK example

```python title="eval_qdrant.py"
import asyncio

from openagent_eval.config.models import Config, RetrieverConfig, EmbedderConfig
from openagent_eval.core.engine import Engine

config = Config(
    dataset={"path": "data/questions.json"},
    llm={"provider": "mock", "model": "mock"},
    retriever=RetrieverConfig(
        provider="qdrant",
        settings={
            "collection_name": "my_docs",
            "url": "http://localhost:6333",
            "distance": "Cosine",
            "timeout": 30,
        },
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
| `collection_name` | `str` | — | **Required.** Qdrant collection. |
| `embedder` | `Embedder` | — | **Required.** Injected automatically from `retriever.embedder`. |
| `url` | `str \| null` | `null` | Qdrant URL; `null` connects to `http://localhost:6333`. |
| `api_key` | `str \| null` | `null` | For Qdrant Cloud. |
| `prefer_grpc` | `bool` | `False` | Use gRPC transport. |
| `vector_name` | `str \| null` | `null` | Exact name of the dense vector to query. Omit for unnamed vectors. |
| `distance` | `str \| null` | `null` | Defaults to cosine for unnamed vectors. Inferred for named vectors. Accepts `Cosine`, `Dot`, `Euclid` and `Manhattan` in any case. |
| `timeout` | `int` | `5` | Qdrant client request timeout in whole seconds; must be greater than zero. |

For an unnamed vector, set `distance` to the collection metric. The retriever
does not fetch collection metadata in this case. An omitted or null setting
defaults to `Cosine`. Unknown values such as `L2` cause a `ProviderError` at
initialization.

The `timeout` setting controls the Qdrant client's request timeout, separately
from OpenAgent Eval's per-item evaluation timeout. Increase it for slower
Qdrant deployments or high-latency networks.

`Euclid` and `Manhattan` use `1 / (1 + distance)`. `Cosine` and `Dot` scores
are clamped to `[0, 1]`.

## Named dense vectors

Set `retriever.settings.vector_name` even if the collection has only one named
vector. For example, to query `text` in a collection with `text` and `image`
vectors, use these settings with the matching text embedder:

```yaml
retriever:
  provider: qdrant
  settings:
    collection_name: my_docs
    vector_name: text
  embedder:
    provider: sentence_transformers
    model: all-MiniLM-L6-v2
```

The retriever passes the exact name as Qdrant's `using` parameter. On the
first query it reads the selected vector's distance from the collection and
caches it for the lifetime of the retriever. Omit `distance` for automatic
selection. A missing name or conflicting explicit distance raises a
`ProviderError` before search. The client needs permission to read collection
metadata. A failed lookup is retried on the next request.

## Troubleshooting

- **`ProviderConnectionError: embedder is required`** — add `retriever.embedder`.
- **Connection failed** — verify `url` and `api_key` (Cloud).

## Related

- Choose an embedder in [../embedders/index.md](../embedders/index.md).
- Pair with an LLM from [../llm/index.md](../llm/index.md).
