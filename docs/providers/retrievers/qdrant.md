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
| `distance` | `str \| null` | `Cosine` | Match the collection metric. Accepts `Cosine`, `Dot`, `Euclid` and `Manhattan` in any case. |
| `timeout` | `int` | `5` | Qdrant client request timeout in whole seconds; must be greater than zero. |

Set `distance` to the metric of the existing collection. The retriever does
not query the collection for it. An omitted or null setting defaults to
`Cosine`. Unknown values such as `L2` cause a `ProviderError` at initialization.

The `timeout` setting controls the Qdrant client's request timeout, separately
from OpenAgent Eval's per-item evaluation timeout. Increase it for slower
Qdrant deployments or high-latency networks.

`Euclid` and `Manhattan` use `1 / (1 + distance)`. `Cosine` and `Dot` scores
are clamped to `[0, 1]`.

## Closing the client

When you create a Qdrant retriever directly in a long-lived SDK process, call
`close()` when you are finished so the underlying HTTP/gRPC resources are
released. The method is safe to call more than once and does not require a
retrieval to have been performed.

```python
retriever = QdrantRetriever(collection_name="my_docs", embedder=my_embedder)
try:
    documents = asyncio.run(retriever.retrieve("example query"))
finally:
    retriever.close()
```

## Troubleshooting

- **`ProviderConnectionError: embedder is required`** — add `retriever.embedder`.
- **Connection failed** — verify `url` and `api_key` (Cloud).

## Related

- Choose an embedder in [../embedders/index.md](../embedders/index.md).
- Pair with an LLM from [../llm/index.md](../llm/index.md).
