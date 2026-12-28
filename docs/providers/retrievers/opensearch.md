# OpenSearch

Use the same OpenSearch index to compare a keyword baseline with vector
retrieval. Each run uses one search mode. The retriever reads existing
documents and leaves the index unchanged.

```bash
pip install "openagent-eval[opensearch]"
```

## Keyword search

Add this block to your evaluation config. The default `lexical` mode sends
a [match query](https://docs.opensearch.org/latest/query-dsl/full-text/match/)
against the `content` field and needs no embedder. Set `content_field` if
your index stores the text under a different top-level field.

```yaml
retriever:
  provider: opensearch
  settings:
    hosts: ["http://localhost:9200"]
    index: docs
    content_field: content
```

For a remote cluster, omit `hosts` and set `OPENSEARCH_HOSTS` to a
comma-separated list of URLs. Explicit hosts take precedence. Use HTTPS
and keep credentials out of the config file. Without either setting,
the client connects to `http://localhost:9200`.

## Vector search

Set `mode: knn` and configure the same embedding model used to index the
documents. The [k-NN query](https://docs.opensearch.org/latest/query-dsl/specialized/k-nn/index/)
requires a `knn_vector` field with the same dimension as the query vector.
The default vector field is `embedding`. This example also requires
`pip install sentence-transformers`.

```yaml
retriever:
  provider: opensearch
  embedder:
    provider: sentence_transformers
    model: all-MiniLM-L6-v2
  settings:
    index: docs
    mode: knn
    vector_field: embedding
```

Run `oaeval run config.yaml` with your dataset and evaluation settings.
Both modes preserve hit order and scale OpenSearch relevance scores to
`[0, 1]` within each result set. Equal scores map to `1.0`. Compare ranks
within a query, since the scale can change between queries.

## Python

```python
import asyncio

from openagent_eval.providers.retrievers import OpenSearchRetriever


async def main():
    retriever = OpenSearchRetriever(index="docs")
    try:
        for doc in await retriever.retrieve("payment limits", k=3):
            print(doc.id, doc.score, doc.content)
    finally:
        await retriever.close()


asyncio.run(main())
```
