# Ollama embeddings

Ollama generates dense text vectors through a local server. Use it when you
already run Ollama and want local embeddings without installing
sentence-transformers or PyTorch in the evaluation environment.

## Prerequisites

[Install Ollama](https://ollama.com/download), start its server, and pull your
embedding model:

```bash
ollama pull nomic-embed-text
```

The adapter uses `httpx`, already included in OpenAgent Eval, and requires no
API key for a local server. The server must support
[`POST /api/embed`](https://docs.ollama.com/api/embed).

## Configuration

```yaml title="config.yaml"
retriever:
  provider: memory
  settings:
    documents_path: data/corpus.json
  embedder:
    provider: ollama
    model: nomic-embed-text
    settings:
      base_url: http://localhost:11434
      batch_size: 32
      timeout: 120
```

Install NumPy separately if using the memory retriever. If connecting to an
existing vector store, choose the same embedding model that was used to index
its documents.

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `model` | `str` | `nomic-embed-text` | Ollama embedding model identifier. |
| `settings.base_url` | `str` | `http://localhost:11434` | Local Ollama server URL; must not contain a query or fragment. |
| `settings.batch_size` | `int` | `32` | Maximum texts in one request. Must be positive. |
| `settings.timeout` | `float` | `120` | Request timeout in seconds. Must be positive. |

## Python SDK

```python
import asyncio
from openagent_eval.providers.embedders import OllamaEmbedder


async def main():
    embedder = OllamaEmbedder(model="nomic-embed-text")
    vectors = await embedder.embed(["What is RAG?", "What is semantic search?"])
    query_vector = await embedder.embed_query("How does retrieval work?")
    print(len(vectors), len(query_vector))


asyncio.run(main())
```

The adapter preserves input order and learns the vector dimension from the
first successful response. An empty input returns an empty list without a
server request.

## Troubleshooting

- **Connection error:** Check that Ollama is running and the configured
  server URL is reachable.
- **HTTP 404:** Pull the specified embedding model and verify your Ollama
  version supports the embed endpoint.
- **Inconsistent embedding dimensions:** Use the same model for indexing and
  querying; check that all server responses have the expected vector length.

## Related

- [Embedders](index.md)
- [Ollama LLM provider](../llm/ollama.md)
- [Memory retriever](../retrievers/memory.md)
