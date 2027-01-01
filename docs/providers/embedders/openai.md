# OpenAI embeddings

Use `openai` to search an index built with OpenAI embeddings. Match the model
**and** vector size used to build the index. Two models can produce vectors of
the same size that do not work together.

## Install and configure

Install the provider SDKs and NumPy for this in-memory example.

```sh
pip install 'openagent-eval[providers]' numpy
```

Set `OPENAI_API_KEY` in the environment. Keep the key out of the YAML.
The [memory retriever](../retrievers/memory.md) sends both documents and
queries to the embeddings API. A retriever searching a prebuilt index only
needs to embed the query. API charges can apply.

Validation leaves retriever plugins unloaded. If a plugin accepts an embedder,
the factory checks for the key and SDK when it builds the retriever. A plugin
that ignores the embedder needs neither.

## Try a retrieval evaluation

Save these two files in the same directory. The mock LLM keeps the example
focused on retrieval. The embedder still calls OpenAI.

```json title="questions.json"
[
  {
    "question": "When can I return an item?",
    "ground_truth_contexts": ["Returns are accepted within 30 days."]
  }
]
```

```yaml title="config.yaml"
dataset:
  path: questions.json
llm:
  provider: mock
  model: mock
retriever:
  provider: memory
  settings:
    documents:
      - content: "Shipping takes three days."
      - content: "Returns are accepted within 30 days."
  embedder:
    provider: openai
    model: text-embedding-3-small
    settings:
      dimensions: 512
metrics:
  retrieval: [mrr]
```

```sh
oaeval validate config.yaml
oaeval run config.yaml
```

The model defaults to `text-embedding-3-small`. Omit `settings.dimensions` to
use the model's native width. Set it to a positive integer only for
[models that support shorter vectors](https://developers.openai.com/api/reference/resources/embeddings/methods/create).

## Python example

```python
import asyncio

from openagent_eval.providers.embedders import OpenAIEmbedder


async def main() -> None:
    embedder = OpenAIEmbedder(model="text-embedding-3-small", dimensions=512)
    documents = await embedder.embed(["Shipping takes three days.", "Returns take a week."])
    query = await embedder.embed_query("How long is shipping?")
    print(len(documents), len(query))  # 2 512


asyncio.run(main())
```

Each non-empty input gets one vector in input order. The embedder splits long
lists into batches. It does not truncate individual texts. Split documents
that exceed the model's input limit before indexing.
