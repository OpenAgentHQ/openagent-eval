# LanceDB Retriever Tutorial

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/OpenAgentHQ/openagent-eval/blob/main/examples/lancedb_retriever_tutorial.ipynb)

Build a small [LanceDB](https://docs.lancedb.com) table and evaluate how well the
`lancedb` retriever searches it. LanceDB keeps its data in a local folder, so there is
no server to run, and the notebook needs **no API keys**.

## What you'll learn

- Saving documents and their embeddings in a LanceDB table
- Searching the table with `LanceDBRetriever` and choosing a metric
- Scoring the retrieval with `oaeval run`
- What the errors look like when the path, table or column is wrong
- Using the retriever with your own table

## Run it

- **In the browser:** [open in Google Colab](https://colab.research.google.com/github/OpenAgentHQ/openagent-eval/blob/main/examples/lancedb_retriever_tutorial.ipynb)
  and choose *Runtime → Run all*.
- **Locally:** download
  [`lancedb_retriever_tutorial.ipynb`](https://github.com/OpenAgentHQ/openagent-eval/blob/main/examples/lancedb_retriever_tutorial.ipynb)
  and open it with `jupyter notebook`.

The first cell installs everything. The notebook also downloads a small embedding model
from Hugging Face, so it needs an internet connection.

All the settings are in the [LanceDB guide](../providers/retrievers/lancedb.md).
