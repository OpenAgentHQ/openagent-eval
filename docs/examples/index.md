# Examples

Worked examples showing how to use OpenAgent Eval in practice. Each tutorial is a
runnable Jupyter notebook in the
[`examples/`](https://github.com/OpenAgentHQ/openagent-eval/tree/main/examples)
directory of the repository.

| Tutorial | What it covers | Run it |
|----------|----------------|--------|
| [Colab Quickstart](colab.md) | Zero-setup, end-to-end evaluation that runs in the browser — no API keys required | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/OpenAgentHQ/openagent-eval/blob/main/examples/openagent_eval_colab_tutorial.ipynb) |
| [Local RAG lab](rag-lab.md) | Compare a real CPU model through the SDK and CLI with no API keys | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/OpenAgentHQ/openagent-eval/blob/main/examples/rag_lab_beginner.ipynb) |
| [RAG Evaluation](rag.md) | A complete RAG pipeline scored with all 18 retrieval, generation, performance and cost metrics | Local Jupyter |
| [Corpus Health Auditor](corpus.md) | Corpus health checks (staleness, duplicates, coverage, contradiction), failure diagnosis and synthetic test-case generation | Local Jupyter |
| [LanceDB Retriever](lancedb.md) | Build a LanceDB table, search it and score the retrieval — no API keys required | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/OpenAgentHQ/openagent-eval/blob/main/examples/lancedb_retriever_tutorial.ipynb) |

## Running the notebooks locally

```bash
pip install openagent-eval jupyter
git clone https://github.com/OpenAgentHQ/openagent-eval
cd openagent-eval/examples
jupyter notebook
```

The [Colab Quickstart](colab.md) needs no local setup at all — open it directly in
your browser.

## Legal benchmark

[`examples/legal-benchmark/`](https://github.com/OpenAgentHQ/openagent-eval/tree/main/examples/legal-benchmark)
has 124 questions over 25 real contracts, with expert-labelled answers. Use it to
compare retrievers on legal text, offline and without an API key:

```bash
oaeval run examples/legal-benchmark/config.yaml
oaeval report latest   # show the scores
```

## More examples

For copy-paste snippets covering common workflows, see the
[Quickstart](../quickstart.md). The
[`scripts/`](https://github.com/OpenAgentHQ/openagent-eval/tree/main/scripts)
directory in the repository holds additional runnable examples.
