# Evaluate a local RAG pipeline in Colab

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/OpenAgentHQ/openagent-eval/blob/main/examples/rag_lab_beginner.ipynb)

Why can a wrong answer earn a high faithfulness score? Follow the evidence from a search result to a model answer, then check every score from Python and the command line.

## Run the lab

1. Open the notebook and select a CPU runtime. Choose **Runtime → Run all**.
2. Allow the public downloads to finish. The notebook installs OpenAgent Eval 2.0.0 in a temporary environment and checks the data and model files against SHA-256 digests. No API key, GPU or Drive mount is needed.
3. Compare the 12 questions at one and three passages per question. Try your own question after the scored run.
4. Download `rag-lab-results.zip` before the runtime disconnects. If your browser blocks the download, use the Colab Files panel.

## What to look for

BM25 searches 272 short passages. FLAN-T5-small generates an answer on CPU. At one passage, the example run scored about 0.87 for word-overlap faithfulness, but only four answers out of twelve matched the reference exactly. Check the Super Bowl answer against the retrieved passage to see why.

The Python SDK lets you inspect predictions as objects. The CLI uses the same model through an [installed provider entry point](../providers/adding-provider.md). For each retrieval depth, the notebook runs these commands in its temporary environment.

```bash
oaeval validate config.yaml
oaeval run config.yaml
oaeval report latest
```

The notebook checks every answer, passage list and score before comparing the averages. These examples illustrate how to debug a pipeline. The sample is too small for ranking models.

Adapted with permission from [Harshit Upadhyay's RAG Lab](https://colab.research.google.com/drive/1xF6IfVGrLqHV1xBMr0AUct5MvncsiAin) ([@Harshit-2118](https://github.com/Harshit-2118)). The selected [SQuAD v1.1](https://rajpurkar.github.io/SQuAD-explorer/) questions and passages by Rajpurkar et al. are reformatted under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Google's FLAN-T5-small runs using [Xenova's ONNX conversion](https://huggingface.co/Xenova/flan-t5-small) under [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0).
