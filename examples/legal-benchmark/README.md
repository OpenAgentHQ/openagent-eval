# Legal benchmark

124 questions about 25 real commercial contracts, for testing how well a RAG
system finds the right clause. The answers are clauses labelled by legal experts
in [CUAD](https://www.atticusprojectai.org/cuad). It runs offline, without an
API key.

## Run it

From the repository root:

```bash
pip install "openagent-eval[bm25]"
oaeval run examples/legal-benchmark/config.yaml
oaeval report latest   # show the scores
```

To compare retrievers, you need version 1.0.0 or later:

```bash
python examples/legal-benchmark/benchmark.py
```

To add a local embedding model, install `sentence-transformers` and run the command
below. The first run downloads the model, so it needs a network connection:

```bash
python examples/legal-benchmark/benchmark.py random bm25 embeddings
```

## Results

Mean scores over all 124 questions, with 5 passages retrieved for each:

| Retriever | hit_rate | context_recall | mrr | ndcg |
|---|---|---|---|---|
| Random passages | 0.01 | 0.00 | 0.00 | 0.00 |
| BM25 keyword search | 0.36 | 0.35 | 0.20 | 0.23 |
| Embeddings (`all-MiniLM-L6-v2`) | 0.61 | 0.58 | 0.37 | 0.42 |

`hit_rate` is the share of questions where a correct passage was in the top 5.
BM25 always finds the right contract here, because the question and every passage
name it. It often picks the wrong clause, because a question such as "How does the
agreement limit a party's liability?" shares few words with the clause itself.

## What's in it

| File | Contents |
|---|---|
| `data/corpus.json` | 756 passages: the full text of 25 contracts, split up |
| `data/qa.json` | 124 questions with the expert-labelled answer and its passages |
| `build_dataset.py` | Rebuilds both files from CUAD |
| `benchmark.py` | Compares retrievers |
| `config.yaml` | Offline `oaeval run` with BM25 |

- **Contracts:** 25 agreements between organizations, including supply,
  licensing, hosting, franchise and joint venture. All are public US securities
  filings.
- **Questions:** up to 5 per contract, across 20 topics such as governing law,
  liability caps, termination, assignment and insurance.
- **Passages:** at most 1,200 characters of contract text, cut at a blank line or
  sentence end where possible. Each starts with the name of its contract.

## Limits

- It tests retrieval. The mock LLM in `config.yaml` doesn't write real answers. To
  test a model too, set a real `llm` provider and add generation metrics.
- A retrieved passage counts only if it is one of the expected passages in full,
  so use `data/corpus.json` as it is. If you split the contracts another way,
  correct results will score as misses.
- Every question has an answer in its contract. Questions a contract doesn't
  answer aren't included, because the retrieval metrics would score them as
  misses.
- CUAD marks the clauses its experts found. Another passage may also help answer a
  question, and it would count as a miss.
- The wording of the questions is ours, not CUAD's. Each question was compared
  with its labelled answer, and pairs that didn't fit are listed in `REJECTED` in
  `build_dataset.py`. No lawyer has reviewed them.
- The contracts are in English and mostly follow US practice.
- This is test data, not legal advice.

## Rebuild it

Download `CUAD_v1.zip` from [Zenodo](https://zenodo.org/records/4595826), unzip it,
and run:

```bash
python examples/legal-benchmark/build_dataset.py path/to/CUAD_v1.json
```

Add `--check` to compare the result with the files here instead of replacing them.

## License and credit

The files in `data/` are adapted from the Contract Understanding Atticus Dataset
(CUAD) v1 by The Atticus Project, used under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). They stay under that
license, not this repository's.

Changes from CUAD: 25 of its 510 contracts were kept, their text was split into
passages with whitespace collapsed and a contract name added, and questions were
written for the labelled clauses. The Atticus Project does not endorse this
dataset. CUAD's authors make no warranty about the license status of the
underlying contracts, which are publicly available from EDGAR.

> Dan Hendrycks, Collin Burns, Anya Chen and Spencer Ball. *CUAD: An
> Expert-Annotated NLP Dataset for Legal Contract Review.* NeurIPS 2021.
> [arXiv:2103.06268](https://arxiv.org/abs/2103.06268)
