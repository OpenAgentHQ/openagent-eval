<div align="center">

<!-- Social-card PNG (1280x640) also available at ./docs/assets/banner.png -->
![OpenAgent Eval — pytest-level simplicity for AI evaluation](./docs/assets/banner.svg)

**The open-source evaluation framework for RAG systems and AI Agents.**

[![PyPI Version](https://img.shields.io/pypi/v/openagent-eval?color=blue&logo=pypi&logoColor=white)](https://pypi.org/project/openagent-eval/)
[![Python Versions](https://img.shields.io/pypi/pyversions/openagent-eval?logo=python&logoColor=white)](https://pypi.org/project/openagent-eval/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Downloads](https://static.pepy.tech/personalized-badge/openagent-eval?period=total&units=INTERNATIONAL_SYSTEM&left_color=grey&right_color=green&left_text=downloads)](https://pepy.tech/projects/openagent-eval)
[![Code Style](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://docs.astral.sh/ruff/)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)
[![Discord](https://img.shields.io/badge/Discord-Join%20Community-5865F2?logo=discord&logoColor=white)](https://discord.gg/M62QZ7YwPV)
[![GitHub Stars](https://img.shields.io/github/stars/OpenAgentHQ/openagent-eval?style=social)](https://github.com/OpenAgentHQ/openagent-eval/stargazers)
[![Forks](https://img.shields.io/github/forks/OpenAgentHQ/openagent-eval?style=social)](https://github.com/OpenAgentHQ/openagent-eval/network/members)
[![Contributors](https://img.shields.io/github/contributors/OpenAgentHQ/openagent-eval?style=social)](https://github.com/OpenAgentHQ/openagent-eval/graphs/contributors)
[![Issues](https://img.shields.io/github/issues/OpenAgentHQ/openagent-eval)](https://github.com/OpenAgentHQ/openagent-eval/issues)

Local-first. Framework-agnostic. Developer-friendly.

[Getting Started](#installation) · [Documentation](https://openagenthq.github.io/openagent-eval/) · [Contributing](#contributing--community)

</div>

---

## Why OpenAgent Eval?

Evaluating RAG systems shouldn't require a PhD or a cloud account. OpenAgent Eval brings **pytest-level simplicity** to AI evaluation — run from your terminal, get actionable insights, and ship with confidence.

- **Local-first** — No cloud services, dashboards, or authentication required
- **Framework-agnostic** — Works with LangChain, LlamaIndex, or any custom RAG pipeline
- **22 built-in metrics** — Retrieval, generation, safety, agent tool calls, performance, and cost
- **Plugin-based** — Extend with custom metrics, providers, and report generators
- **Production-ready** — Corpus auditing, failure diagnosis, and synthetic test data generation

---

## Installation

Requires Python 3.11 or later.

```bash
pip install openagent-eval
```

To upgrade to the latest release, run `pip install --upgrade openagent-eval`, then check it with `oaeval --version`.

The `evaluation` and `all` extras don't install Ragas. Its
dependency tree includes packages with unresolved advisories. The optional
adapter is still available to environments that already provide Ragas.
The adapter works with Ragas 0.4. Without Ragas, the `nli` and `evaluation`
extras let faithfulness check each claim and answer relevancy compare the meaning
of the question and answer. An answer that only repeats the question can still
score high on relevancy. A correct answer whose wording differs from the question
can score low, such as a short answer, a list of steps or an explanation: in our
checks "No." scored 0.11, a list of three steps 0.29 and a 34-word explanation 0.38.
Try thresholds on answers you know are good. The 0.5 in our docs is only an example.
Without Ragas or these extras, both metrics use word overlap. Check the scoring
method before comparing results across environments.

Two optional scorers need their own install:

- `pip install openagent-eval "deepeval>=4.2"` lets `hallucination` use DeepEval,
  which needs an OpenAI key. Use an environment without the `evaluation`, `nli` and
  `all` extras: DeepEval and `transformers` need different versions of `click`.
- `pip install bert-score` lets `bertscore` use BERTScore, which downloads a
  1.4 GB model on first use.

Reports keep questions and answers in local history. Rendered exports honor
`report.include_examples`. Configuration snapshots omit API keys, cache URLs
and free-form provider settings except numeric retrieval depth (`k`). Review
older history files and dataset content before sharing them.

### Docker

The image includes the OpenAI, Anthropic, Gemini and Groq clients and the BM25 retriever. Run it from the folder with your config and dataset:

```bash
docker run --rm -v "$PWD:/work" -w /work -e GROQ_API_KEY \
  ghcr.io/openagenthq/openagent-eval:latest run config.yaml
```

`latest` follows the `main` branch. For a fixed version, use a release tag such as `2.0.0`.

### Development

```bash
git clone https://github.com/OpenAgentHQ/openagent-eval.git
cd openagent-eval
uv sync --extra corpus --extra bm25
```

---

## What's New in 2.0.0

Released on 29 December 2026.

- **MCP server** — `oaeval mcp` lets assistants such as Claude Code run your evaluations, explain failures and compare runs. See the [MCP server guide](docs/mcp.md).
- **Only the metrics you name** — naming any metric group in a config now turns off the groups you leave out. This is a breaking change.
- **More accurate diagnosis** — `oaeval diagnose` blames failed model calls on the model, warns when scores are missing, and no longer calls a run healthy when it isn't.
- **Retriever fixes** — `chroma` gives the closest match the highest score, `pgvector` L2 scores stay distinct, and local retrievers accept integer document ids.

**Upgrading from 1.x?** If your config has a `metrics` section, name every group you want to keep. These are the defaults:

```yaml
metrics:
  retrieval: [context_precision, context_recall, mrr]
  generation: [faithfulness, answer_relevancy]
  performance: [latency]
  cost: [token_count]
```

The [changelog](CHANGELOG.md) has the full list of changes.

**New in 1.1.2:** API keys no longer appear in error messages, logs or saved reports. If you used an older version, search old reports and logs for `Illegal header value` and replace any key you find.

---

## Try It in 60 Seconds — No API Key Needed

The built-in mock providers run a complete evaluation locally, without network calls or credentials. Copy and paste this block after installing `openagent-eval`:

```bash
cat > quickstart-dataset.json <<'JSON'
[
  {
    "question": "What is retrieval-augmented generation?",
    "ground_truth": "RAG combines retrieval with generation.",
    "ground_truth_contexts": ["RAG combines retrieval with generation."]
  }
]
JSON

cat > quickstart.yaml <<'YAML'
dataset:
  path: quickstart-dataset.json
llm:
  provider: mock
  model: mock-model
retriever:
  provider: mock
metrics:
  retrieval: [context_precision]
  generation: [exact_match]
  performance: [latency]
  cost: [token_count]
report:
  output: terminal
YAML

oaeval run quickstart.yaml
```

This uses deterministic offline stand-ins so you can verify the full dataset → retrieval → generation → metrics → report flow before configuring a real model or vector store.

When you list any group under `metrics`, only the groups you name run. For example, `metrics: {retrieval: [recall_at_k]}` skips generation, performance, cost, and agent metrics. Omit `metrics` or use `metrics: {}` to keep the defaults. A group set to `[]` counts as explicitly listed. Unknown group names are rejected, and `oaeval validate` and `oaeval test` require at least one configured metric. If no metrics are selected after applying `--metrics`, `oaeval run` warns before execution and continues without scoring. Update any test thresholds that depend on metrics you omit.

---

## Use it from a coding assistant

`oaeval mcp` starts a local MCP server, so assistants such as Claude Code or Cursor can run your evaluations, explain failures and check whether a change helped.

```bash
pip install "openagent-eval[mcp]"
claude mcp add openagent-eval -- oaeval mcp --project-dir /path/to/project
```

See the [MCP server guide](docs/mcp.md) for other clients, limits and what data is shared.

---

## Quick Start

### 1. Initialize Configuration

```bash
oaeval init --interactive
```

![oaeval init --interactive wizard demo](docs/assets/oaeval-init-demo.gif)

The wizard walks you through your dataset path, LLM provider and model, retriever, metric preset, and report format, then writes a ready-to-run `config.yaml`.

### 2. Validate Configuration

```bash
oaeval validate config.yaml
```

### 3. Run Evaluation

```bash
oaeval run config.yaml
```

### 4. View Results

```bash
oaeval report latest
```

---

## Contributing & Community

OpenAgent Eval is community-built and welcomes contributors of every experience level. If you've used the tool, you already know something worth sharing — a bug, a rough edge in the docs, or a metric you wish existed.

**Ways to help:**

- **Code** — pick up a [good first issue](https://github.com/OpenAgentHQ/openagent-eval/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) or something labeled [help wanted](https://github.com/OpenAgentHQ/openagent-eval/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22), fix a bug, or add a metric or provider.
- **Docs** — clarify a guide, fix a typo, or expand the [documentation](https://openagenthq.github.io/openagent-eval/).
- **Bug reports** — hit something unexpected? [Open an issue](https://github.com/OpenAgentHQ/openagent-eval/issues/new/choose) with steps to reproduce.
- **Tutorials & examples** — show how you use OpenAgent Eval by adding to [`examples/`](examples/).

**Getting started:**

1. Fork the repository and create a feature branch (`git checkout -b feature/your-change`)
2. Make your change and add tests where it makes sense
3. Run the checks (`uv run pytest` and `uv run ruff check .`)
4. Open a pull request

New to the project? [CONTRIBUTING.md](CONTRIBUTING.md) walks through setup, the development workflow, and coding conventions in detail.

**Where to connect:**

- [Discord — Bityodha Developers](https://discord.gg/M62QZ7YwPV) — connect with fellow developers, discuss AI evaluation and RAG, share ideas, and collaborate on open-source projects
- [GitHub Discussions](https://github.com/OpenAgentHQ/openagent-eval/discussions) — ask questions, share ideas, and show what you built
- [GitHub Issues](https://github.com/OpenAgentHQ/openagent-eval/issues) — bug reports and feature requests
- [Documentation](https://openagenthq.github.io/openagent-eval/) — guides and API reference
- [Changelog](CHANGELOG.md) — release history

---

## Contributors

Thank you to everyone who has contributed to OpenAgent Eval:

<table>
  <tr>
    <td align="center" width="16%"><a href="https://github.com/himanshu231204"><img src="https://avatars.githubusercontent.com/u/145797211?s=80&amp;v=4" width="80" height="80" alt="Himanshu Kumar"><br><sub><b>Himanshu Kumar</b></sub></a></td>
    <td align="center" width="16%"><a href="https://github.com/Nitjsefnie"><img src="https://avatars.githubusercontent.com/u/75166987?s=80&amp;v=4" width="80" height="80" alt="Peter Z"><br><sub><b>Peter Z</b></sub></a></td>
    <td align="center" width="16%"><a href="https://github.com/Muzaqil555"><img src="https://avatars.githubusercontent.com/u/229985354?s=80&amp;v=4" width="80" height="80" alt="Muzaqil Hesenli"><br><sub><b>Muzaqil Hesenli</b></sub></a></td>
    <td align="center" width="16%"><a href="https://github.com/bityodha"><img src="https://avatars.githubusercontent.com/u/268009065?s=80&amp;v=4" width="80" height="80" alt="bityodha"><br><sub><b>bityodha</b></sub></a></td>
    <td align="center" width="16%"><a href="https://github.com/PrinceThummar011"><img src="https://avatars.githubusercontent.com/u/162042308?s=80&amp;v=4" width="80" height="80" alt="Prince"><br><sub><b>Prince</b></sub></a></td>
    <td align="center" width="16%"><a href="https://github.com/adhabnr-ux"><img src="https://avatars.githubusercontent.com/u/237905827?s=80&amp;v=4" width="80" height="80" alt="adhabnr-ux"><br><sub><b>adhabnr-ux</b></sub></a></td>
  </tr>
  <tr>
    <td align="center" width="16%"><a href="https://github.com/syf2211"><img src="https://avatars.githubusercontent.com/u/132282304?s=80&amp;v=4" width="80" height="80" alt="Yuefeng Shi"><br><sub><b>Yuefeng Shi</b></sub></a></td>
    <td align="center" width="16%"><a href="https://github.com/TraceAndTinker"><img src="https://avatars.githubusercontent.com/u/365257370?s=80&amp;v=4" width="80" height="80" alt="TraceAndTinker"><br><sub><b>TraceAndTinker</b></sub></a></td>
    <td align="center" width="16%"><a href="https://github.com/Nithin00614"><img src="https://avatars.githubusercontent.com/u/213304641?s=80&amp;v=4" width="80" height="80" alt="Nithin Gowda"><br><sub><b>Nithin Gowda</b></sub></a></td>
    <td align="center" width="16%"><a href="https://github.com/aryanahmad"><img src="https://avatars.githubusercontent.com/u/42189987?s=80&amp;v=4" width="80" height="80" alt="Aryan Ahmad"><br><sub><b>Aryan Ahmad</b></sub></a></td>
    <td align="center" width="16%"><a href="https://github.com/devhub02"><img src="https://avatars.githubusercontent.com/u/307463489?s=80&amp;v=4" width="80" height="80" alt="Devendra Kumar"><br><sub><b>Devendra Kumar</b></sub></a></td>
    <td align="center" width="16%"><a href="https://github.com/mahsudbekyuldoshev"><img src="https://avatars.githubusercontent.com/u/284947864?s=80&amp;v=4" width="80" height="80" alt="Mahsudbek Yuldoshev"><br><sub><b>Mahsudbek Yuldoshev</b></sub></a></td>
  </tr>
  <tr>
    <td align="center" width="16%"><a href="https://github.com/aryansinha1908"><img src="https://avatars.githubusercontent.com/u/90175339?s=80&amp;v=4" width="80" height="80" alt="AryanSinha"><br><sub><b>AryanSinha</b></sub></a></td>
    <td align="center" width="16%"><a href="https://github.com/hkJerryLeung"><img src="https://avatars.githubusercontent.com/u/126152194?s=80&amp;v=4" width="80" height="80" alt="Jerry Leung"><br><sub><b>Jerry Leung</b></sub></a></td>
    <td align="center" width="16%"><a href="https://github.com/Sanjays2402"><img src="https://avatars.githubusercontent.com/u/51058514?s=80&amp;v=4" width="80" height="80" alt="Sanjay Santhanam"><br><sub><b>Sanjay Santhanam</b></sub></a></td>
    <td align="center" width="16%"><a href="https://github.com/Hemanath400"><img src="https://avatars.githubusercontent.com/u/113767007?s=80&amp;v=4" width="80" height="80" alt="Hemanath"><br><sub><b>Hemanath</b></sub></a></td>
    <td align="center" width="16%"><a href="https://github.com/xianjianlf2"><img src="https://avatars.githubusercontent.com/u/53885024?s=80&amp;v=4" width="80" height="80" alt="Mark Xian"><br><sub><b>Mark Xian</b></sub></a></td>
    <td align="center" width="16%"><a href="https://github.com/Nithyaviswak"><img src="https://avatars.githubusercontent.com/u/167170837?s=80&amp;v=4" width="80" height="80" alt="Nithyanandachari R"><br><sub><b>Nithyanandachari R</b></sub></a></td>
  </tr>
  <tr>
    <td align="center" width="16%"><a href="https://github.com/lesbass"><img src="https://avatars.githubusercontent.com/u/23306152?s=80&amp;v=4" width="80" height="80" alt="Stefano M."><br><sub><b>Stefano M.</b></sub></a></td>
    <td align="center" width="16%"><a href="https://github.com/aayushi-sing"><img src="https://avatars.githubusercontent.com/u/147717676?s=80&amp;v=4" width="80" height="80" alt="Aayushi Singh"><br><sub><b>Aayushi Singh</b></sub></a></td>
    <td align="center" width="16%"><a href="https://github.com/priyanshu250808"><img src="https://avatars.githubusercontent.com/u/312170076?s=80&amp;v=4" width="80" height="80" alt="Priyanshu Kumar"><br><sub><b>Priyanshu Kumar</b></sub></a></td>
    <td align="center" width="16%"><a href="https://github.com/1-gokul"><img src="https://avatars.githubusercontent.com/u/188916947?s=80&amp;v=4" width="80" height="80" alt="Gokul Prasad"><br><sub><b>Gokul Prasad</b></sub></a></td>
    <td align="center" width="16%"><a href="https://github.com/GourabNexus"><img src="https://avatars.githubusercontent.com/u/205306822?s=80&amp;v=4" width="80" height="80" alt="GourabNexus"><br><sub><b>GourabNexus</b></sub></a></td>
    <td align="center" width="16%"><a href="https://github.com/kkkhs"><img src="https://avatars.githubusercontent.com/u/141250392?s=80&amp;v=4" width="80" height="80" alt="Huangshuo Kuang"><br><sub><b>Huangshuo Kuang</b></sub></a></td>
  </tr>
  <tr>
    <td align="center" width="16%"><a href="https://github.com/Nandaninaulaa"><img src="https://avatars.githubusercontent.com/u/159722679?s=80&amp;v=4" width="80" height="80" alt="Nandani Naula"><br><sub><b>Nandani Naula</b></sub></a></td>
    <td align="center" width="16%"><a href="https://github.com/SiddardhaShayini"><img src="https://avatars.githubusercontent.com/u/176145957?s=80&amp;v=4" width="80" height="80" alt="Siddardha Shayini"><br><sub><b>Siddardha Shayini</b></sub></a></td>
    <td align="center" width="16%"><a href="https://github.com/Silvren"><img src="https://avatars.githubusercontent.com/u/237023679?s=80&amp;v=4" width="80" height="80" alt="Silvren"><br><sub><b>Silvren</b></sub></a></td>
    <td align="center" width="16%"><a href="https://github.com/sweetytweety2406-wq"><img src="https://avatars.githubusercontent.com/u/252781062?s=80&amp;v=4" width="80" height="80" alt="Sweety M"><br><sub><b>Sweety M</b></sub></a></td>
    <td align="center" width="16%"><a href="https://github.com/nwinkelman2"><img src="https://avatars.githubusercontent.com/u/300634589?s=80&amp;v=4" width="80" height="80" alt="Noah Winkelman"><br><sub><b>Noah Winkelman</b></sub></a></td>
    <td align="center" width="16%"><a href="https://github.com/dantebo3010"><img src="https://avatars.githubusercontent.com/u/307646199?s=80&amp;v=4" width="80" height="80" alt="dantebo3010"><br><sub><b>dantebo3010</b></sub></a></td>
  </tr>
  <tr>
    <td align="center" width="16%"><a href="https://github.com/PatrikPavlin"><img src="https://avatars.githubusercontent.com/u/63707057?s=80&amp;v=4" width="80" height="80" alt="Patrik Pavlin"><br><sub><b>Patrik Pavlin</b></sub></a></td>
    <td align="center" width="16%"><a href="https://github.com/srimon12"><img src="https://avatars.githubusercontent.com/u/33979603?s=80&amp;v=4" width="80" height="80" alt="Srimon Danguria"><br><sub><b>Srimon Danguria</b></sub></a></td>
    <td align="center" width="16%"><a href="https://github.com/jay23606"><img src="https://avatars.githubusercontent.com/u/4602056?s=80&amp;v=4" width="80" height="80" alt="Jay"><br><sub><b>Jay</b></sub></a></td>
    <td align="center" width="16%"><a href="https://github.com/Pybsama"><img src="https://avatars.githubusercontent.com/u/294532706?s=80&amp;v=4" width="80" height="80" alt="sama Pyb"><br><sub><b>sama Pyb</b></sub></a></td>
    <td align="center" width="16%"><a href="https://github.com/SpringYearn"><img src="https://avatars.githubusercontent.com/u/252798433?s=80&amp;v=4" width="80" height="80" alt="SpringYearn"><br><sub><b>SpringYearn</b></sub></a></td>
    <td align="center" width="16%"><a href="https://github.com/Harshit-2118"><img src="https://avatars.githubusercontent.com/u/70027602?s=80&amp;v=4" width="80" height="80" alt="Harshit-2118"><br><sub><b>Harshit-2118</b></sub></a></td>
  </tr>
  <tr>
    <td align="center" width="16%"><a href="https://github.com/iyuzhang"><img src="https://avatars.githubusercontent.com/u/17938626?s=80&amp;v=4" width="80" height="80" alt="iyuzhang"><br><sub><b>iyuzhang</b></sub></a></td>
    <td align="center" width="16%"><a href="https://github.com/Ranjan-R-2001"><img src="https://avatars.githubusercontent.com/u/173443066?s=80&amp;v=4" width="80" height="80" alt="ranjan"><br><sub><b>ranjan</b></sub></a></td>
    <td align="center" width="16%"><a href="https://github.com/Nabeel-Ahmad07"><img src="https://avatars.githubusercontent.com/u/152245868?s=80&amp;v=4" width="80" height="80" alt="Nabeel Ahmad Kayani"><br><sub><b>Nabeel Ahmad Kayani</b></sub></a></td>
    <td align="center" width="16%"><a href="https://github.com/MuhammadWaqas5775"><img src="https://avatars.githubusercontent.com/u/219977170?s=80&amp;v=4" width="80" height="80" alt="MuhammadWaqas5775"><br><sub><b>MuhammadWaqas5775</b></sub></a></td>
    <td align="center" width="16%"><a href="https://github.com/kakashsunny"><img src="https://avatars.githubusercontent.com/u/220828611?s=80&amp;v=4" width="80" height="80" alt="K AKASH"><br><sub><b>K AKASH</b></sub></a></td>
    <td align="center" width="16%"><a href="https://github.com/Song-d-s"><img src="https://avatars.githubusercontent.com/u/110221789?s=80&amp;v=4" width="80" height="80" alt="Dansaem Song"><br><sub><b>Dansaem Song</b></sub></a></td>
  </tr>
  <tr>
    <td align="center" width="16%"><a href="https://github.com/PHJ2000"><img src="https://avatars.githubusercontent.com/u/105151063?s=80&amp;v=4" width="80" height="80" alt="박재홍"><br><sub><b>박재홍</b></sub></a></td>
    <td align="center" width="16%"><a href="https://github.com/llllixin"><img src="https://avatars.githubusercontent.com/u/143795088?s=80&amp;v=4" width="80" height="80" alt="LI JIAXIN"><br><sub><b>LI JIAXIN</b></sub></a></td>
  </tr>
</table>

Thanks also to **Muhamed Fazal PS**, whose GitHub profile is no longer available.

Contributed but not listed? Open a pull request to add yourself.

---

## Features

| Feature | Description |
|---------|-------------|
| **CLI + SDK** | Use via command line or import as a Python library |
| **Beautiful Reports** | Terminal, Markdown, HTML, and JSON output formats |
| **Failure Analysis** | Identify why evaluations fail, not just that they failed |
| **Corpus Health Auditor** | Detect contradictions, staleness, and duplicates before evaluation |
| **LLM-as-Judge Metrics** | Score answers on your own criteria with an LLM; faithfulness uses an NLI model and relevancy uses embeddings |
| **Component Diagnosis** | Blame attribution — retrieval vs generation vs chunking |
| **Synthetic Test Data** | Auto-generate test cases from your knowledge base |

---

## Evaluation Metrics

<details>
<summary><strong>Retrieval Metrics</strong></summary>

- Context Precision & Recall
- Precision@K & Recall@K
- Hit Rate
- Mean Reciprocal Rank (MRR)
- Normalized Discounted Cumulative Gain (NDCG)

</details>

<details>
<summary><strong>Generation Metrics</strong></summary>

- Faithfulness (NLI-based)
- Answer Relevancy (embedding-based)
- Hallucination Detection
- Semantic Similarity
- Exact Match & F1 Score
- BLEU & ROUGE
- BERTScore
- Safety
- Schema Conformance (JSON output)
- LLM-as-Judge (custom criteria, set up from Python)

</details>

<details>
<summary><strong>Agent Metrics</strong></summary>

- Tool Call Correctness

</details>

<details>
<summary><strong>Performance & Cost</strong></summary>

- Latency tracking (embedding, retrieval, LLM stages)
- Token counting (prompt, completion, total)
- Per-model USD cost estimation via `openagent_eval.providers.pricing` (`cost_estimate` metric and per-run report totals)

</details>

---

## Supported Providers

**LLM Providers:** OpenAI · Anthropic · Google Gemini · Groq · OpenRouter · Ollama

**Retriever Providers:** Chroma · Qdrant · Pinecone · Weaviate · FAISS · pgvector · Elasticsearch · LanceDB · BM25 · In-memory · HTTP

---

## CLI Reference

| Command | Description |
|---------|-------------|
| `oaeval init` | Create configuration file (interactive wizard) |
| `oaeval run <config>` | Run evaluation pipeline |
| `oaeval test <config> --threshold faithfulness:gte:0.8` | Run an evaluation as a CI check that fails below a score |
| `oaeval report <id>` | View evaluation reports |
| `oaeval compare <a> <b>` | Compare two experiments |
| `oaeval list` | List previous evaluations |
| `oaeval history <metric>` | Show a metric's scores across saved runs |
| `oaeval delete <id>` | Delete a saved evaluation |
| `oaeval validate <config>` | Validate configuration |
| `oaeval doctor` | Check environment and dependencies |
| `oaeval audit <path>` | Audit corpus health |
| `oaeval diagnose <report.json>` | Diagnose failures and attribute blame |
| `oaeval synth --corpus <path>` | Generate synthetic test cases |
| `oaeval benchmark` | Preview and submit opt-in community benchmarks |

---

## SDK Usage

```python
import asyncio

from openagent_eval.config import load_config
from openagent_eval.core import Engine
from openagent_eval.datasets.factory import load_dataset

config = load_config("config.yaml")
dataset = load_dataset(config.dataset)
report = asyncio.run(Engine(config).run(dataset))

print(report.summary)
```

---

## Project Structure

```
openagent-eval/
├── openagent_eval/
│   ├── cli/              # CLI commands (Typer)
│   ├── config/           # Configuration system (Pydantic)
│   ├── core/             # Core orchestration engine
│   ├── metrics/          # 22 built-in evaluation metrics
│   ├── providers/        # LLM & Retriever adapters
│   ├── corpus/           # Corpus Health Auditor
│   ├── diagnosis/        # Component Diagnosis
│   ├── synthesis/        # Synthetic Test Data
│   ├── reports/          # Report generators
│   └── plugins/          # Plugin system
├── tests/                # Test suite
├── docs/                 # Documentation
└── examples/             # Tutorials and examples
```

---

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for details.

---

<div align="center">

**Built with care by the [OpenAgentHQ](https://github.com/OpenAgentHQ) community.**

</div>
