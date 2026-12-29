---
hide:
  - navigation
  - toc
title: OpenAgent Eval — The pytest of AI evaluation
---

<section class="oae-hero" aria-label="Hero">
  <div class="oae-hero__copy">
    <a href="https://github.com/OpenAgentHQ/openagent-eval/releases" class="oae-badge">
      <span class="oae-badge__dot" aria-hidden="true"></span>
      <span>v1.1.1 &middot; local-first &middot; apache-2.0</span>
    </a>
    <h1>The pytest of AI <em>evaluation</em></h1>
    <p class="oae-lede">
      Open-source, local-first framework for evaluating RAG systems and AI agents.
      A clean CLI, a typed Python SDK, and a pluggable metric &amp; provider architecture &mdash;
      measure quality the way you test code.
    </p>
    <div class="oae-cta">
      <a href="installation/" class="md-button md-button--primary">Get Started</a>
      <a href="https://github.com/OpenAgentHQ/openagent-eval" class="md-button">View on GitHub</a>
    </div>
    <button type="button" class="wm-copy-pill" data-wm-copy="pip install openagent-eval" aria-label="Copy pip install command">
      <span class="wm-copy-pill__prompt" aria-hidden="true">$</span>
      <span>pip install openagent-eval</span>
      <span class="wm-copy-pill__action">Copy</span>
    </button>
  </div>

  <div class="oae-terminal" data-wm-tabs>
    <div class="oae-terminal__bar">
      <div class="oae-terminal__dots" aria-hidden="true">
        <span class="oae-terminal__dot oae-terminal__dot--red"></span>
        <span class="oae-terminal__dot oae-terminal__dot--amber"></span>
        <span class="oae-terminal__dot oae-terminal__dot--green"></span>
      </div>
      <div class="wm-terminal-tabs" role="tablist" aria-label="Quickstart mode">
        <button type="button" class="wm-terminal-tab is-active" role="tab" id="tab-cli" aria-controls="panel-cli" aria-selected="true">CLI</button>
        <button type="button" class="wm-terminal-tab" role="tab" id="tab-sdk" aria-controls="panel-sdk" aria-selected="false" tabindex="-1">SDK</button>
        <button type="button" class="wm-terminal-tab" role="tab" id="tab-ci" aria-controls="panel-ci" aria-selected="false" tabindex="-1">CI</button>
      </div>
      <span class="oae-terminal__title">oaeval &mdash; zsh</span>
    </div>

    <div class="oae-terminal__panel is-active" id="panel-cli" role="tabpanel" aria-labelledby="tab-cli">
      <pre class="oae-terminal__body"><code><span class="oae-prompt">$</span>pip install openagent-eval
<span class="oae-prompt">$</span>oaeval init
<span class="oae-out">  wrote config.yaml</span>
<span class="oae-prompt">$</span>oaeval run config.yaml
<span class="oae-out">  12 cases · faithfulness, context_recall, latency</span>
<span class="oae-ok"><span class="oae-ok-mark">✓</span> report saved — faithfulness 0.87 · recall 0.92</span></code></pre>
    </div>

    <div class="oae-terminal__panel" id="panel-sdk" role="tabpanel" aria-labelledby="tab-sdk" hidden>
      <pre class="oae-terminal__body"><code><span class="oae-kw">import</span> asyncio
<span class="oae-kw">from</span> openagent_eval.config.models <span class="oae-kw">import</span> Config
<span class="oae-kw">from</span> openagent_eval.core.engine <span class="oae-kw">import</span> Engine
<span class="oae-kw">from</span> openagent_eval.datasets.factory <span class="oae-kw">import</span> load_dataset

config = Config(
    dataset={<span class="oae-str">"path"</span>: <span class="oae-str">"data/questions.json"</span>},
    llm={<span class="oae-str">"provider"</span>: <span class="oae-str">"openai"</span>, <span class="oae-str">"model"</span>: <span class="oae-str">"gpt-4o-mini"</span>},
)
report = asyncio.run(Engine(config).run(load_dataset(config.dataset)))
<span class="oae-ok"><span class="oae-ok-mark">✓</span> print(report.summary)</span></code></pre>
    </div>

    <div class="oae-terminal__panel" id="panel-ci" role="tabpanel" aria-labelledby="tab-ci" hidden>
      <pre class="oae-terminal__body"><code><span class="oae-prompt">$</span>oaeval validate config.yaml
<span class="oae-ok"><span class="oae-ok-mark">✓</span> schema valid · 22 metrics registered</span>
<span class="oae-prompt">$</span>oaeval test config.yaml --threshold faithfulness:gte:0.85
<span class="oae-out">  faithfulness 0.87 · threshold 0.85</span>
<span class="oae-ok"><span class="oae-ok-mark">✓</span> CI gate passed (exit 0)</span></code></pre>
    </div>
  </div>
</section>

<div class="wm-stats" data-wm-reveal>
  <div class="wm-stat">
    <div class="wm-stat__value">14</div>
    <div class="wm-stat__label">CLI commands</div>
  </div>
  <div class="wm-stat">
    <div class="wm-stat__value">22</div>
    <div class="wm-stat__label">Built-in metrics</div>
  </div>
  <div class="wm-stat">
    <div class="wm-stat__value">12</div>
    <div class="wm-stat__label">Retriever providers</div>
  </div>
  <div class="wm-stat">
    <div class="wm-stat__value">7</div>
    <div class="wm-stat__label">LLM providers</div>
  </div>
</div>

---

<div class="oae-section" data-wm-reveal>
  <span class="oae-eyebrow">Why OpenAgent Eval</span>
  <h2>Built like a test runner, designed for AI</h2>
  <p class="oae-section__sub">
    Evaluate prompts, retrievers, and agent trajectories locally with reproducible configs,
    clear failure attribution, and zero vendor lock-in.
  </p>
</div>

<div class="wm-bento" data-wm-reveal>
  <article class="wm-bento__card wm-span-7">
    <span class="wm-bento__eyebrow">01 &middot; Comprehensive Metrics</span>
    <h3 class="wm-bento__title">Score every layer of your RAG &amp; agent stack</h3>
    <p class="wm-bento__desc">
      Retrieval, generation, latency, and cost metrics live in one registry
      (<code>openagent_eval.metrics.METRIC_REGISTRY</code>) with uniform scoring and JSON/HTML/Markdown/terminal output.
    </p>
    <div class="wm-bars" aria-label="Sample evaluation scores">
      <div class="wm-bar-row">
        <span>faithfulness</span>
        <div class="wm-bar-track"><div class="wm-bar-fill" style="width: 87%;"></div></div>
        <span class="wm-bar-val">0.87</span>
      </div>
      <div class="wm-bar-row">
        <span>context_recall</span>
        <div class="wm-bar-track"><div class="wm-bar-fill" style="width: 92%;"></div></div>
        <span class="wm-bar-val">0.92</span>
      </div>
      <div class="wm-bar-row">
        <span>answer_relevancy</span>
        <div class="wm-bar-track"><div class="wm-bar-fill" style="width: 84%;"></div></div>
        <span class="wm-bar-val">0.84</span>
      </div>
    </div>
  </article>

  <article class="wm-bento__card wm-span-5">
    <span class="wm-bento__eyebrow">02 &middot; Local-First</span>
    <h3 class="wm-bento__title">Your data never leaves your machine</h3>
    <p class="wm-bento__desc">
      No hosted dashboards, no mandatory accounts, and offline mock providers built in so CI runs deterministically without spending API credits.
    </p>
    <div class="wm-bento__footer">
      <ul class="oae-chips">
        <li>offline mocks</li>
        <li>local reports</li>
        <li>zero lock-in</li>
      </ul>
    </div>
  </article>

  <article class="wm-bento__card wm-span-4">
    <span class="wm-bento__eyebrow">03 &middot; CLI + SDK</span>
    <h3 class="wm-bento__title">Terminal or pytest</h3>
    <p class="wm-bento__desc">
      Run evaluations from the shell with <code>oaeval</code> or embed the typed <code>Engine</code> directly in your Python test suite.
    </p>
  </article>

  <article class="wm-bento__card wm-span-4">
    <span class="wm-bento__eyebrow">04 &middot; Pluggable</span>
    <h3 class="wm-bento__title">Framework agnostic</h3>
    <p class="wm-bento__desc">
      Swap LLMs, retrievers, embedders, and custom metrics seamlessly &mdash; works with LangChain, LlamaIndex, or raw Python.
    </p>
  </article>

  <article class="wm-bento__card wm-span-4">
    <span class="wm-bento__eyebrow">05 &middot; Reports</span>
    <h3 class="wm-bento__title">Failure diagnosis</h3>
    <p class="wm-bento__desc">
      Generate Terminal, Markdown, HTML, and JSON reports with built-in failure attribution and corpus health audits.
    </p>
    <div class="wm-bento__footer">
      <a href="reports-output-formats/">Explore report formats &rarr;</a>
    </div>
  </article>
</div>

---

<div class="oae-section" data-wm-reveal>
  <span class="oae-eyebrow">Quick Start</span>
  <h2>From install to insight in minutes</h2>
</div>

```bash
# Install
pip install openagent-eval

# Create a configuration file
oaeval init

# Run your first evaluation
oaeval run config.yaml

# Inspect the report
oaeval report latest
```

See the [Quickstart](quickstart.md) for a full walkthrough, or jump straight to the
[CLI Reference](cli.md).

---

<div class="oae-section" data-wm-reveal>
  <span class="oae-eyebrow">Architecture</span>
  <h2>One pipeline, every stage pluggable</h2>
  <p class="oae-section__sub">
    A <code>Config</code> describes your dataset, retriever, LLM, and metrics.
    The <code>Engine</code> executes retrieval, generation, scoring, and report persistence.
  </p>
</div>

<div class="wm-surface-card" data-wm-reveal>

```mermaid
flowchart LR
    A[Config<br/>config.yaml] --> B[Engine]
    C[Dataset] --> B
    B --> D[Retriever<br/>Provider]
    B --> E[LLM<br/>Provider]
    D --> F[Context]
    E --> G[Answer]
    F --> H[Metrics]
    G --> H
    H --> I[ReportManager<br/>Terminal / MD / HTML / JSON]
```

</div>

Read more on the [Architecture](architecture.md) page.

---

<div class="oae-section" data-wm-reveal>
  <span class="oae-eyebrow">Evaluation Metrics</span>
  <h2>Five categories, 22 consistent scores</h2>
</div>

<div class="grid cards oae-features" markdown>

- :material-magnify: **Retrieval (7)**
  `context_precision`, `context_recall`, `recall_at_k`, `precision_at_k`, `hit_rate`, `mrr`, `ndcg`

- :material-message-text: **Generation (11)**
  `faithfulness`, `answer_relevancy`, `hallucination`, `semantic_similarity`, `exact_match`, `f1_score`, `bleu`, `rouge`, `bertscore`, `safety`, `schema_conformance`

- :material-timer: **Performance (1)**
  `latency`

- :material-currency-usd: **Cost (2)**
  `token_count`, `cost_estimate`

- :material-robot: **Agent (1)**
  `tool_call_correctness`

</div>

---

<div class="oae-section" data-wm-reveal>
  <span class="oae-eyebrow">Supported Providers</span>
  <h2>Bring your own, or use what ships</h2>
  <div class="wm-filters" data-wm-filter="#provider-grid" role="group" aria-label="Filter providers">
    <button type="button" class="wm-filter-btn is-active" data-filter="all" aria-pressed="true">All</button>
    <button type="button" class="wm-filter-btn" data-filter="llm" aria-pressed="false">LLMs (7)</button>
    <button type="button" class="wm-filter-btn" data-filter="retriever" aria-pressed="false">Retrievers (12)</button>
    <button type="button" class="wm-filter-btn" data-filter="embedder" aria-pressed="false">Embedders (2)</button>
  </div>
</div>

<div class="wm-provider-grid" id="provider-grid" data-wm-reveal>
  <article class="wm-provider-card" data-category="llm">
    <div class="wm-provider-card__head">
      <span class="wm-provider-card__title">LLM Providers</span>
      <span class="wm-tag">7 built-in</span>
    </div>
    <p class="wm-bento__desc">OpenAI, Anthropic, Gemini, Groq, OpenRouter, Ollama &mdash; plus Mock for offline testing.</p>
    <ul class="oae-chips">
      <li>openai</li><li>anthropic</li><li>gemini</li><li>groq</li><li>openrouter</li><li>ollama</li><li>mock</li>
    </ul>
    <div class="wm-bento__footer">
      <a href="providers/llm/">Configure LLMs &rarr;</a>
    </div>
  </article>

  <article class="wm-provider-card" data-category="retriever">
    <div class="wm-provider-card__head">
      <span class="wm-provider-card__title">Retrievers</span>
      <span class="wm-tag">12 built-in</span>
    </div>
    <p class="wm-bento__desc">Vector stores, lexical search, HTTP endpoints, and in-memory mocks out of the box.</p>
    <ul class="oae-chips">
      <li>chroma</li><li>qdrant</li><li>pinecone</li><li>weaviate</li><li>faiss</li><li>pgvector</li><li>elasticsearch</li><li>opensearch</li><li>bm25</li><li>memory</li><li>http</li><li>mock</li>
    </ul>
    <div class="wm-bento__footer">
      <a href="providers/retrievers/">Configure retrievers &rarr;</a>
    </div>
  </article>

  <article class="wm-provider-card" data-category="embedder">
    <div class="wm-provider-card__head">
      <span class="wm-provider-card__title">Embedders</span>
      <span class="wm-tag">2 built-in</span>
    </div>
    <p class="wm-bento__desc">Sentence-Transformers ships in the box; bring custom embedders via the provider base class.</p>
    <ul class="oae-chips">
      <li>sentence_transformers</li><li>mock</li>
    </ul>
    <div class="wm-bento__footer">
      <a href="providers/embedders/">Configure embedders &rarr;</a>
    </div>
  </article>
</div>

---

<div class="oae-section" data-wm-reveal>
  <span class="oae-eyebrow">Python SDK</span>
  <h2>Embed evaluation in your test suite</h2>
</div>

```python
import asyncio

from openagent_eval.config.models import Config
from openagent_eval.core.engine import Engine

config = Config(
    dataset={"path": "data/questions.json"},
    llm={"provider": "openai", "model": "gpt-4o-mini"},
    retriever={"provider": "chroma", "settings": {"collection_name": "my_collection"}},
)
engine = Engine(config)
report = asyncio.run(engine.run(dataset))
print(report.summary)
```

The SDK is documented in the [API Reference](api.md) and demonstrated in [Examples](examples/index.md).

---

<div class="oae-section" data-wm-reveal>
  <span class="oae-eyebrow">CLI</span>
  <h2>14 commands cover the whole loop</h2>
  <div class="wm-filters" data-wm-filter="#cmd-grid" role="group" aria-label="Filter CLI commands">
    <button type="button" class="wm-filter-btn is-active" data-filter="all" aria-pressed="true">All (14)</button>
    <button type="button" class="wm-filter-btn" data-filter="core" aria-pressed="false">Core</button>
    <button type="button" class="wm-filter-btn" data-filter="analysis" aria-pressed="false">Analysis</button>
    <button type="button" class="wm-filter-btn" data-filter="authoring" aria-pressed="false">Authoring &amp; Setup</button>
  </div>
</div>

<div class="wm-cmd-grid" id="cmd-grid" data-wm-reveal>
  <div class="wm-cmd-card" data-category="core"><div class="wm-cmd-card__top"><code>oaeval init</code><span class="wm-tag">core</span></div><p>Create a configuration file for a new evaluation project.</p></div>
  <div class="wm-cmd-card" data-category="core"><div class="wm-cmd-card__top"><code>oaeval run</code><span class="wm-tag">core</span></div><p>Execute an evaluation pipeline against your dataset.</p></div>
  <div class="wm-cmd-card" data-category="core"><div class="wm-cmd-card__top"><code>oaeval test</code><span class="wm-tag">core</span></div><p>Run evaluations as threshold-gated checks for CI.</p></div>
  <div class="wm-cmd-card" data-category="core"><div class="wm-cmd-card__top"><code>oaeval report</code><span class="wm-tag">core</span></div><p>Inspect a stored report (<code>latest</code> for the most recent).</p></div>
  <div class="wm-cmd-card" data-category="analysis"><div class="wm-cmd-card__top"><code>oaeval compare</code><span class="wm-tag">analysis</span></div><p>Compare two or more experiments side by side.</p></div>
  <div class="wm-cmd-card" data-category="analysis"><div class="wm-cmd-card__top"><code>oaeval diagnose</code><span class="wm-tag">analysis</span></div><p>Attribute failures to retrieval, generation, or trajectory steps.</p></div>
  <div class="wm-cmd-card" data-category="analysis"><div class="wm-cmd-card__top"><code>oaeval audit</code><span class="wm-tag">analysis</span></div><p>Check corpus health for staleness, duplicates, and contradictions.</p></div>
  <div class="wm-cmd-card" data-category="analysis"><div class="wm-cmd-card__top"><code>oaeval history</code><span class="wm-tag">analysis</span></div><p>Browse metric trends across past evaluation runs.</p></div>
  <div class="wm-cmd-card" data-category="core"><div class="wm-cmd-card__top"><code>oaeval list</code><span class="wm-tag">core</span></div><p>List previously recorded evaluation runs.</p></div>
  <div class="wm-cmd-card" data-category="core"><div class="wm-cmd-card__top"><code>oaeval delete</code><span class="wm-tag">core</span></div><p>Remove old or temporary evaluation reports.</p></div>
  <div class="wm-cmd-card" data-category="authoring"><div class="wm-cmd-card__top"><code>oaeval synth</code><span class="wm-tag">authoring</span></div><p>Generate synthetic and adversarial evaluation datasets.</p></div>
  <div class="wm-cmd-card" data-category="authoring"><div class="wm-cmd-card__top"><code>oaeval validate</code><span class="wm-tag">authoring</span></div><p>Validate configuration files before running pipelines.</p></div>
  <div class="wm-cmd-card" data-category="authoring"><div class="wm-cmd-card__top"><code>oaeval doctor</code><span class="wm-tag">authoring</span></div><p>Check environment, Python version, and provider dependencies.</p></div>
  <div class="wm-cmd-card" data-category="authoring"><div class="wm-cmd-card__top"><code>oaeval completion</code><span class="wm-tag">authoring</span></div><p>Install shell autocompletion for bash, zsh, or fish.</p></div>
</div>

Full command documentation lives in [CLI Reference](cli.md).

---

<section class="wm-cta-banner" data-wm-reveal>
  <span class="oae-eyebrow">Community</span>
  <h2>Built in the open &mdash; help shape the roadmap</h2>
  <p>
    Contributions of every size are welcome, from bug reports and tests to new metrics and providers.
    Read the <a href="contributing/">Contributing Guide</a>, explore the <a href="roadmap/">Roadmap</a>, or check the <a href="faq/">FAQ</a>.
  </p>
  <div class="wm-social-pills">
    <a class="wm-social-pill" href="https://github.com/OpenAgentHQ/openagent-eval">GitHub</a>
    <a class="wm-social-pill" href="https://x.com/openagenthq">X / Twitter</a>
    <a class="wm-social-pill" href="https://discord.gg/M62QZ7YwPV">Discord</a>
    <a class="wm-social-pill" href="https://www.linkedin.com/company/openagenthq">LinkedIn</a>
    <a class="wm-social-pill" href="https://github.com/OpenAgentHQ/openagent-eval/issues">Issues</a>
    <a class="wm-social-pill" href="https://github.com/OpenAgentHQ/openagent-eval/discussions">Discussions</a>
  </div>
</section>
