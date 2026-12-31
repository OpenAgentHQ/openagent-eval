---
hide:
  - navigation
  - toc
title: OpenAgent Eval — The pytest of AI evaluation
---

<section class="oae-hero" aria-label="Hero">
  <div class="oae-hero__grid">
    <div class="oae-hero__copy">
      <a href="https://github.com/OpenAgentHQ/openagent-eval/releases" class="oae-badge">
        <span class="oae-badge__dot" aria-hidden="true"></span>
        <span class="oae-badge__ver">v2.0.0</span>
        <span class="oae-badge__sep" aria-hidden="true">&middot;</span>
        <span>local-first</span>
        <span class="oae-badge__sep" aria-hidden="true">&middot;</span>
        <span>Apache-2.0</span>
      </a>
      <h1>The pytest of AI <em>evaluation</em></h1>
      <p class="oae-lede">
        Measure RAG retrieval, generation faithfulness, latency, and agent tool calls
        locally with reproducible YAML configs, typed Python APIs, and CI quality gates.
      </p>
      <div class="oae-cta">
        <a href="quickstart/" class="md-button md-button--primary">
          <span>Run your first evaluation</span>
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M5 12h14M13 6l6 6-6 6"/></svg>
        </a>
        <a href="https://github.com/OpenAgentHQ/openagent-eval" class="md-button">View on GitHub</a>
      </div>
      <div class="oae-install-row">
        <button type="button" class="wm-copy-pill" data-wm-copy="pip install openagent-eval" aria-label="Copy pip install command">
          <span class="wm-copy-pill__prompt" aria-hidden="true">$</span>
          <span>pip install openagent-eval</span>
          <span class="wm-copy-pill__action">Copy</span>
        </button>
        <span class="oae-req-note">Python 3.11+ &middot; no cloud account</span>
      </div>
      <nav class="oae-jump-links" aria-label="Quick links">
        <span>Jump to:</span>
        <a href="cli/">CLI Reference</a>
        <a href="api/">Python SDK</a>
        <a href="metrics/">Metrics (22)</a>
        <a href="testing-offline/">Offline smoke test</a>
      </nav>
    </div>
    <div class="oae-workbench" data-wm-tabs aria-label="Interactive command and evaluation report preview">
      <div class="wb-bar">
        <div class="oae-terminal__dots" aria-hidden="true">
          <span class="oae-terminal__dot oae-terminal__dot--red"></span>
          <span class="oae-terminal__dot oae-terminal__dot--amber"></span>
          <span class="oae-terminal__dot oae-terminal__dot--green"></span>
        </div>
        <div class="wb-tabs" role="tablist" aria-label="Evaluation workflow mode">
          <button type="button" class="wb-tab is-active" role="tab" id="tab-cli" aria-controls="panel-cli" aria-selected="true" data-guide-href="cli/" data-guide-label="CLI guide &rarr;">CLI &middot; First run</button>
          <button type="button" class="wb-tab" role="tab" id="tab-sdk" aria-controls="panel-sdk" aria-selected="false" tabindex="-1" data-guide-href="api/" data-guide-label="API Reference &rarr;">Python SDK</button>
          <button type="button" class="wb-tab" role="tab" id="tab-ci" aria-controls="panel-ci" aria-selected="false" tabindex="-1" data-guide-href="13_cicd_integration/" data-guide-label="CI/CD guide &rarr;">CI &middot; Gate</button>
        </div>
        <a class="wb-guide-link" href="cli/">CLI guide &rarr;</a>
      </div>
      <div class="wb-panel is-active" id="panel-cli" role="tabpanel" aria-labelledby="tab-cli">
        <div class="wb-code">
          <div class="wb-code-top">
            <span class="wb-cmt"># 1. Scaffold config &amp; run against your dataset</span>
            <button type="button" class="wb-copy-btn" data-wm-copy="oaeval init --no-interactive&#10;oaeval run config.yaml --output terminal&#10;oaeval report latest" aria-label="Copy CLI commands" title="Copy commands">
              <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>
            </button>
          </div>
          <pre class="wb-pre"><code><span class="wb-pr">$</span>oaeval init <span class="wb-flag">--no-interactive</span>&#10;<span class="wb-pr">$</span>oaeval run config.yaml <span class="wb-flag">--output terminal</span>&#10;<span class="wb-pr">$</span>oaeval report latest</code></pre>
        </div>
        <div class="wb-report-head">
          <span class="wb-status"><span class="wb-status-dot" aria-hidden="true"></span>Evaluation Complete &middot; exit 0</span>
          <span class="wb-report-meta">openai/gpt-4o-mini &middot; chroma</span>
        </div>
        <div class="wb-report">
          <div class="rpt-summary">
            <div class="rpt-kpi"><div class="rpt-kpi__lbl">Total Items</div><div class="rpt-kpi__val">5</div></div>
            <div class="rpt-kpi"><div class="rpt-kpi__lbl">Successful</div><div class="rpt-kpi__val is-ok">5</div></div>
            <div class="rpt-kpi"><div class="rpt-kpi__lbl">Failed</div><div class="rpt-kpi__val">0</div></div>
          </div>
          <div class="rpt-metrics" aria-label="Sample metric scores">
            <div class="rpt-row">
              <span class="rpt-name">context_recall</span>
              <div class="rpt-track"><div class="rpt-fill rpt-fill--good" style="width: 92%;"></div></div>
              <span class="rpt-score">0.92</span>
              <span class="rpt-badge">PASS</span>
            </div>
            <div class="rpt-row">
              <span class="rpt-name">faithfulness</span>
              <div class="rpt-track"><div class="rpt-fill rpt-fill--good" style="width: 87%;"></div></div>
              <span class="rpt-score">0.87</span>
              <span class="rpt-badge">PASS</span>
            </div>
            <div class="rpt-row">
              <span class="rpt-name">context_precision</span>
              <div class="rpt-track"><div class="rpt-fill rpt-fill--good" style="width: 85%;"></div></div>
              <span class="rpt-score">0.85</span>
              <span class="rpt-badge">PASS</span>
            </div>
            <div class="rpt-row">
              <span class="rpt-name">answer_relevancy</span>
              <div class="rpt-track"><div class="rpt-fill rpt-fill--good" style="width: 84%;"></div></div>
              <span class="rpt-score">0.84</span>
              <span class="rpt-badge">PASS</span>
            </div>
          </div>
        </div>
        <div class="wb-foot">
          <span>Report ID: ffeaa75f-9717-4502-92ee</span>
          <a href="reports-output-formats/">Explore report formats &rarr;</a>
        </div>
      </div>
      <div class="wb-panel" id="panel-sdk" role="tabpanel" aria-labelledby="tab-sdk" hidden>
        <div class="wb-code">
          <div class="wb-code-top">
            <span class="wb-cmt"># 2. Embed the async Engine inside Python or pytest</span>
            <button type="button" class="wb-copy-btn" data-wm-copy="import asyncio&#10;from openagent_eval.config.models import Config&#10;from openagent_eval.core.engine import Engine&#10;from openagent_eval.datasets.factory import load_dataset&#10;&#10;config = Config(&#10;    dataset={&quot;path&quot;: &quot;data/questions.json&quot;},&#10;    llm={&quot;provider&quot;: &quot;openai&quot;, &quot;model&quot;: &quot;gpt-4o-mini&quot;},&#10;)&#10;report = asyncio.run(Engine(config).run(load_dataset(config.dataset)))&#10;print(report.summary[&quot;metrics_summary&quot;])" aria-label="Copy Python SDK snippet" title="Copy code">
              <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>
            </button>
          </div>
          <pre class="wb-pre"><code><span class="wb-kw">import</span> asyncio&#10;<span class="wb-kw">from</span> openagent_eval.config.models <span class="wb-kw">import</span> Config&#10;<span class="wb-kw">from</span> openagent_eval.core.engine <span class="wb-kw">import</span> Engine&#10;<span class="wb-kw">from</span> openagent_eval.datasets.factory <span class="wb-kw">import</span> load_dataset&#10;&#10;config = Config(&#10;    dataset={<span class="wb-str">&quot;path&quot;</span>: <span class="wb-str">&quot;data/questions.json&quot;</span>},&#10;    llm={<span class="wb-str">&quot;provider&quot;</span>: <span class="wb-str">&quot;openai&quot;</span>, <span class="wb-str">&quot;model&quot;</span>: <span class="wb-str">&quot;gpt-4o-mini&quot;</span>},&#10;)&#10;report = asyncio.run(Engine(config).run(load_dataset(config.dataset)))&#10;<span class="wb-ok">print(report.summary[&quot;metrics_summary&quot;])</span></code></pre>
        </div>
        <div class="wb-report-head">
          <span class="wb-status"><span class="wb-status-dot" aria-hidden="true"></span>report.summary[&quot;metrics_summary&quot;]</span>
          <span class="wb-report-meta">EvaluationReport</span>
        </div>
        <div class="wb-report">
          <div class="rpt-summary">
            <div class="rpt-kpi"><div class="rpt-kpi__lbl">Total Items</div><div class="rpt-kpi__val">5</div></div>
            <div class="rpt-kpi"><div class="rpt-kpi__lbl">Successful</div><div class="rpt-kpi__val is-ok">5</div></div>
            <div class="rpt-kpi"><div class="rpt-kpi__lbl">Failed</div><div class="rpt-kpi__val">0</div></div>
          </div>
          <div class="rpt-metrics" aria-label="Sample SDK metrics summary">
            <div class="rpt-row">
              <span class="rpt-name">context_recall</span>
              <div class="rpt-track"><div class="rpt-fill rpt-fill--good" style="width: 92%;"></div></div>
              <span class="rpt-score">0.92</span>
              <span class="rpt-badge">FLOAT</span>
            </div>
            <div class="rpt-row">
              <span class="rpt-name">faithfulness</span>
              <div class="rpt-track"><div class="rpt-fill rpt-fill--good" style="width: 87%;"></div></div>
              <span class="rpt-score">0.87</span>
              <span class="rpt-badge">FLOAT</span>
            </div>
            <div class="rpt-row">
              <span class="rpt-name">context_precision</span>
              <div class="rpt-track"><div class="rpt-fill rpt-fill--good" style="width: 85%;"></div></div>
              <span class="rpt-score">0.85</span>
              <span class="rpt-badge">FLOAT</span>
            </div>
            <div class="rpt-row">
              <span class="rpt-name">answer_relevancy</span>
              <div class="rpt-track"><div class="rpt-fill rpt-fill--good" style="width: 84%;"></div></div>
              <span class="rpt-score">0.84</span>
              <span class="rpt-badge">FLOAT</span>
            </div>
          </div>
        </div>
        <div class="wb-foot">
          <span>Also available: average_latency_ms &middot; total_tokens</span>
          <a href="api/">Read API Reference &rarr;</a>
        </div>
      </div>
      <div class="wb-panel" id="panel-ci" role="tabpanel" aria-labelledby="tab-ci" hidden>
        <div class="wb-code">
          <div class="wb-code-top">
            <span class="wb-cmt"># 3. Validate config &amp; gate pull requests on thresholds</span>
            <button type="button" class="wb-copy-btn" data-wm-copy="oaeval validate config.yaml&#10;oaeval test config.yaml -t faithfulness:gte:0.85" aria-label="Copy CI gate commands" title="Copy commands">
              <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>
            </button>
          </div>
          <pre class="wb-pre"><code><span class="wb-pr">$</span>oaeval validate config.yaml&#10;<span class="wb-ok">&#10003; config valid &middot; 22 metrics registered</span>&#10;<span class="wb-pr">$</span>oaeval test config.yaml <span class="wb-flag">-t faithfulness:gte:0.85</span></code></pre>
        </div>
        <div class="wb-report-head">
          <span class="wb-status"><span class="wb-status-dot" aria-hidden="true"></span>CI Gate Passed &middot; exit 0</span>
          <span class="wb-report-meta">threshold: gte 0.85</span>
        </div>
        <div class="wb-report">
          <div class="rpt-summary">
            <div class="rpt-kpi"><div class="rpt-kpi__lbl">Thresholds</div><div class="rpt-kpi__val">1</div></div>
            <div class="rpt-kpi"><div class="rpt-kpi__lbl">Passed</div><div class="rpt-kpi__val is-ok">1</div></div>
            <div class="rpt-kpi"><div class="rpt-kpi__lbl">Errors</div><div class="rpt-kpi__val">0</div></div>
          </div>
          <div class="rpt-metrics" aria-label="Sample CI threshold check results">
            <div class="rpt-row">
              <span class="rpt-name">faithfulness</span>
              <div class="rpt-track"><div class="rpt-fill rpt-fill--good" style="width: 87%;"></div></div>
              <span class="rpt-score">0.87</span>
              <span class="rpt-badge">PASS</span>
            </div>
            <div class="rpt-row">
              <span class="rpt-name">context_recall</span>
              <div class="rpt-track"><div class="rpt-fill rpt-fill--good" style="width: 92%;"></div></div>
              <span class="rpt-score">0.92</span>
              <span class="rpt-badge">INFO</span>
            </div>
            <div class="rpt-row">
              <span class="rpt-name">context_precision</span>
              <div class="rpt-track"><div class="rpt-fill rpt-fill--good" style="width: 85%;"></div></div>
              <span class="rpt-score">0.85</span>
              <span class="rpt-badge">INFO</span>
            </div>
            <div class="rpt-row">
              <span class="rpt-name">answer_relevancy</span>
              <div class="rpt-track"><div class="rpt-fill rpt-fill--good" style="width: 84%;"></div></div>
              <span class="rpt-score">0.84</span>
              <span class="rpt-badge">INFO</span>
            </div>
          </div>
        </div>
        <div class="wb-foot">
          <span>Exit codes: 0 pass &middot; 1 fail &middot; 2 config error</span>
          <a href="13_cicd_integration/">CI/CD guide &rarr;</a>
        </div>
      </div>
    </div>
  </div>
</section>

<div class="wm-stats" data-wm-reveal aria-label="Framework summary">
  <div class="wm-stat">
    <div class="wm-stat__value">16</div>
    <div class="wm-stat__label">CLI commands</div>
    <div class="wm-stat__sub">run &middot; test &middot; diagnose &middot; mcp</div>
  </div>
  <div class="wm-stat">
    <div class="wm-stat__value">22</div>
    <div class="wm-stat__label">Built-in metrics</div>
    <div class="wm-stat__sub">RAG &middot; safety &middot; cost &middot; agent</div>
  </div>
  <div class="wm-stat">
    <div class="wm-stat__value">13</div>
    <div class="wm-stat__label">Retriever providers</div>
    <div class="wm-stat__sub">chroma &middot; qdrant &middot; faiss &middot; bm25</div>
  </div>
  <div class="wm-stat">
    <div class="wm-stat__value">8</div>
    <div class="wm-stat__label">LLM providers</div>
    <div class="wm-stat__sub">openai &middot; anthropic &middot; ollama &middot; mock</div>
  </div>
</div>

<section class="oae-section" data-wm-reveal aria-labelledby="workflows-heading">
  <span class="oae-eyebrow">Workflows</span>
  <h2 id="workflows-heading">Three ways to evaluate, one config</h2>
  <p class="oae-section__sub">
    Use the same YAML schema and metric registry from your terminal, inside pytest, or as a pull-request gate in GitHub Actions.
  </p>
  <div class="oae-paths-grid">
    <article class="oae-path-card">
      <div class="oae-path-top">
        <span class="oae-path-num">01 &middot; CLI</span>
        <span class="oae-path-tag">terminal</span>
      </div>
      <h3>Run &amp; inspect locally</h3>
      <p>Scaffold a config, execute evaluations, compare experiments, and attribute failures to retrieval, generation, chunking, or tool calls.</p>
      <div class="oae-mini-code"><code><span class="wb-pr">$</span>oaeval run config.yaml --output html</code></div>
      <a class="oae-path-link" href="cli/">Open CLI Reference &rarr;</a>
    </article>
    <article class="oae-path-card">
      <div class="oae-path-top">
        <span class="oae-path-num">02 &middot; Python SDK</span>
        <span class="oae-path-tag">async Engine</span>
      </div>
      <h3>Embed inside pytest</h3>
      <p>Load validated configs and datasets with typed Pydantic models, drive <code>Engine.run()</code> with asyncio, and assert thresholds.</p>
      <div class="oae-mini-code"><code><span class="wb-pr">&gt;</span>report = asyncio.run(Engine(cfg).run(ds))</code></div>
      <a class="oae-path-link" href="api/">Open API Reference &rarr;</a>
    </article>
    <article class="oae-path-card">
      <div class="oae-path-top">
        <span class="oae-path-num">03 &middot; CI / CD</span>
        <span class="oae-path-tag">exit-code gated</span>
      </div>
      <h3>Catch regressions on PRs</h3>
      <p>Gate merges on explicit score thresholds, emit machine-readable JSON, or run API-key-free smoke tests with mock providers.</p>
      <div class="oae-mini-code"><code><span class="wb-pr">$</span>oaeval test config.yaml -t faithfulness:gte:0.85</code></div>
      <a class="oae-path-link" href="13_cicd_integration/">Open CI/CD Guide &rarr;</a>
    </article>
  </div>
</section>

<section class="oae-section" data-wm-reveal aria-labelledby="architecture-heading">
  <span class="oae-eyebrow">Architecture &amp; Metrics</span>
  <h2 id="architecture-heading">Everything pluggable, nothing locked in</h2>
  <div class="wm-bento">
    <article class="wm-bento__card wm-span-7">
      <div class="oae-path-top">
        <span class="oae-path-num">METRIC_REGISTRY</span>
        <a class="oae-path-link" href="metrics/">Metrics docs &rarr;</a>
      </div>
      <h3>22 consistent scores across 5 categories</h3>
      <p>Uniform scoring across retrieval, generation, performance, cost, and agent trajectories with Terminal, Markdown, HTML, and JSON reports.</p>
      <div class="oae-metric-cats">
        <div class="oae-mcat wide">
          <div class="oae-mcat__head"><span>Generation</span><span>11</span></div>
          <div class="oae-mcat__list">faithfulness, answer_relevancy, hallucination, semantic_similarity, exact_match, f1_score, bleu, rouge, bertscore, safety, schema_conformance</div>
        </div>
        <div class="oae-mcat">
          <div class="oae-mcat__head"><span>Retrieval</span><span>7</span></div>
          <div class="oae-mcat__list">context_precision, context_recall, recall_at_k, precision_at_k, hit_rate, mrr, ndcg</div>
        </div>
        <div class="oae-mcat">
          <div class="oae-mcat__head"><span>Performance</span><span>1</span></div>
          <div class="oae-mcat__list">latency</div>
        </div>
        <div class="oae-mcat">
          <div class="oae-mcat__head"><span>Cost</span><span>2</span></div>
          <div class="oae-mcat__list">token_count, cost_estimate</div>
        </div>
        <div class="oae-mcat">
          <div class="oae-mcat__head"><span>Agent</span><span>1</span></div>
          <div class="oae-mcat__list">tool_call_correctness</div>
        </div>
      </div>
      <div class="wm-bento__footer">
        <a href="metrics/">Explore all 22 metrics &rarr;</a>
      </div>
    </article>
    <article class="wm-bento__card wm-span-5">
      <div class="oae-path-top">
        <span class="oae-path-num">Local-First</span>
        <span class="oae-path-tag">Apache-2.0</span>
      </div>
      <h3>Built for teams that own their stack</h3>
      <p>No hosted SaaS required to measure quality, audit corpora, or debug failures.</p>
      <ul class="oae-trust-list">
        <li><span aria-hidden="true">&#10003;</span><div><strong>Offline mocks</strong> &mdash; deterministic smoke tests in CI with zero API keys.</div></li>
        <li><span aria-hidden="true">&#10003;</span><div><strong>Framework agnostic</strong> &mdash; works with LangChain, LlamaIndex, or raw Python.</div></li>
        <li><span aria-hidden="true">&#10003;</span><div><strong>Root-cause diagnosis</strong> &mdash; pinpoint retrieval, generation, chunking, or tool errors.</div></li>
        <li><span aria-hidden="true">&#10003;</span><div><strong>Local MCP server</strong> &mdash; let AI coding assistants run and explain evals locally.</div></li>
      </ul>
    </article>
    <article class="wm-bento__card wm-span-12">
      <div class="oae-path-top">
        <span class="oae-path-num">Pipeline</span>
        <a class="oae-path-link" href="architecture/">Architecture guide &rarr;</a>
      </div>
      <div class="oae-pipeline">
        <div class="oae-pipe-node">
          <div class="oae-pipe-pt">01 &middot; Input</div>
          <div class="oae-pipe-pn">Config &amp; Dataset</div>
          <div class="oae-pipe-pd">YAML &middot; JSON/JSONL/CSV/PDF</div>
        </div>
        <div class="oae-pipe-node is-core">
          <div class="oae-pipe-pt">02 &middot; Orchestrator</div>
          <div class="oae-pipe-pn">Engine</div>
          <div class="oae-pipe-pd">async batch &amp; retries</div>
        </div>
        <div class="oae-pipe-node">
          <div class="oae-pipe-pt">03 &middot; Providers</div>
          <div class="oae-pipe-pn">Retriever + LLM</div>
          <div class="oae-pipe-pd">13 retrievers &middot; 8 LLMs</div>
        </div>
        <div class="oae-pipe-node">
          <div class="oae-pipe-pt">04 &middot; Scoring</div>
          <div class="oae-pipe-pn">Metrics</div>
          <div class="oae-pipe-pd">22 registered scorers</div>
        </div>
        <div class="oae-pipe-node">
          <div class="oae-pipe-pt">05 &middot; Output</div>
          <div class="oae-pipe-pn">Report &amp; Diagnose</div>
          <div class="oae-pipe-pd">Terminal &middot; MD &middot; HTML &middot; JSON</div>
        </div>
      </div>
    </article>
  </div>
</section>

<section class="oae-section" data-wm-reveal aria-labelledby="providers-heading">
  <span class="oae-eyebrow">Supported Providers</span>
  <h2 id="providers-heading">Bring your own, or use what ships</h2>
  <div class="wm-filters" data-wm-filter="#provider-grid" role="group" aria-label="Filter providers">
    <button type="button" class="wm-filter-btn is-active" data-filter="all" aria-pressed="true">All</button>
    <button type="button" class="wm-filter-btn" data-filter="llm" aria-pressed="false">LLMs (8)</button>
    <button type="button" class="wm-filter-btn" data-filter="retriever" aria-pressed="false">Retrievers (13)</button>
    <button type="button" class="wm-filter-btn" data-filter="embedder" aria-pressed="false">Embedders (3)</button>
  </div>
  <div class="wm-provider-grid" id="provider-grid">
    <article class="wm-provider-card" data-category="llm">
      <div class="wm-provider-card__head">
        <span class="wm-provider-card__title">LLM Providers</span>
        <span class="wm-tag">8 built-in</span>
      </div>
      <p>OpenAI, Anthropic, Amazon Bedrock, Gemini, Groq, OpenRouter, Ollama &mdash; plus Mock for offline testing.</p>
      <ul class="oae-chips">
        <li>openai</li><li>anthropic</li><li>bedrock</li><li>gemini</li><li>groq</li><li>openrouter</li><li>ollama</li><li>mock</li>
      </ul>
      <div class="wm-bento__footer">
        <a href="providers/llm/">Configure LLMs &rarr;</a>
      </div>
    </article>
    <article class="wm-provider-card" data-category="retriever">
      <div class="wm-provider-card__head">
        <span class="wm-provider-card__title">Retrievers</span>
        <span class="wm-tag">13 built-in</span>
      </div>
      <p>Vector stores, lexical search, HTTP endpoints, and in-memory mocks out of the box.</p>
      <ul class="oae-chips">
        <li>chroma</li><li>qdrant</li><li>pinecone</li><li>weaviate</li><li>faiss</li><li>pgvector</li><li>elasticsearch</li><li>opensearch</li><li>lancedb</li><li>bm25</li><li>memory</li><li>http</li><li>mock</li>
      </ul>
      <div class="wm-bento__footer">
        <a href="providers/retrievers/">Configure retrievers &rarr;</a>
      </div>
    </article>
    <article class="wm-provider-card" data-category="embedder">
      <div class="wm-provider-card__head">
        <span class="wm-provider-card__title">Embedders</span>
        <span class="wm-tag">3 built-in</span>
      </div>
      <p>Sentence-Transformers and local Ollama embeddings, plus Mock for offline testing; bring custom embedders via the provider base class.</p>
      <ul class="oae-chips">
        <li>sentence_transformers</li><li>ollama</li><li>mock</li>
      </ul>
      <div class="wm-bento__footer">
        <a href="providers/embedders/">Configure embedders &rarr;</a>
      </div>
    </article>
  </div>
</section>

<section class="oae-section" data-wm-reveal aria-labelledby="cli-heading">
  <span class="oae-eyebrow">CLI Reference</span>
  <h2 id="cli-heading">16 commands cover the full loop</h2>
  <div class="wm-filters" data-wm-filter="#cmd-grid" role="group" aria-label="Filter CLI commands">
    <button type="button" class="wm-filter-btn is-active" data-filter="all" aria-pressed="true">All (16)</button>
    <button type="button" class="wm-filter-btn" data-filter="core" aria-pressed="false">Core</button>
    <button type="button" class="wm-filter-btn" data-filter="analysis" aria-pressed="false">Analysis</button>
    <button type="button" class="wm-filter-btn" data-filter="authoring" aria-pressed="false">Authoring &amp; Tools</button>
  </div>
  <div class="wm-cmd-grid" id="cmd-grid">
    <div class="wm-cmd-card" data-category="core"><div class="wm-cmd-card__top"><code>oaeval init</code><span class="wm-tag">core</span></div><p>Create a config file or launch the interactive wizard.</p></div>
    <div class="wm-cmd-card" data-category="core"><div class="wm-cmd-card__top"><code>oaeval run</code><span class="wm-tag">core</span></div><p>Execute an evaluation pipeline against your dataset.</p></div>
    <div class="wm-cmd-card" data-category="core"><div class="wm-cmd-card__top"><code>oaeval test</code><span class="wm-tag">core</span></div><p>Run threshold-gated evaluations for CI/CD.</p></div>
    <div class="wm-cmd-card" data-category="core"><div class="wm-cmd-card__top"><code>oaeval report</code><span class="wm-tag">core</span></div><p>Inspect a stored report in terminal, MD, HTML, or JSON.</p></div>
    <div class="wm-cmd-card" data-category="analysis"><div class="wm-cmd-card__top"><code>oaeval compare</code><span class="wm-tag">analysis</span></div><p>Compare two experiments side by side.</p></div>
    <div class="wm-cmd-card" data-category="analysis"><div class="wm-cmd-card__top"><code>oaeval diagnose</code><span class="wm-tag">analysis</span></div><p>Attribute failures to retrieval, generation, chunking, or tools.</p></div>
    <div class="wm-cmd-card" data-category="analysis"><div class="wm-cmd-card__top"><code>oaeval audit</code><span class="wm-tag">analysis</span></div><p>Check corpus health for staleness, duplicates, and contradictions.</p></div>
    <div class="wm-cmd-card" data-category="analysis"><div class="wm-cmd-card__top"><code>oaeval history</code><span class="wm-tag">analysis</span></div><p>Track metric trends across locally saved runs.</p></div>
    <div class="wm-cmd-card" data-category="core"><div class="wm-cmd-card__top"><code>oaeval list</code><span class="wm-tag">core</span></div><p>List, search, and sort stored evaluation runs.</p></div>
    <div class="wm-cmd-card" data-category="core"><div class="wm-cmd-card__top"><code>oaeval delete</code><span class="wm-tag">core</span></div><p>Remove old or temporary evaluation reports.</p></div>
    <div class="wm-cmd-card" data-category="authoring"><div class="wm-cmd-card__top"><code>oaeval synth</code><span class="wm-tag">authoring</span></div><p>Generate synthetic and adversarial test cases.</p></div>
    <div class="wm-cmd-card" data-category="authoring"><div class="wm-cmd-card__top"><code>oaeval validate</code><span class="wm-tag">authoring</span></div><p>Validate YAML schema, API keys, and dataset paths.</p></div>
    <div class="wm-cmd-card" data-category="authoring"><div class="wm-cmd-card__top"><code>oaeval doctor</code><span class="wm-tag">authoring</span></div><p>Check Python version, extras, and API connectivity.</p></div>
    <div class="wm-cmd-card" data-category="authoring"><div class="wm-cmd-card__top"><code>oaeval completion</code><span class="wm-tag">authoring</span></div><p>Generate bash, zsh, or fish completion scripts.</p></div>
    <div class="wm-cmd-card is-new" data-category="authoring"><div class="wm-cmd-card__top"><code>oaeval mcp</code><span class="wm-tag">new</span></div><p>Start the local MCP server for AI assistants.</p></div>
    <div class="wm-cmd-card is-new" data-category="authoring"><div class="wm-cmd-card__top"><code>oaeval benchmark</code><span class="wm-tag">new</span></div><p>Preview or submit opt-in community summaries.</p></div>
  </div>
  <p class="oae-section__sub"><a href="cli/">Full command reference &rarr;</a></p>
</section>

<section class="wm-cta-banner" data-wm-reveal aria-labelledby="community-heading">
  <span class="oae-eyebrow">Open Source</span>
  <h2 id="community-heading">Ship evaluated AI systems with confidence</h2>
  <p>
    Start with the zero-key offline smoke test, or plug in your production retriever and model in minutes.
    Read the <a href="contributing/">Contributing Guide</a>, explore the <a href="roadmap/">Roadmap</a>, or check the <a href="faq/">FAQ</a>.
  </p>
  <div class="oae-cta-buttons">
    <a href="quickstart/" class="md-button md-button--primary">
      <span>Run your first evaluation</span>
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M5 12h14M13 6l6 6-6 6"/></svg>
    </a>
    <a href="contributing/" class="md-button">Read the Contributing Guide</a>
  </div>
  <div class="wm-social-pills">
    <a class="wm-social-pill" href="https://github.com/OpenAgentHQ/openagent-eval">GitHub</a>
    <a class="wm-social-pill" href="https://x.com/openagenthq">X / Twitter</a>
    <a class="wm-social-pill" href="https://discord.gg/M62QZ7YwPV">Discord</a>
    <a class="wm-social-pill" href="https://www.linkedin.com/company/openagenthq">LinkedIn</a>
    <a class="wm-social-pill" href="https://github.com/OpenAgentHQ/openagent-eval/issues">Issues</a>
    <a class="wm-social-pill" href="https://github.com/OpenAgentHQ/openagent-eval/discussions">Discussions</a>
  </div>
</section>
