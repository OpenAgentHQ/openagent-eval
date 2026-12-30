# Future Roadmap

## Overview

OpenAgent Eval is designed to evolve over time. This roadmap outlines planned features and improvements.

---

## Current Version

**Focus:** RAG Evaluation Core

### Available (v2.0.0)

- ✅ RAG evaluation pipeline
- ✅ Retrieval metrics (precision, recall, MRR, NDCG, hit rate)
- ✅ Generation metrics (faithfulness, relevancy, hallucination)
- ✅ Classic metrics (BLEU, ROUGE, F1, exact match)
- ✅ Performance tracking (latency)
- ✅ Cost tracking (tokens, estimated cost)
- ✅ Report generation (Terminal, Markdown, HTML, JSON)
- ✅ Experiment comparison
- ✅ Failure analysis
- ✅ Plugin system
- ✅ CLI commands (init, run, report, compare, list, doctor, validate, delete, diagnose, audit, synth)
- ✅ Shell completion (bash, zsh, fish)
- ✅ Corpus Health Auditor (contradiction, staleness, duplicates, coverage)
- ✅ Component Diagnosis (blame attribution, failure modes)
- ✅ Synthetic Test Data (question generation, adversarial cases)
- ✅ NLI-based metrics (DeBERTa scoring for faithfulness, hallucination and safety)
- ✅ 13 retriever providers (Chroma, Qdrant, Pinecone, Weaviate, FAISS, pgvector, Elasticsearch, OpenSearch, LanceDB, BM25, HTTP, Memory, Mock)
- ✅ Embedder abstraction (Sentence Transformers, Ollama, Mock)
- ✅ PDF dataset loader
- ✅ Generic LLM-as-Judge for custom criteria
- ✅ Agent pipeline (`pipeline: agent`) with tool-call correctness scoring
- ✅ Pytest plugin for RAG evaluation
- ✅ Threshold-based test gating
- ✅ GitHub Actions workflow example
- ✅ Local MCP server (`oaeval mcp`)

### Planned

- [ ] Additional LLM providers
- [ ] More retrieval metrics
- [ ] Streaming support
- [ ] Batch evaluation mode
- [ ] Configuration templates
- [ ] Custom report templates
- [ ] Webhook notifications

---

## Version 2.x

**Focus:** Agent Evaluation

### Agent Capabilities

- [ ] Deeper tool-call evaluation
  - Track tool usage patterns
  - Evaluate tool output quality

- [ ] Planning evaluation
  - Measure plan quality
  - Track plan execution
  - Evaluate decision making

- [ ] Memory evaluation
  - Short-term memory accuracy
  - Long-term memory retrieval
  - Context window management

- [ ] Multi-agent evaluation
  - Agent coordination
  - Communication quality
  - Task delegation

- [ ] Trace analysis
  - Execution trace visualization
  - Bottleneck identification
  - Performance profiling

### Advanced Metrics

- [ ] Custom metric builder
- [ ] Metric composition
- [ ] A/B testing support
- [ ] Statistical significance testing

---

## Version 3.0

**Focus:** Enterprise & Integration

### CI/CD Integration

- [ ] GitHub Action
- [ ] GitLab CI integration
- [ ] Jenkins plugin
- [ ] Azure DevOps extension

### Cloud Features

- [ ] Cloud synchronization
- [ ] Hosted evaluation platform
- [ ] Team collaboration
- [ ] Shared datasets
- [ ] Result sharing

### Enterprise Reporting

- [ ] Dashboard (optional)
- [ ] Custom report builder
- [ ] Scheduled evaluations
- [ ] Alert system
- [ ] SLA monitoring

### Advanced Analytics

- [ ] Trend analysis
- [ ] Regression detection
- [ ] Anomaly detection
- [ ] Cost optimization
- [ ] Performance forecasting

---

## Version 4.0

**Focus:** AI-Native Evaluation

### Self-Improving Systems

- [ ] Automated metric selection
- [ ] Adaptive thresholds
- [ ]智能 dataset generation
- [ ] Auto-optimization suggestions

### Advanced Agent Evaluation

- [ ] Autonomous agent evaluation
- [ ] Agent comparison framework
- [ ] Agent evolution tracking
- [ ] Multi-modal agent evaluation

### Research Features

- [ ] Academic paper replication
- [ ] Benchmark datasets
- [ ] Research collaboration tools
- [ ] Paper generation assistance

---

## Long-Term Vision

### The `pytest` of AI Evaluation

OpenAgent Eval aims to become the standard evaluation tool for AI developers:

1. **Ubiquitous** - Used by every AI developer
2. **Extensible** - Rich plugin ecosystem
3. **Reliable** - Trusted for production evaluations
4. **Comprehensive** - Covers all evaluation needs
5. **Accessible** - Easy to learn, powerful to use

### Community Goals

- 10,000+ GitHub stars
- 1,000+ plugin packages
- 100+ contributors
- Active community forum
- Regular conferences/meetups

---

## Contributing to the Roadmap

We welcome community input on the roadmap!

### How to Contribute

1. **Open an Issue** - Suggest new features
2. **Join Discussions** - Participate in roadmap discussions
3. **Submit a PR** - Implement planned features
4. **Share Feedback** - Tell us what you need

### Prioritization Criteria

Features are prioritized based on:

1. **Community Demand** - How many users want it
2. **Impact** - How much it improves the tool
3. **Feasibility** - How difficult it is to implement
4. **Alignment** - How well it fits our vision

---

## Release Schedule

| Version | Target Date | Focus |
|---------|-------------|-------|
| v0.1.0 | 2026-07-08 | Foundation, Data, Metrics, Reports, Providers, Plugins |
| v0.2.0 | 2026-07-10 | CLI Commands, Documentation |
| v0.3.0 | 2026-07-11 | Corpus Health, Diagnosis, Synthesis, Advanced Providers, NLI |
| v1.0 | 2026-12-23 | RAG Evaluation Core (stable) |
| v1.1 | Q4 2026 | CI/CD Integration |
| v2.0 | 2026-12-29 | MCP server, metric group selection |
| v2.x | Q2 2027 | Agent Evaluation |
| v3.0 | Q4 2027 | Enterprise Features |
| v4.0 | 2028 | AI-Native Evaluation |

*Dates are approximate and subject to change based on community feedback and development progress.*
