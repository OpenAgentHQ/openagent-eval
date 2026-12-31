# LLM Providers

LLM providers generate the answers that OpenAgent Eval scores. Choose the one you
already use in production and configure its credentials.

## Which one should a beginner pick?

- **Never used one before?** Start with [`mock`](mock.md) — zero setup, runs offline.
- **Want the easiest real cloud LLM?** Use [`openai`](openai.md) (`gpt-4o-mini` is cheap and fast).
- **Prefer open-weight models, fully local?** Use [`ollama`](ollama.md) — no API key.
- **Want many models through one key?** Use [`openrouter`](openrouter.md).

## Comparison matrix

| Provider | Install extra | API key env var | Default model | Needs key? |
|----------|---------------|----------------|---------------|-----------|
| [OpenAI-compatible](openai-compatible.md) | `openagent-eval[providers]` | Explicit only | Server model ID | Optional |
| [OpenAI](openai.md) | `openagent-eval[providers]` | `OPENAI_API_KEY` | `gpt-4o` | ✅ |
| [Anthropic](anthropic.md) | `openagent-eval[providers]` | `ANTHROPIC_API_KEY` | `claude-sonnet-5-5` | ✅ |
| [Amazon Bedrock](bedrock.md) | `openagent-eval[bedrock]` | AWS credential chain | Supply a model or inference profile | ❌ |
| [Gemini](gemini.md) | `openagent-eval[providers]` | `GEMINI_API_KEY` | `gemini-2.5-flash` | ✅ |
| [Groq](groq.md) | `openagent-eval[providers]` | `GROQ_API_KEY` | `openai/gpt-oss-120b` | ✅ |
| [OpenRouter](openrouter.md) | *(none — uses `httpx`)* | `OPENROUTER_API_KEY` | `openai/gpt-4o-mini` | ✅ |
| [Ollama](ollama.md) | *(none — uses `httpx`)* | — (local) | `llama3.2` | ❌ |
| [Mock](mock.md) | *(built-in)* | — | `mock-model` | ❌ |

## Common configuration

Choose a provider and model, then set the options that provider supports.
The following example uses OpenAI.

```yaml title="config.yaml"
llm:
  provider: openai          # one of the names above
  model: gpt-4o-mini        # any model the provider supports
  temperature: 0.0          # 0.0 disables randomness (recommended for eval)
  api_key: sk-...           # optional; falls back to the env var
```

| Setting | Type | Default | Notes |
|---------|------|---------|-------|
| `provider` | `str` | — | Required. One of the names in the matrix. |
| `model` | `str` | provider-specific | Model id, e.g. `gpt-4o-mini`, `claude-sonnet-5-5`. |
| `temperature` | `float` \| `null` | `null` for Bedrock, otherwise `0.0` | Bedrock uses the model default when omitted or `null`. Set `0.0` to `1.0` only if the model supports it. Other providers accept `0.0` to `2.0`. Anthropic ignores this setting. |
| `api_key` | `str` \| `null` | `null` | For `openai_compatible`, omit for keyless servers or set an explicit key of any length. Other key-based providers read their environment variable if omitted. A supplied key needs at least 10 characters. Leave this unset for [Bedrock](bedrock.md), which uses AWS credentials. |
| `max_tokens` | `int \| null` | provider-specific | Caps completion length. Anthropic requires it (default 16000). |

## Next steps

- Pick a provider above and open its page for a full walkthrough.
- Pair your LLM with a retriever from [../retrievers/index.md](../retrievers/index.md).
- Need embeddings? See [../embedders/index.md](../embedders/index.md).
