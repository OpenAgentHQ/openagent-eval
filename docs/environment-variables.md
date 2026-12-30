---
tags:
  - reference
  - configuration
---

# Environment Variables

OpenAgent Eval reads a small, fixed set of environment variables. None are
required to import or install the package — they are consulted at runtime, and
only for the provider or feature you actually use. For Bedrock, Boto3 also
reads AWS settings when it resolves credentials and the region.

Variables fall into two groups:

- **[Provider API keys](#provider-api-keys)** — credentials for hosted LLMs
  and the AWS settings for Bedrock.
- **[Configuration](#configuration)** — where OpenAgent Eval looks for your
  config file, and the Redis cache URL.

## Provider API keys

The five providers in this table each read one API key. If you omit the
key from both the configuration and the environment, the provider raises
`ProviderConnectionError` at initialisation.

| Variable | Controls | Default | Example |
| --- | --- | --- | --- |
| `OPENAI_API_KEY` | API key for the `openai` LLM provider. | *unset* (no default) | `sk-proj-abc123…` |
| `GEMINI_API_KEY` | API key for the `gemini` LLM provider (Google Gemini). | *unset* (no default) | `AIzaSy…` |
| `ANTHROPIC_API_KEY` | API key for the `anthropic` LLM provider. | *unset* (no default) | `sk-ant-api03-…` |
| `GROQ_API_KEY` | API key for the `groq` LLM provider. | *unset* (no default) | `gsk_…` |
| `OPENROUTER_API_KEY` | API key for the `openrouter` LLM provider. | *unset* (no default) | `sk-or-v1-…` |

For these providers, an `api_key` supplied in `config.yaml` or passed
programmatically takes priority over the environment variable.
For example, the OpenAI adapter resolves
`config.api_key or os.getenv("OPENAI_API_KEY")`.

**Where these are read:**

| Variable | Consumed at |
| --- | --- |
| `OPENAI_API_KEY` | `openagent_eval/providers/llm/openai.py:111`, `:116` |
| `GEMINI_API_KEY` | `openagent_eval/providers/llm/gemini.py:123` |
| `ANTHROPIC_API_KEY` | `openagent_eval/providers/llm/anthropic.py:116` |
| `GROQ_API_KEY` | `openagent_eval/providers/llm/groq.py:119`, `:134` |
| `OPENROUTER_API_KEY` | `openagent_eval/providers/llm/openrouter.py:112` |

The same five keys are also checked (without being consumed) by two
diagnostics:

- `oaeval doctor` reports each key's availability —
  `openagent_eval/cli/commands/doctor.py:129–144`.
- Config validation lists missing keys for the selected provider —
  `openagent_eval/config/validator.py:108–125`.

!!! note "Amazon Bedrock uses AWS credentials"
    Leave `llm.api_key` unset for [`bedrock`](providers/llm/bedrock.md).
    Boto3 signs requests using its AWS credential chain, including profiles
    and workload roles. Set `AWS_REGION` to choose the region explicitly
    (`openagent_eval/providers/llm/bedrock.py:119–126`). Otherwise Boto3
    uses `AWS_DEFAULT_REGION` or the region in your active profile.

!!! note "No key required for local models"
    The `ollama` and `mock` providers need no API key. Ollama's server URL is a
    configuration/constructor value (`base_url`, default
    `http://localhost:11434`), not an environment variable.

## Configuration

| Variable | Controls | Default | Example |
| --- | --- | --- | --- |
| `OAEVAL_CONFIG` | Absolute or relative path to the configuration file. When set and pointing at an existing file, it is used ahead of any auto-discovered `config.yaml`/`oaeval.yaml`. | *unset* (falls back to config auto-discovery) | `/etc/oaeval/config.yaml` |
| `OAEVAL_CACHE_URL` | Redis URL for `cache_backend: redis` when `cache_url` isn't set in the config. Use it to keep a Redis password out of `config.yaml`. | *unset* (falls back to `redis://localhost:6379/0`) | `redis://:password@cache.internal:6379/0` |

`OAEVAL_CONFIG` is the first entry in the config-discovery order (see
[Config auto-discovery](cli.md#config-auto-discovery)). If it is set but the
path does not exist, discovery returns no config rather than falling through to
the directory search.

**Where it is read:**

- `openagent_eval/cli/utils/discovery.py:15`, `:33` (the resolution logic).
- `openagent_eval/cli/commands/doctor.py:190` (reported by `oaeval doctor`).

`OAEVAL_CACHE_URL` is read in `build_response_cache` in
`openagent_eval/core/cache.py`, only when `cache: true` and
`cache_backend: redis`.

## How variables reach the process

OpenAgent Eval reads variables straight from the process environment
(`os.environ` / `os.getenv`). A few points worth knowing:

!!! warning "The CLI does not auto-load `.env` files"
    OpenAgent Eval does **not** depend on `python-dotenv`, and neither the
    library nor the `oaeval` CLI loads a `.env` file automatically. To use a
    `.env` file, export it into your shell first (for example
    `set -a; . ./.env; set +a`) or rely on a runner that loads it for you.
    The only place in the repository that parses `.env` directly is the
    developer smoke-test script `scripts/run_real_eval.py:20–25`, which is not
    part of the installed package.

!!! warning "`${VAR}` in `config.yaml` is not expanded"
    Values such as `api_key: ${OPENAI_API_KEY}` in a config file are **not**
    interpolated — the config loader (`openagent_eval/config/loader.py`)
    performs no environment-variable substitution, so the literal string
    `${OPENAI_API_KEY}` would be used as the key. To read a key from the
    environment, omit the `api_key` field entirely and let the provider fall
    back to its environment variable.

## Example: exporting keys

```bash
# Hosted providers — export only the ones you use.
export OPENAI_API_KEY="sk-proj-abc123…"
export ANTHROPIC_API_KEY="sk-ant-api03-…"

# Point OpenAgent Eval at a specific config file.
export OAEVAL_CONFIG="/etc/oaeval/config.yaml"

oaeval doctor        # verify which keys are visible
oaeval run           # config resolved via OAEVAL_CONFIG
```
