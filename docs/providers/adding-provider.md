# Adding an LLM provider

A package can add an LLM provider to OpenAgent Eval without changing this repository. Register the class under the `openagent_eval.providers` entry-point group, install the package next to `openagent-eval`, and name it in `config.yaml`.

## 1. Write the provider

Subclass `LLMProvider`, set `name` and `description`, and implement `generate` and `get_token_count`. The constructor receives the `LLMConfig` from your config as `config`.

```python
from typing import Any

from openagent_eval.config.models import LLMConfig
from openagent_eval.providers.base.llm import LLMProvider


class AcmeProvider(LLMProvider):
    name = "acme"
    description = "Acme hosted models"

    def __init__(self, config: LLMConfig) -> None:
        self.config = config

    async def generate(self, prompt: str, **kwargs: Any) -> str:
        ...  # call your API and return the answer text

    async def get_token_count(self, text: str) -> int:
        return len(text.split())
```

The evaluation pipeline calls `generate_with_usage`. The default implementation times `generate` and counts prompt and completion tokens with `get_token_count`. If your API returns exact token usage, override `generate_with_usage` and return an `LLMResponse` built from it, so cost estimates use the real numbers.

## 2. Register the entry point

In your package's `pyproject.toml`:

```toml
[project.entry-points."openagent_eval.providers"]
acme = "acme_oaeval.provider:AcmeProvider"
```

The entry-point name is the value of `llm.provider`. Names are matched without regard to case.

## 3. Use it

```yaml
llm:
  provider: acme
  model: acme-large
```

## How the provider is chosen

- An installed entry point with the configured name is used first, so a plugin can also replace a built-in provider such as `openai`.
- Otherwise the built-in providers are used.
- If two installed packages register the same name, or the plugin can't be imported or fails the load-time checks in [plugin development](../plugin-development.md), the run stops with a `ProviderError` that gives the reason.
- An unknown name raises `ProviderNotFoundError`, which lists the built-in and installed providers.
