"""Resolve LLM providers through installed distribution metadata."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from openagent_eval.config.models import LLMConfig
from openagent_eval.exceptions.provider import (
    ProviderError,
    ProviderExecutionError,
    ProviderNotFoundError,
)
from openagent_eval.providers.base.llm import LLMProvider
from openagent_eval.providers.factory import _LLM_PROVIDERS, get_llm_provider
from openagent_eval.providers.llm.mock import MockLLMProvider


class EchoProvider(LLMProvider):
    """A third-party provider that implements only the abstract methods."""

    name = "echo"
    description = "Echoes the prompt back"

    def __init__(self, config: Any = None) -> None:
        self.config = config

    async def generate(self, prompt: str, **kwargs: Any) -> str:
        return f"echo: {prompt}"

    async def get_token_count(self, text: str) -> int:
        return len(text.split())


class ReplacementMock(MockLLMProvider):
    """Registered under a built-in name to check that plugins come first."""


class NamelessProvider(LLMProvider):
    def __init__(self, config: Any = None) -> None:
        self.config = config

    async def generate(self, prompt: str, **kwargs: Any) -> str:
        return prompt

    async def get_token_count(self, text: str) -> int:
        return 0


class _ExplodingMeta(type(LLMProvider)):
    @property
    def name(self):
        raise RuntimeError("lazy name failed")


class ExplodingProvider(LLMProvider, metaclass=_ExplodingMeta):
    async def generate(self, prompt: str, **kwargs: Any) -> str:
        return prompt

    async def get_token_count(self, text: str) -> int:
        return 0


@pytest.fixture
def installed_providers(tmp_path, monkeypatch):
    dist = tmp_path / "echo_llm-1.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: echo-llm\nVersion: 1.0\n"
    )
    (dist / "entry_points.txt").write_text(
        "[openagent_eval.providers]\n"
        f"echo = {__name__}:EchoProvider\n"
        f"mock = {__name__}:ReplacementMock\n"
        f"nameless = {__name__}:NamelessProvider\n"
        f"exploding = {__name__}:ExplodingProvider\n"
        "unavailable = missing_llm_package:Provider\n"
        "invalid = builtins:str\n"
        "duplicate = builtins:int\n"
        "Duplicate = builtins:str\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))


def test_plugin_resolves_without_factory_changes(installed_providers):
    config = LLMConfig(provider=" Echo ", model="echo-1")
    provider = get_llm_provider(config)
    assert isinstance(provider, EchoProvider)
    assert provider.config is config


def test_plugin_precedes_builtin(installed_providers):
    provider = get_llm_provider(LLMConfig(provider="mock", model="mock-model"))
    assert isinstance(provider, ReplacementMock)


@pytest.mark.parametrize("name", sorted(set(_LLM_PROVIDERS) - {"mock"}))
def test_builtin_providers_still_resolve(installed_providers, name, monkeypatch):
    from openagent_eval.providers import factory

    resolved: list[str] = []

    def fake_resolve(entry: str) -> Any:
        resolved.append(entry)
        return lambda config: config

    monkeypatch.setattr(factory, "_resolve", fake_resolve)
    get_llm_provider(
        LLMConfig(
            provider=name,
            model="m",
            base_url="http://localhost:8000/v1"
            if name == "openai_compatible"
            else None,
        )
    )
    assert resolved == [_LLM_PROVIDERS[name]]


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("unavailable", "Cannot load LLM provider"),
        ("invalid", "must subclass .*LLMProvider"),
        ("duplicate", "Multiple installed LLM providers"),
        ("nameless", "name"),
        ("exploding", "Cannot validate LLM provider .*lazy name failed"),
    ],
)
def test_invalid_plugin_reports_reason(installed_providers, name, message):
    with pytest.raises(ProviderError, match=message):
        get_llm_provider(LLMConfig(provider=name, model="m"))


def test_unknown_name_lists_plugins_and_builtins(installed_providers):
    with pytest.raises(ProviderNotFoundError) as error:
        get_llm_provider(LLMConfig(provider="absent", model="m"))
    choices = error.value.details["available_llm_providers"].split(", ")
    assert {"echo", "openai", "mock"} <= set(choices)


def test_unknown_name_without_plugins():
    with pytest.raises(ProviderNotFoundError) as error:
        get_llm_provider(LLMConfig(provider="absent", model="m"))
    assert "openai" in error.value.details["available_llm_providers"]


def test_default_generate_with_usage_counts_tokens(installed_providers):
    provider = get_llm_provider(LLMConfig(provider="echo", model="echo-1"))
    response = asyncio.run(provider.generate_with_usage("two words", ground_truth="x"))
    assert response.content == "echo: two words"
    assert response.provider == "echo"
    assert response.model == "echo-1"
    assert response.usage.prompt_tokens == 2
    assert response.usage.completion_tokens == 3
    assert response.usage.total_tokens == 5
    assert response.latency_ms >= 0.0


class _NoConfigProvider(EchoProvider):
    def __init__(self) -> None:
        super().__init__(config=None)


class _BrokenCountProvider(EchoProvider):
    async def get_token_count(self, text: str) -> int:
        raise RuntimeError("tokenizer missing")


def test_default_generate_with_usage_falls_back_to_provider_name() -> None:
    response = asyncio.run(_NoConfigProvider().generate_with_usage("hi"))
    assert response.model == "echo"


def test_default_generate_with_usage_reports_failed_token_count() -> None:
    provider = _BrokenCountProvider(LLMConfig(provider="echo", model="echo-1"))
    with pytest.raises(ProviderExecutionError, match="tokenizer missing") as error:
        asyncio.run(provider.generate_with_usage("hi"))
    assert isinstance(error.value.__cause__, RuntimeError)
