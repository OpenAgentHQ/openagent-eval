"""API keys must never reach an error message, a report or a log."""

from __future__ import annotations

import traceback

import httpx
import pytest
from pydantic import ValidationError

from openagent_eval.config.models import Config, LLMConfig
from openagent_eval.exceptions.provider import ProviderConnectionError
from openagent_eval.providers.factory import (
    _LLM_PROVIDERS,
    _RETRIEVER_PROVIDERS,
    _resolve,
)
from openagent_eval.providers.llm.openrouter import OpenRouter

SECRET = "FAKESECRET"
KEY_VARIABLES = {
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "groq": "GROQ_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}


def everything_shown(error: BaseException) -> str:
    """The message, details and traceback, including the errors that caused it."""
    details = getattr(error, "details", "")
    return f"{error} {details!r} {''.join(traceback.format_exception(error))}"


@pytest.mark.parametrize("name", KEY_VARIABLES)
@pytest.mark.parametrize(
    "key", [f"sk-1\n{SECRET}", f"sk 1{SECRET}", f"sk-{SECRET}\u201d", f"sk\0{SECRET}"]
)
@pytest.mark.parametrize("source", ["argument", "config", "environment"])
def test_unusable_keys_are_refused_without_showing_them(
    name: str, key: str, source: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = _resolve(_LLM_PROVIDERS[name])
    monkeypatch.delenv(KEY_VARIABLES[name], raising=False)
    if source == "argument":
        arguments = {"api_key": key}
    elif source == "config":
        config = LLMConfig(provider=name, model="m", api_key=key)
        arguments = {"config": config}
    elif "\0" in key:
        pytest.skip("environment variables can't contain a null character")
    else:
        monkeypatch.setenv(KEY_VARIABLES[name], key)
        arguments = {}

    with pytest.raises(ProviderConnectionError, match="API key contains") as caught:
        provider(**arguments)

    assert SECRET not in everything_shown(caught.value)


@pytest.mark.parametrize("name", KEY_VARIABLES)
def test_blank_keys_are_refused(name: str) -> None:
    with pytest.raises(ProviderConnectionError, match="API key"):
        _resolve(_LLM_PROVIDERS[name])(api_key="  \n")


@pytest.mark.parametrize("key", [f"{SECRET} ", f"{SECRET}\n", f"\t{SECRET}\r\n"])
def test_space_around_a_key_is_ignored(key: str) -> None:
    headers = OpenRouter(api_key=key)._build_headers()

    assert headers["Authorization"] == f"Bearer {SECRET}"


async def test_a_rejected_header_is_not_quoted(monkeypatch: pytest.MonkeyPatch) -> None:
    """Covers a key that the first check lets through but httpx doesn't."""
    provider = OpenRouter(api_key="placeholder")
    monkeypatch.setattr(provider, "api_key", f"{SECRET}\n")

    with pytest.raises(ProviderConnectionError) as caught:
        await provider.generate("hi")

    assert SECRET not in everything_shown(caught.value)
    assert not isinstance(caught.value.__cause__, httpx.LocalProtocolError)


@pytest.mark.parametrize("key", [f"1\n{SECRET}", f"1 {SECRET}", f"{SECRET}\u201d"])
@pytest.mark.parametrize(
    ("name", "arguments"),
    [("qdrant", {"collection_name": "c"}), ("weaviate", {"collection": "C"})],
)
def test_unusable_retriever_keys_are_refused_without_showing_them(
    name: str, arguments: dict[str, str], key: str
) -> None:
    retriever = _resolve(_RETRIEVER_PROVIDERS[name])

    with pytest.raises(ProviderConnectionError, match="API key contains") as caught:
        retriever(embedder=object(), api_key=key, **arguments)

    assert SECRET not in everything_shown(caught.value)


@pytest.mark.parametrize(
    "llm",
    [
        {"provider": "openai", "api_key": f"sk-{SECRET}"},
        {"provider": "openai", "model": "m", "api_key": SECRET[:9]},
    ],
    ids=["model missing", "key too short"],
)
def test_config_errors_do_not_show_the_key(llm: dict[str, str]) -> None:
    for build in (
        lambda: Config(llm=llm, dataset={"path": "d"}),
        lambda: LLMConfig(**llm),
    ):
        with pytest.raises(ValidationError) as caught:
            build()

        assert SECRET[:9] not in everything_shown(caught.value)
