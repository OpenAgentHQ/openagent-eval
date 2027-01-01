"""Tests for finding config problems without running an evaluation."""

from __future__ import annotations

import importlib.util
import inspect
import sys
from importlib.metadata import EntryPoint
from typing import TYPE_CHECKING, Any

import pytest

from openagent_eval.config.models import Config
from openagent_eval.config.validator import validate_api_keys
from openagent_eval.core import preflight
from openagent_eval.core.preflight import find_problems
from openagent_eval.providers import factory

if TYPE_CHECKING:
    from pathlib import Path

EMBEDDER = {"provider": "mock", "model": "m"}


@pytest.fixture(autouse=True)
def _in_empty_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def installed(monkeypatch: pytest.MonkeyPatch) -> set[str]:
    """Every package counts as installed, except those added to this set."""
    missing: set[str] = set()
    monkeypatch.setattr(preflight, "is_installed", lambda name: name not in missing)
    return missing


def make_config(**overrides: Any) -> Config:
    values: dict[str, Any] = {
        "dataset": {"path": "data.json"},
        "llm": {"provider": "mock", "model": "m"},
        "retriever": {"provider": "mock"},
        "metrics": {"generation": ["exact_match"]},
        **overrides,
    }
    return Config.model_validate(values)


def test_a_working_config_has_no_problems() -> None:
    assert find_problems(make_config()) == []


def test_unknown_names_are_reported() -> None:
    config = make_config(
        llm={"provider": "opnai", "model": "m"},
        retriever={"provider": "chrmoa", "embedder": {"provider": "x", "model": "m"}},
        metrics={"generation": ["exact_mach"]},
    )

    problems = " ".join(find_problems(config))

    for name in ("opnai", "chrmoa", "exact_mach", "Unknown embedder 'x'"):
        assert name in problems


@pytest.mark.usefixtures("installed")
def test_names_are_read_as_the_run_reads_them() -> None:
    config = make_config(
        llm={"provider": " OpenAI ", "model": "m"}, retriever={"provider": " Mock "}
    )

    assert find_problems(config) == []


@pytest.mark.parametrize(
    "llm",
    [
        {"provider": "mock", "model": "mock"},
        {"provider": "openai", "model": "m"},
        {"provider": "openai", "model": "m", "api_key": "llm-only-test-key"},
    ],
)
def test_embedder_needs_its_own_environment_key(
    monkeypatch: pytest.MonkeyPatch, llm: dict[str, str]
) -> None:
    config = make_config(
        llm=llm,
        retriever={"provider": "memory", "embedder": {"provider": "openai"}},
    )
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert validate_api_keys(config) == ["OPENAI_API_KEY"]
    monkeypatch.setenv("OPENAI_API_KEY", "test-only")
    assert validate_api_keys(config) == []


@pytest.mark.parametrize(
    "provider",
    ["mock", "bm25", "http", "chroma", "chromadb", "elasticsearch", "opensearch"],
)
def test_unused_embedder_needs_no_key_or_sdk(
    installed: set[str], monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    installed.add("openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    config = make_config(
        retriever={"provider": provider, "embedder": {"provider": "openai"}}
    )
    assert validate_api_keys(config) == []
    assert not any("openai" in problem for problem in find_problems(config))


@pytest.mark.parametrize("provider", ["weaviate", "elasticsearch", "opensearch"])
def test_query_embeddings_need_a_key_and_sdk(
    installed: set[str], monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    installed.add("openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    config = make_config(
        retriever={
            "provider": provider,
            "settings": {} if provider == "weaviate" else {"mode": "knn"},
            "embedder": {"provider": "openai"},
        }
    )
    assert validate_api_keys(config) == ["OPENAI_API_KEY"]
    assert any("openai" in problem for problem in find_problems(config))


@pytest.mark.parametrize("provider", ["mock", "memory", "custom"])
@pytest.mark.parametrize("accepts", [False, True])
def test_plugin_embedder_is_checked_only_at_construction(
    installed: set[str], monkeypatch: pytest.MonkeyPatch, provider: str, accepts: bool
) -> None:
    from openagent_eval.exceptions.provider import (
        ProviderConnectionError,
        ProviderError,
    )
    from openagent_eval.providers.retrievers.mock import MockRetriever

    class IgnoresEmbedder(MockRetriever):
        def __init__(self) -> None:
            super().__init__()

    class AcceptsEmbedder(MockRetriever):
        def __init__(self, *, embedder: Any) -> None:
            super().__init__()
            self.embedder = embedder

    def entries(group: str) -> list[EntryPoint]:
        if group == preflight.ENTRY_POINT_GROUPS["retrievers"]:
            return [EntryPoint(provider, "plugin:Mine", group)]
        return []

    loaded: list[str] = []

    def load(entry: EntryPoint) -> type[MockRetriever]:
        loaded.append(entry.name)
        return AcceptsEmbedder if accepts else IgnoresEmbedder

    monkeypatch.setattr(importlib.metadata, "entry_points", entries)
    monkeypatch.setattr(preflight, "entry_points", entries)
    monkeypatch.setattr(factory, "entry_points", entries)
    monkeypatch.setattr(EntryPoint, "load", load)
    installed.add("openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    config = make_config(
        retriever={"provider": provider, "embedder": {"provider": "openai"}}
    )
    assert validate_api_keys(config) == []
    assert find_problems(config) == []
    assert loaded == []

    if accepts:
        with pytest.raises(ProviderConnectionError, match="OPENAI_API_KEY"):
            factory.get_retriever(config.retriever)
    else:
        assert isinstance(factory.get_retriever(config.retriever), IgnoresEmbedder)
    assert loaded == [provider]

    monkeypatch.setenv("OPENAI_API_KEY", "test-plugin-key")
    monkeypatch.setitem(sys.modules, "openai", None)
    if accepts:
        with pytest.raises(ProviderError, match="openai package"):
            factory.get_retriever(config.retriever)
    else:
        assert isinstance(factory.get_retriever(config.retriever), IgnoresEmbedder)


def test_openai_embedder_needs_only_its_own_sdk(installed: set[str]) -> None:
    config = make_config(
        retriever={
            "provider": "memory",
            "settings": {"documents": [{"content": "example"}]},
            "embedder": {"provider": " OpenAI "},
        }
    )
    installed.add("sentence_transformers")
    assert find_problems(config) == []
    installed.add("openai")
    assert find_problems(config) == [
        "Embedder 'openai' needs the package openai, which isn't installed"
    ]


def test_missing_packages_are_reported(installed: set[str]) -> None:
    installed |= {"groq", "chromadb"}
    config = make_config(
        llm={"provider": "groq", "model": "m"},
        retriever={"provider": "chroma", "settings": {"collection_name": "c"}},
    )

    problems = find_problems(config)

    assert len(problems) == 2
    assert "'groq' needs the package groq" in problems[0]
    assert "'chroma' needs the package chromadb" in problems[1]


@pytest.mark.usefixtures("installed")
@pytest.mark.parametrize(
    ("retriever", "problem"),
    [
        ({"provider": "chroma"}, "collection_name"),
        ({"provider": "http"}, "url"),
        ({"provider": "bm25"}, "documents"),
        ({"provider": "bm25", "settings": {"documents_path": "no.json"}}, "no.json"),
        (
            {"provider": "memory", "settings": {"documents": [{"content": "c"}]}},
            "retriever.embedder",
        ),
        (
            {"provider": "elasticsearch", "settings": {"index": "i", "mode": "knn"}},
            "retriever.embedder",
        ),
    ],
)
def test_incomplete_retrievers_are_reported(
    retriever: dict[str, Any], problem: str
) -> None:
    (found,) = find_problems(make_config(retriever=retriever))

    assert problem in found


@pytest.mark.usefixtures("installed")
def test_a_complete_retriever_is_accepted(tmp_path: Path) -> None:
    (tmp_path / "docs.json").write_text('[{"content": "c"}]', encoding="utf-8")
    settings = {"documents_path": "docs.json"}
    retriever = {"provider": "memory", "settings": settings, "embedder": EMBEDDER}

    assert find_problems(make_config(retriever=retriever)) == []


def test_the_default_retriever_only_matters_if_it_is_used(installed: set[str]) -> None:
    installed.add("chromadb")
    values = {"dataset": {"path": "d"}, "llm": {"provider": "mock", "model": "m"}}

    generation_only = Config.model_validate(
        {**values, "metrics": {"generation": ["exact_match"]}}
    )
    with_retrieval = Config.model_validate(
        {**values, "metrics": {"retrieval": ["mrr"]}}
    )

    assert find_problems(generation_only) == []
    assert any("chromadb" in problem for problem in find_problems(with_retrieval))


def test_installed_plugins_are_accepted_without_loading_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def entries(group: str) -> list[EntryPoint]:
        return [EntryPoint("mine", "package_that_does_not_exist:Mine", group)]

    monkeypatch.setattr(preflight, "entry_points", entries)
    config = make_config(
        llm={"provider": "Mine", "model": "m"}, retriever={"provider": "mine"}
    )

    assert find_problems(config) == []


@pytest.mark.parametrize(
    ("agent", "problem"),
    [
        (None, "agent.target"),
        ({"target": "gone.py:Agent"}, "gone.py"),
        ({"target": "no_such_package_xyz.mod:Agent"}, "no_such_package_xyz"),
        ({"target": "agent.py:Agent", "tools": "gone.py:TOOLS"}, "gone.py"),
    ],
)
def test_missing_agent_code_is_reported(
    tmp_path: Path, agent: dict[str, Any] | None, problem: str
) -> None:
    # Would fail if it were imported.
    (tmp_path / "agent.py").write_text("raise SystemExit", encoding="utf-8")

    (found,) = find_problems(make_config(pipeline="agent", agent=agent))

    assert problem in found


def test_requirements_match_the_built_in_providers() -> None:
    assert preflight.RETRIEVERS.keys() == factory._RETRIEVER_PROVIDERS.keys()
    assert preflight.LLM_PACKAGES.keys() <= factory._LLM_PROVIDERS.keys()
    for name, needs in preflight.RETRIEVERS.items():
        if importlib.util.find_spec("chromadb") is None and name.startswith("chroma"):
            continue
        cls = factory._resolve(factory._RETRIEVER_PROVIDERS[name])
        required = {
            parameter.name
            for parameter in inspect.signature(cls.__init__).parameters.values()
            if parameter.default is parameter.empty
            and parameter.kind is parameter.POSITIONAL_OR_KEYWORD
            and parameter.name != "self"
        }
        assert set(needs.settings) == required, name
