"""Find config problems that would stop or spoil a run, without running it.

Nothing here calls a provider, or imports a plugin or code from the project.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from importlib.metadata import entry_points
from pathlib import Path
from typing import TYPE_CHECKING

from openagent_eval.config.validator import uses_configured_embedder, uses_retriever
from openagent_eval.metrics import METRIC_REGISTRY
from openagent_eval.plugins.discovery import ENTRY_POINT_GROUPS
from openagent_eval.providers.factory import (
    _EMBEDDER_PROVIDERS,
    _LLM_PROVIDERS,
)

if TYPE_CHECKING:
    from openagent_eval.config.models import Config, RetrieverConfig


@dataclass(frozen=True)
class RetrieverNeeds:
    """What a built-in retriever can't work without."""

    packages: tuple[str, ...] = ()
    settings: tuple[str, ...] = ()
    embedder: bool = False
    documents: bool = False


LLM_PACKAGES: dict[str, tuple[str, ...]] = {
    "openai": ("openai", "tiktoken"),
    "gemini": ("google.genai",),
    "anthropic": ("anthropic",),
    "bedrock": ("boto3",),
    "groq": ("groq",),
}

RETRIEVERS: dict[str, RetrieverNeeds] = {
    "chroma": RetrieverNeeds(("chromadb",), ("collection_name",)),
    "chromadb": RetrieverNeeds(("chromadb",), ("collection_name",)),
    "memory": RetrieverNeeds(("numpy",), embedder=True, documents=True),
    "bm25": RetrieverNeeds(("numpy", "rank_bm25"), documents=True),
    "http": RetrieverNeeds(settings=("url",)),
    "qdrant": RetrieverNeeds(("qdrant_client",), ("collection_name",), embedder=True),
    "pinecone": RetrieverNeeds(("pinecone",), ("index_name",), embedder=True),
    "weaviate": RetrieverNeeds(("weaviate",), ("collection",)),
    "faiss": RetrieverNeeds(("numpy", "faiss"), embedder=True, documents=True),
    "pgvector": RetrieverNeeds(("psycopg",), ("table",), embedder=True),
    # These two need an embedder only in knn mode.
    "elasticsearch": RetrieverNeeds(("elasticsearch",), ("index",)),
    "opensearch": RetrieverNeeds(("opensearchpy",), ("index",)),
    "lancedb": RetrieverNeeds(("lancedb",), ("uri", "table"), embedder=True),
    "mock": RetrieverNeeds(),
}


def find_problems(config: Config) -> list[str]:
    """List what is wrong with a config's metrics, providers and agent code."""
    metrics = config.metrics
    names = (
        *metrics.retrieval,
        *metrics.generation,
        *metrics.performance,
        *metrics.cost,
        *metrics.agent,
    )
    problems = [
        f"Unknown metric '{name}'" for name in names if name not in METRIC_REGISTRY
    ]
    if config.pipeline == "agent":
        return problems + _agent_problems(config)
    problems += _llm_problems(config.llm.provider)
    if uses_retriever(config):
        problems += _retriever_problems(config.retriever)
    return problems


def is_installed(package: str) -> bool:
    """Whether a package can be imported, without importing it."""
    try:
        return importlib.util.find_spec(package) is not None
    except (ImportError, ValueError):
        return False


def has_plugin(group: str, name: str) -> bool:
    """Whether an installed plugin provides ``name``, without loading it."""
    entries = entry_points(group=ENTRY_POINT_GROUPS[group])
    return any(entry.name.lower() == name for entry in entries)


def _llm_problems(provider: str) -> list[str]:
    name = provider.lower().strip()
    if has_plugin("providers", name):
        return []
    if name not in _LLM_PROVIDERS:
        known = ", ".join(sorted(_LLM_PROVIDERS))
        return [f"Unknown LLM provider '{name}'. Built-in providers: {known}"]
    return _missing_packages("LLM provider", name, LLM_PACKAGES.get(name, ()))


def _retriever_problems(config: RetrieverConfig) -> list[str]:
    name = config.provider.lower().strip()
    problems = _embedder_problems(config)
    if has_plugin("retrievers", name):
        return problems
    if name not in RETRIEVERS:
        known = ", ".join(sorted(RETRIEVERS))
        return [
            f"Unknown retriever '{name}'. Built-in retrievers: {known}",
            *problems,
        ]
    needs, settings = RETRIEVERS[name], config.settings
    problems += _missing_packages("Retriever", name, needs.packages)
    problems += [
        f"Retriever '{name}' needs '{setting}' in retriever.settings"
        for setting in needs.settings
        if setting not in settings
    ]
    knn = name in {"elasticsearch", "opensearch"} and settings.get("mode") == "knn"
    if (needs.embedder or knn) and config.embedder is None:
        problems.append(f"Retriever '{name}' needs retriever.embedder")
    if needs.documents and not settings.get("documents"):
        path = settings.get("documents_path")
        if not path:
            problems.append(
                f"Retriever '{name}' needs 'documents' or 'documents_path' in "
                "retriever.settings"
            )
        elif not Path(path).is_file():
            problems.append(f"The retriever's documents_path doesn't exist: {path}")
    return problems


def _embedder_problems(config: RetrieverConfig) -> list[str]:
    if config.embedder is None:
        return []
    name = config.embedder.provider.lower().strip()
    if name not in _EMBEDDER_PROVIDERS:
        known = ", ".join(sorted(_EMBEDDER_PROVIDERS))
        return [f"Unknown embedder '{name}'. Built-in embedders: {known}"]
    if not uses_configured_embedder(config):
        return []
    if name == "openai":
        return _missing_packages("Embedder", name, ("openai",))
    packages = () if name == "mock" else ("sentence_transformers",)
    return _missing_packages("Embedder", name, packages)


def _missing_packages(kind: str, name: str, packages: tuple[str, ...]) -> list[str]:
    return [
        f"{kind} '{name}' needs the package {package}, which isn't installed"
        for package in packages
        if not is_installed(package)
    ]


def _agent_problems(config: Config) -> list[str]:
    if config.agent is None or config.agent.target is None:
        return ["pipeline 'agent' needs agent.target, such as 'my_agent.py:MyAgent'"]
    problems = []
    for field, path in (("target", config.agent.target), ("tools", config.agent.tools)):
        module = (path or "").rpartition(":")[0]
        if not module:
            continue
        if module.endswith(".py"):
            if not Path(module).is_file():
                problems.append(f"agent.{field}: file {module!r} doesn't exist")
        # Looking further into a package would import it.
        elif not is_installed(module.partition(".")[0]):
            problems.append(f"agent.{field}: module {module!r} isn't installed")
    return problems
