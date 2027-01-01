"""Provider factory for OpenAgent Eval.

Maps provider configuration to concrete adapter instances. This is the single
place that knows how to construct an ``LLMProvider`` or ``Retriever`` from a
``Config`` object, keeping the rest of the pipeline provider-agnostic (D003).

A ``mock`` provider is built in for dry-run / CI usage when no API keys or
external services are available.
"""

from __future__ import annotations

import inspect
import logging
from importlib.metadata import entry_points
from typing import TYPE_CHECKING, Any

from openagent_eval.exceptions.plugin import PluginValidationError
from openagent_eval.exceptions.provider import ProviderError, ProviderNotFoundError
from openagent_eval.plugins.discovery import ENTRY_POINT_GROUPS
from openagent_eval.plugins.validation import validate_plugin_class
from openagent_eval.providers.base.llm import LLMProvider
from openagent_eval.providers.base.retriever import Retriever
from openagent_eval.providers.models import Document, LLMResponse, TokenUsage
from openagent_eval.providers.retrievers._validation import (
    validate_retriever_settings,
)

if TYPE_CHECKING:
    from openagent_eval.config.models import (
        EmbedderConfig,
        LLMConfig,
        RetrieverConfig,
    )
    from openagent_eval.providers.embedders.base import Embedder

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# LLM provider registry                                                       #
# --------------------------------------------------------------------------- #

_LLM_PROVIDERS: dict[str, str] = {
    "openai": "openagent_eval.providers.llm.openai:OpenAIProvider",
    "gemini": "openagent_eval.providers.llm.gemini:Gemini",
    "anthropic": "openagent_eval.providers.llm.anthropic:Anthropic",
    "bedrock": "openagent_eval.providers.llm.bedrock:Bedrock",
    "groq": "openagent_eval.providers.llm.groq:Groq",
    "openrouter": "openagent_eval.providers.llm.openrouter:OpenRouter",
    "ollama": "openagent_eval.providers.llm.ollama:Ollama",
    "mock": "openagent_eval.providers.llm.mock:MockLLMProvider",
}


def available_llm_providers() -> list[str]:
    """Return every LLM provider name a config can use, plugins included."""
    return _available_names("providers", _LLM_PROVIDERS)


def available_retrievers() -> list[str]:
    """Return every retriever name a config can use, plugins included."""
    return _available_names("retrievers", _RETRIEVER_PROVIDERS)


def _available_names(group: str, built_in: dict[str, str]) -> list[str]:
    entries = entry_points(group=ENTRY_POINT_GROUPS[group])
    return sorted(set(built_in) | {entry.name.lower() for entry in entries})


def _resolve(entry: str) -> type[Any]:
    """Resolve a ``module:Class`` string to a class object."""
    import importlib

    module_path, _, class_name = entry.partition(":")
    module = importlib.import_module(module_path)
    resolved: type[Any] = getattr(module, class_name)
    return resolved


def get_llm_provider(config: LLMConfig) -> LLMProvider:
    """Construct an LLM provider from configuration.

    A provider registered under the ``openagent_eval.providers`` entry-point
    group is used first, so a third-party package can add or replace a
    provider without editing this module. Otherwise the built-in providers
    in ``_LLM_PROVIDERS`` are used.

    Args:
        config: The LLM configuration.

    Returns:
        An instantiated ``LLMProvider``.

    Raises:
        ProviderNotFoundError: If the provider name is unknown.
        ProviderError: If an installed provider plugin can't be loaded or
            fails validation, or two installed plugins share the name.
    """
    key = (config.provider or "").lower().strip()
    # LLMProvider declares no constructor; every provider takes ``config=``.
    provider_cls: Any = _llm_provider_class(key)
    provider: LLMProvider = provider_cls(config=config)
    return provider


def _llm_provider_class(key: str) -> type[LLMProvider]:
    """Load only the selected LLM provider, preferring installed entry points."""
    entries = entry_points(group=ENTRY_POINT_GROUPS["providers"])
    plugin: type[LLMProvider] | None = _load_plugin_class(
        "providers", "LLM provider", key, entries, require_attributes=True
    )
    if plugin is not None:
        return plugin
    if key in _LLM_PROVIDERS:
        return _resolve(_LLM_PROVIDERS[key])
    available = sorted(set(_LLM_PROVIDERS) | {entry.name.lower() for entry in entries})
    raise ProviderNotFoundError(
        provider_name=key,
        details={"available_llm_providers": ", ".join(available)},
    )


def _load_plugin_class(
    group: str,
    label: str,
    key: str,
    entries: Any,
    *,
    require_attributes: bool,
) -> Any:
    """Load and validate the entry point named *key*, or return ``None``.

    Args:
        group: Plugin group used for validation, such as ``providers``.
        label: Human-readable plugin kind used in error messages.
        key: The normalised provider name from the config.
        entries: Entry points installed for the group.
        require_attributes: Whether a missing ``name`` or ``description``
            fails validation.

    Raises:
        ProviderError: If several plugins share the name, or the plugin
            can't be loaded or validated.
    """
    matches = [entry for entry in entries if entry.name.lower() == key]
    if len(matches) > 1:
        raise ProviderError(f"Multiple installed {label}s use this name", key)
    if not matches:
        return None
    entry = matches[0]
    try:
        cls = entry.load()
    except Exception as exc:
        raise ProviderError(f"Cannot load {label} {entry.value}: {exc}", key) from exc
    try:
        return validate_plugin_class(
            group, entry.name, cls, require_attributes=require_attributes
        )
    except PluginValidationError as exc:
        raise ProviderError(str(exc), key) from exc
    except Exception as exc:  # untrusted class code ran during the checks
        raise ProviderError(
            f"Cannot validate {label} {entry.value}: {exc}", key
        ) from exc


# --------------------------------------------------------------------------- #
# Retriever registry                                                         #
# --------------------------------------------------------------------------- #

_RETRIEVER_PROVIDERS: dict[str, str] = {
    "chroma": "openagent_eval.providers.retrievers.chroma:ChromaRetriever",
    "chromadb": "openagent_eval.providers.retrievers.chroma:ChromaRetriever",
    "memory": "openagent_eval.providers.retrievers.memory:MemoryRetriever",
    "bm25": "openagent_eval.providers.retrievers.bm25:BM25Retriever",
    "http": "openagent_eval.providers.retrievers.http:HttpRetriever",
    "qdrant": "openagent_eval.providers.retrievers.qdrant:QdrantRetriever",
    "pinecone": "openagent_eval.providers.retrievers.pinecone:PineconeRetriever",
    "weaviate": "openagent_eval.providers.retrievers.weaviate:WeaviateRetriever",
    "faiss": "openagent_eval.providers.retrievers.faiss:FAISSRetriever",
    "pgvector": "openagent_eval.providers.retrievers.pgvector:PGVectorRetriever",
    "elasticsearch": "openagent_eval.providers.retrievers.elasticsearch:ElasticsearchRetriever",
    "opensearch": "openagent_eval.providers.retrievers.opensearch:OpenSearchRetriever",
    "lancedb": "openagent_eval.providers.retrievers.lancedb:LanceDBRetriever",
    "mock": "openagent_eval.providers.retrievers.mock:MockRetriever",
}


# Built-in retrievers that search only the documents they are given.
_LOCAL_CORPUS_RETRIEVERS = frozenset({"bm25", "memory", "faiss"})


def _retriever_class(key: str) -> type[Retriever]:
    """Load only the selected retriever, preferring installed entry points."""
    entries = entry_points(group=ENTRY_POINT_GROUPS["retrievers"])
    # Retrievers named in config were only required to subclass Retriever
    # before load-time validation existed, so a missing name or description
    # is logged instead of rejected here.
    plugin: type[Retriever] | None = _load_plugin_class(
        "retrievers", "retriever", key, entries, require_attributes=False
    )
    if plugin is not None:
        return plugin
    if key in _RETRIEVER_PROVIDERS:
        try:
            return _resolve(_RETRIEVER_PROVIDERS[key])
        except ModuleNotFoundError as exc:
            package = {
                "chroma": "chromadb",
                "chromadb": "chromadb",
                "memory": "numpy",
            }.get(key, f"openagent-eval[{key}]")
            raise ProviderError(
                f"Missing dependency {exc.name!r}. Install with: pip install {package}",
                key,
            ) from exc
    available = sorted(set(_RETRIEVER_PROVIDERS) | {entry.name for entry in entries})
    raise ProviderNotFoundError(
        provider_name=key, details={"available_retrievers": ", ".join(available)}
    )


def get_retriever(config: RetrieverConfig) -> Retriever:
    """Construct a retriever from configuration.

    If the retriever configuration declares an ``embedder`` and the retriever's
    constructor accepts one, it is built and injected so vector retrievers can
    embed queries/documents locally. Otherwise the configured embedder is
    ignored with a warning.

    Args:
        config: The retriever configuration.

    Returns:
        An instantiated ``Retriever``.

    Raises:
        ProviderNotFoundError: If the retriever name is unknown.
        ProviderError: If ``bm25``, ``memory`` or ``faiss`` has no documents.
    """
    key = (config.provider or "").lower().strip()
    retriever_cls = _retriever_class(key)
    settings = _known_settings(key, retriever_cls, dict(config.settings or {}))

    if config.embedder is not None:
        if _constructor_accepts_embedder(retriever_cls):
            settings.setdefault("embedder", get_embedder(config.embedder))
        else:
            logger.warning(
                "Configured embedder was not passed to the constructor of "
                "retriever '%s', which doesn't seem to take one; it is ignored.",
                key,
            )

    retriever = retriever_cls(**settings)
    _require_documents(key, retriever)
    return retriever


def _known_settings(
    key: str, retriever_cls: type[Retriever], settings: dict[str, Any]
) -> dict[str, Any]:
    """Drop, with a warning, settings the retriever doesn't understand.

    Catches typos before they reach a constructor, which may silently swallow
    unknown kwargs. Retrievers opt in by declaring ``SETTINGS_KEYS``.
    """
    allowed_keys = _declared_settings_keys(retriever_cls)
    if allowed_keys is None:
        if "k" in settings and not _constructor_accepts_k(retriever_cls):
            logger.warning(
                "Setting 'k' was not passed to the constructor of retriever "
                "'%s', which doesn't seem to take it. Retrieval still uses "
                "k=%s. To receive it, the plugin can name 'k' as a constructor "
                "parameter or list it in SETTINGS_KEYS.",
                key,
                settings.pop("k"),
            )
        return settings
    # The pipeline reads ``k`` from the settings, so it is valid for every
    # retriever, even one whose constructor doesn't take it.
    if "k" not in allowed_keys:
        settings.pop("k", None)
    for bad_key in validate_retriever_settings(key, settings, allowed_keys):
        settings.pop(bad_key, None)
    return settings


def _declared_settings_keys(retriever_cls: type[Retriever]) -> Any:
    """Return the ``SETTINGS_KEYS`` that describe the class's constructor.

    Inherited keys don't count once a nearer class defines its own
    ``__init__``, since that constructor may take settings they don't list.
    """
    for cls in retriever_cls.__mro__:
        if "SETTINGS_KEYS" in vars(cls):
            return vars(cls)["SETTINGS_KEYS"]
        if "__init__" in vars(cls):
            return None
    return None


def _constructor_accepts_parameter(
    retriever_cls: type[Retriever],
    name: str,
    *,
    default: bool,
    accept_kwargs: bool = False,
) -> bool:
    """Whether *name* can be passed to the class's constructor.

    A constructor with ``**kwargs`` usually forwards them, so its parents are
    checked too, unless *accept_kwargs* is true: then any constructor with
    ``**kwargs`` accepts *name*. Returns False when a constructor rejects extra
    keywords, and *default* when the walk ends without a constructor naming
    *name*. Reads the code objects because ``inspect.signature`` also evaluates
    annotations, which can fail for names imported for typing only.
    """
    for cls in retriever_cls.__mro__:
        init = vars(cls).get("__init__")
        code = getattr(inspect.unwrap(init), "__code__", None) if init else None
        if code is None:
            continue
        keyword_names = code.co_varnames[
            code.co_posonlyargcount : code.co_argcount + code.co_kwonlyargcount
        ]
        if name in keyword_names:
            return True
        if not code.co_flags & inspect.CO_VARKEYWORDS:
            return False
        if accept_kwargs:
            return True
    return default


def _constructor_accepts_k(retriever_cls: type[Retriever]) -> bool:
    """Whether ``k`` can be passed to the class's constructor."""
    return _constructor_accepts_parameter(retriever_cls, "k", default=True)


def _constructor_accepts_embedder(retriever_cls: type[Retriever]) -> bool:
    """Whether ``embedder`` can be passed to the class's constructor."""
    declared = _declared_settings_keys(retriever_cls)
    if declared is not None and "embedder" in declared:
        return True
    return _constructor_accepts_parameter(
        retriever_cls,
        "embedder",
        default=False,
        accept_kwargs=declared is None,
    )


def _require_documents(key: str, retriever: Retriever) -> None:
    """Reject a built-in local-corpus retriever that has nothing to search.

    Raises:
        ProviderError: If no documents were loaded.
    """
    if key not in _LOCAL_CORPUS_RETRIEVERS:
        return
    # A plugin that replaces one of these names may load its documents later,
    # even if it subclasses the built-in.
    cls = type(retriever)
    if f"{cls.__module__}:{cls.__qualname__}" != _RETRIEVER_PROVIDERS[key]:
        return
    if getattr(retriever, "document_count", None) == 0:
        raise ProviderError(
            "No documents were loaded: set 'documents' or 'documents_path' "
            "in retriever.settings. The 'documents_path' file must be a JSON "
            "list or a JSONL file",
            key,
        )


# --------------------------------------------------------------------------- #
# Embedder registry                                                          #
# --------------------------------------------------------------------------- #

_EMBEDDER_PROVIDERS: dict[str, str] = {
    "sentence_transformers": (
        "openagent_eval.providers.embedders.sentence_transformers:"
        "SentenceTransformerEmbedder"
    ),
    "sentence-transformers": (
        "openagent_eval.providers.embedders.sentence_transformers:"
        "SentenceTransformerEmbedder"
    ),
    "mock": "openagent_eval.providers.embedders.mock:MockEmbedder",
}


def get_embedder(config: EmbedderConfig) -> Embedder:
    """Construct an embedder from configuration.

    Args:
        config: The embedder configuration.

    Returns:
        An instantiated ``Embedder``.

    Raises:
        ProviderNotFoundError: If the embedder name is unknown.
    """
    key = (config.provider or "").lower().strip()
    if key not in _EMBEDDER_PROVIDERS:
        available = ", ".join(sorted(_EMBEDDER_PROVIDERS))
        raise ProviderNotFoundError(
            provider_name=key,
            details={"available_embedders": available},
        )
    embedder_cls = _resolve(_EMBEDDER_PROVIDERS[key])
    settings = dict(config.settings or {})
    allowed_keys = getattr(embedder_cls, "SETTINGS_KEYS", None)
    if allowed_keys is not None:
        for bad_key in settings.keys() - allowed_keys:
            logger.warning(
                "Unknown setting '%s' for embedder '%s'; it will be ignored. "
                "Known settings: %s. The model is set with 'model', not "
                "'settings'.",
                bad_key,
                key,
                ", ".join(sorted(allowed_keys)),
            )
            settings.pop(bad_key)
    embedder: Embedder = embedder_cls(model=config.model, **settings)
    return embedder


__all__ = [
    "Document",
    "LLMProvider",
    "LLMResponse",
    "Retriever",
    "TokenUsage",
    "get_llm_provider",
    "get_retriever",
]
