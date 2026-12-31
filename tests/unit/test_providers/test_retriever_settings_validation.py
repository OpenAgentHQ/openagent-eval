"""Tests for early validation of retriever ``settings`` keys (issue #116)."""

from __future__ import annotations

import inspect
import logging
from typing import Any

import pytest

from openagent_eval.config.models import (
    Config,
    DatasetConfig,
    EmbedderConfig,
    LLMConfig,
    MetricsConfig,
    ReportConfig,
    RetrieverConfig,
)
from openagent_eval.core.engine import Engine
from openagent_eval.exceptions.provider import ProviderConnectionError, ProviderError
from openagent_eval.providers import factory
from openagent_eval.providers.factory import get_retriever
from openagent_eval.providers.retrievers._validation import (
    validate_retriever_settings,
)

CHROMA_KEYS = {"collection_name", "persist_directory", "distance_fn"}
LOCAL_CORPUS_RETRIEVERS = ["bm25", "memory", "faiss"]
MOCK_EMBEDDER = EmbedderConfig(provider="mock", model="mock")


class TestValidateRetrieverSettings:
    """Unit tests for the validation helper in isolation."""

    def test_unknown_key_is_reported_and_named(self, caplog):
        with caplog.at_level(logging.WARNING):
            unknown = validate_retriever_settings(
                "chroma", {"collectoin_name": "docs"}, CHROMA_KEYS
            )

        assert unknown == ["collectoin_name"]
        assert "collectoin_name" in caplog.text
        # The suggestion points at the closest real key.
        assert "Did you mean 'collection_name'?" in caplog.text

    def test_all_known_keys_pass(self, caplog):
        with caplog.at_level(logging.WARNING):
            unknown = validate_retriever_settings(
                "chroma",
                {
                    "collection_name": "docs",
                    "persist_directory": "./db",
                    "distance_fn": "cosine",
                },
                CHROMA_KEYS,
            )

        assert unknown == []
        assert "Unknown setting" not in caplog.text

    def test_unknown_key_without_close_match_has_no_suggestion(self, caplog):
        with caplog.at_level(logging.WARNING):
            unknown = validate_retriever_settings("chroma", {"zzzzzz": 1}, CHROMA_KEYS)

        assert unknown == ["zzzzzz"]
        assert "zzzzzz" in caplog.text
        assert "Did you mean" not in caplog.text


class TestFactorySettingsValidation:
    """The factory wires validation into ``get_retriever`` before build."""

    def test_typo_in_qdrant_settings_warns_with_suggestion(self, caplog):
        cfg = RetrieverConfig(
            provider="qdrant",
            settings={"collection_name": "docs", "collectoin_name": "docs"},
        )
        # qdrant still errors (no embedder); validation runs first.
        with (
            caplog.at_level(logging.WARNING),
            pytest.raises(ProviderConnectionError),
        ):
            get_retriever(cfg)

        assert "collectoin_name" in caplog.text
        assert "Did you mean 'collection_name'?" in caplog.text

    def test_known_qdrant_settings_emit_no_unknown_warning(self, caplog):
        cfg = RetrieverConfig(
            provider="qdrant",
            settings={
                "collection_name": "docs",
                "url": "http://localhost:6333",
                "prefer_grpc": True,
                "distance": "Cosine",
                "content_field": "text",
            },
        )
        with (
            caplog.at_level(logging.WARNING),
            pytest.raises(ProviderConnectionError),
        ):
            get_retriever(cfg)

        assert "Unknown setting" not in caplog.text

    def test_chroma_declares_expected_settings_keys(self):
        pytest.importorskip("chromadb")
        from openagent_eval.providers.retrievers.chroma import ChromaRetriever

        assert set(ChromaRetriever.SETTINGS_KEYS) == CHROMA_KEYS


@pytest.mark.parametrize("provider", sorted(factory._RETRIEVER_PROVIDERS))
def test_settings_keys_match_constructor_parameters(provider):
    if provider.startswith("chroma"):
        pytest.importorskip("chromadb")
    retriever_cls = factory._resolve(factory._RETRIEVER_PROVIDERS[provider])
    parameters = inspect.signature(retriever_cls.__init__).parameters.values()
    named = {p.name for p in parameters if p.name != "self" and p.kind != p.VAR_KEYWORD}

    assert named == retriever_cls.SETTINGS_KEYS


class _NoKRetriever:
    """Stands in for a retriever, such as Chroma, whose constructor has no ``k``."""

    SETTINGS_KEYS = frozenset({"collection_name"})

    def __init__(self, collection_name: str = "docs") -> None:
        self.collection_name = collection_name


class TestKSetting:
    def test_k_is_not_warned_about_or_passed_to_a_constructor_without_it(
        self, caplog, monkeypatch
    ):
        monkeypatch.setattr(factory, "_retriever_class", lambda key: _NoKRetriever)

        with caplog.at_level(logging.WARNING):
            retriever = get_retriever(
                RetrieverConfig(provider="nok", settings={"k": 3})
            )

        assert isinstance(retriever, _NoKRetriever)
        assert "Unknown setting" not in caplog.text

    def test_k_still_reaches_a_constructor_that_takes_it(self, caplog):
        config = RetrieverConfig(
            provider="bm25", settings={"documents": [{"content": "x"}], "k": 3}
        )

        with caplog.at_level(logging.WARNING):
            retriever = get_retriever(config)

        assert retriever._k == 3
        assert "Unknown setting" not in caplog.text


class _ForwardingRetriever(_NoKRetriever):
    """Adds a setting and forwards the rest to a parent that rejects ``k``."""

    def __init__(self, tenant: str = "DEFAULT", **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.tenant = tenant


class _FixedSettingsRetriever(_NoKRetriever):
    def __init__(self, tenant: str = "DEFAULT") -> None:
        super().__init__()
        self.tenant = tenant


class _OwnKRetriever(_NoKRetriever):
    def __init__(self, tenant: str = "DEFAULT", k: int = 5) -> None:
        super().__init__()
        self.tenant = tenant
        self.k = k


class _ForwardingToKRetriever(_OwnKRetriever):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class _ConsumesKRetriever(_NoKRetriever):
    """Takes ``k`` out of its kwargs, which its signature doesn't show."""

    def __init__(self, tenant: str = "DEFAULT", **kwargs: Any) -> None:
        self.k = kwargs.pop("k", 5)
        super().__init__(**kwargs)
        self.tenant = tenant


class _DeclaresKRetriever(_ConsumesKRetriever):
    SETTINGS_KEYS = frozenset({"tenant", "k"})


class _StandaloneRetriever:
    """A plugin not built on a built-in that reads ``k`` from its kwargs."""

    def __init__(self, **kwargs: Any) -> None:
        self.tenant = kwargs["tenant"]
        self.k = kwargs["k"]


class TestKSettingForPluginsWithoutKeys:
    """Plugins whose own constructor turns the settings check off."""

    def _build(self, monkeypatch, retriever_cls):
        monkeypatch.setattr(factory, "_retriever_class", lambda key: retriever_cls)
        return get_retriever(
            RetrieverConfig(provider="plugin", settings={"tenant": "acme", "k": 3})
        )

    @pytest.mark.parametrize(
        "retriever_cls",
        [_ForwardingRetriever, _FixedSettingsRetriever, _ConsumesKRetriever],
    )
    def test_k_is_dropped_with_a_warning_when_no_constructor_names_it(
        self, monkeypatch, caplog, retriever_cls
    ):
        assert self._build(monkeypatch, retriever_cls).tenant == "acme"

        [record] = caplog.records
        assert record.levelno == logging.WARNING
        message = record.getMessage()
        assert "'plugin'" in message
        assert "Retrieval still uses k=3" in message
        assert "constructor parameter" in message
        assert "SETTINGS_KEYS" in message

    @pytest.mark.parametrize(
        "retriever_cls",
        [
            _OwnKRetriever,
            _ForwardingToKRetriever,
            _DeclaresKRetriever,
            _StandaloneRetriever,
        ],
    )
    def test_k_reaches_a_constructor_that_takes_it(
        self, monkeypatch, caplog, retriever_cls
    ):
        retriever = self._build(monkeypatch, retriever_cls)

        assert (retriever.tenant, retriever.k) == ("acme", 3)
        assert caplog.records == []


class TestEmptyCorpus:
    @pytest.mark.parametrize("provider", LOCAL_CORPUS_RETRIEVERS)
    def test_factory_rejects_a_retriever_without_documents(self, provider):
        config = RetrieverConfig(provider=provider, embedder=MOCK_EMBEDDER)

        with pytest.raises(ProviderError, match="No documents were loaded") as info:
            get_retriever(config)

        assert "'documents' or 'documents_path'" in str(info.value)

    def test_documents_path_with_a_json_object_says_what_it_must_be(self, tmp_path):
        path = tmp_path / "corpus.json"
        path.write_text('{"documents": [{"content": "x"}]}', encoding="utf-8")
        config = RetrieverConfig(
            provider="bm25", settings={"documents_path": str(path)}
        )

        with pytest.raises(ProviderError, match="JSON list or a JSONL file"):
            get_retriever(config)

    @pytest.mark.parametrize("provider", LOCAL_CORPUS_RETRIEVERS)
    def test_document_count_is_read_only(self, provider):
        config = RetrieverConfig(
            provider=provider,
            settings={"documents": [{"content": "a"}, {"content": "b"}]},
            embedder=MOCK_EMBEDDER,
        )

        retriever = get_retriever(config)

        assert retriever.document_count == 2
        with pytest.raises(AttributeError):
            retriever.document_count = 0

    def test_direct_construction_without_documents_still_works(self):
        from openagent_eval.providers.retrievers.bm25 import BM25Retriever

        assert BM25Retriever().document_count == 0

    def test_replacement_retriever_needs_no_document_count(self, monkeypatch):
        monkeypatch.setattr(factory, "_retriever_class", lambda key: _NoKRetriever)

        retriever = get_retriever(RetrieverConfig(provider="bm25"))

        assert isinstance(retriever, _NoKRetriever)


@pytest.mark.asyncio
async def test_run_with_misspelled_documents_path_reports_retrieval_failures(caplog):
    config = Config(
        dataset=DatasetConfig(path="data/questions.json"),
        llm=LLMConfig(provider="mock", model="mock-model"),
        retriever=RetrieverConfig(
            provider="bm25", settings={"document_path": "corpus.json"}
        ),
        metrics=MetricsConfig(),
        report=ReportConfig(),
        parallel=False,
    )
    dataset = [
        {"question": "What is RAG?", "ground_truth": "RAG."},
        {"question": "What is BM25?", "ground_truth": "BM25."},
    ]

    with caplog.at_level(logging.WARNING):
        engine = Engine(config)
        try:
            report = await engine.run(dataset)
        finally:
            engine.shutdown()

    assert report.summary["retrieval_failures"] == len(dataset)
    assert "No documents were loaded" in report.summary["retrieval_error"]
    assert "Did you mean 'documents_path'?" in caplog.text
