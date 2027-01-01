"""Tests for retriever/embedder factory resolution."""

from __future__ import annotations

import logging

import pytest

from openagent_eval.config.models import EmbedderConfig, RetrieverConfig
from openagent_eval.exceptions.provider import (
    ProviderConnectionError,
    ProviderNotFoundError,
)
from openagent_eval.providers import factory
from openagent_eval.providers.base.retriever import Retriever
from openagent_eval.providers.factory import get_embedder, get_retriever


class TestGetEmbedder:
    def test_mock_embedder(self):
        emb = get_embedder(EmbedderConfig(provider="mock", model="mock"))
        assert emb.name == "mock"

    def test_unknown_embedder(self):
        with pytest.raises(ProviderNotFoundError, match="available_embedders"):
            get_embedder(EmbedderConfig(provider="nope"))


class TestGetRetriever:
    def test_memory_with_embedder(self):
        cfg = RetrieverConfig(
            provider="memory",
            settings={"documents": [{"content": "x", "id": "1"}]},
            embedder=EmbedderConfig(provider="mock", model="mock"),
        )
        r = get_retriever(cfg)
        assert r.name == "memory"
        assert r._embedder is not None

    def test_vector_retriever_without_embedder_errors(self):
        cfg = RetrieverConfig(
            provider="memory", settings={"documents": [{"content": "x"}]}
        )
        with pytest.raises(ProviderConnectionError, match="requires an embedder"):
            get_retriever(cfg)

    def test_unknown_retriever(self):
        with pytest.raises(ProviderNotFoundError, match="available_retrievers"):
            get_retriever(RetrieverConfig(provider="does-not-exist"))

    def test_bm25_without_embedder(self):
        # BM25 is lexical and needs no embedder.
        r = get_retriever(
            RetrieverConfig(provider="bm25", settings={"documents": [{"content": "x"}]})
        )
        assert r.name == "bm25"


class TestEmbedderInjection:
    @pytest.mark.parametrize(
        ("provider", "expected"),
        [
            ("bm25", False),
            ("chroma", False),
            ("chromadb", False),
            ("elasticsearch", True),
            ("faiss", True),
            ("http", False),
            ("lancedb", True),
            ("memory", True),
            ("mock", False),
            ("pgvector", True),
            ("pinecone", True),
            ("qdrant", True),
            ("weaviate", True),
        ],
    )
    def test_builtin_constructor_embedder_support(self, provider, expected):
        if provider.startswith("chroma"):
            pytest.importorskip("chromadb")
        retriever_cls = factory._resolve(factory._RETRIEVER_PROVIDERS[provider])
        assert factory._constructor_accepts_embedder(retriever_cls) is expected

    def test_chroma_with_configured_embedder_succeeds(self, monkeypatch, caplog):
        pytest.importorskip("chromadb")
        from openagent_eval.providers.retrievers.chroma import ChromaRetriever

        def fail(_config):
            raise AssertionError("unused embedder was constructed")

        monkeypatch.setattr(factory, "get_embedder", fail)
        with caplog.at_level(logging.WARNING):
            retriever = get_retriever(
                RetrieverConfig(
                    provider="chroma",
                    settings={"collection_name": "embedder_ignored"},
                    embedder=EmbedderConfig(provider="mock", model="mock"),
                )
            )
        assert isinstance(retriever, ChromaRetriever)
        assert "embedder" in caplog.text
        assert "chroma" in caplog.text
        assert "ignored" in caplog.text

    @pytest.mark.parametrize(
        ("provider", "settings"),
        [
            ("bm25", {"documents": [{"content": "x"}]}),
            ("http", {"url": "http://localhost:8000/search"}),
            ("mock", {}),
        ],
    )
    def test_non_embedder_builtin_skips_configured_embedder(
        self, monkeypatch, provider, settings, caplog
    ):
        def fail(_config):
            raise AssertionError("unused embedder was constructed")

        monkeypatch.setattr(factory, "get_embedder", fail)
        with caplog.at_level(logging.WARNING):
            retriever = get_retriever(
                RetrieverConfig(
                    provider=provider,
                    settings=settings,
                    embedder=EmbedderConfig(provider="mock", model="mock"),
                )
            )
        assert retriever.name == provider
        assert provider in caplog.text
        assert "embedder" in caplog.text
        assert "ignored" in caplog.text

    @pytest.mark.parametrize("provider", ["elasticsearch", "opensearch"])
    def test_lexical_search_skips_openai_embedder(self, provider, monkeypatch):
        class Search:
            def __init__(self, index, embedder=None):
                self.embedder = embedder

        monkeypatch.setattr(factory, "_retriever_class", lambda key: Search)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        config = RetrieverConfig(
            provider=provider,
            settings={"index": "books"},
            embedder=EmbedderConfig(provider="openai"),
        )
        assert get_retriever(config).embedder is None

    def test_plugin_forwarding_kwargs_to_base_embedder_gets_it(self, monkeypatch):
        class Base(Retriever):
            name = "base"
            description = "base"

            def __init__(self, embedder=None):
                self.embedder = embedder

            async def retrieve(self, query, k=5, **kwargs):
                return []

        class Forwarding(Base):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)

        monkeypatch.setattr(factory, "_retriever_class", lambda key: Forwarding)
        retriever = get_retriever(
            RetrieverConfig(
                provider="plugin",
                embedder=EmbedderConfig(provider="mock", model="mock"),
            )
        )

        assert isinstance(retriever, Forwarding)
        assert retriever.embedder.name == "mock"

    def test_plugin_declaring_embedder_setting_gets_it(self, monkeypatch):
        class Declared(Retriever):
            name = "declared"
            description = "declared"
            SETTINGS_KEYS = frozenset({"embedder"})

            def __init__(self, **kwargs):
                self.embedder = kwargs.pop("embedder", None)

            async def retrieve(self, query, k=5, **kwargs):
                return []

        monkeypatch.setattr(factory, "_retriever_class", lambda key: Declared)
        retriever = get_retriever(
            RetrieverConfig(
                provider="plugin",
                embedder=EmbedderConfig(provider="mock", model="mock"),
            )
        )

        assert isinstance(retriever, Declared)
        assert retriever.embedder.name == "mock"

    def test_plugin_reading_kwargs_gets_embedder(self, monkeypatch):
        class MyRetriever(Retriever):
            name = "my_retriever"
            description = "reads embedder from kwargs"

            def __init__(self, **kwargs):
                self.embedder = kwargs.get("embedder")

            async def retrieve(self, query, k=5, **kwargs):
                return []

        monkeypatch.setattr(factory, "_retriever_class", lambda key: MyRetriever)
        retriever = get_retriever(
            RetrieverConfig(
                provider="plugin",
                embedder=EmbedderConfig(provider="mock", model="mock"),
            )
        )

        assert isinstance(retriever, MyRetriever)
        assert retriever.embedder.name == "mock"

    def test_plugin_without_embedder_setting_skips_it(self, monkeypatch, caplog):
        class NoEmbedder(Retriever):
            name = "no_embedder"
            description = "lists settings without embedder"
            SETTINGS_KEYS = frozenset({"collection_name"})

            def __init__(self, **kwargs):
                self.kwargs = kwargs

            async def retrieve(self, query, k=5, **kwargs):
                return []

        monkeypatch.setattr(factory, "_retriever_class", lambda key: NoEmbedder)
        with caplog.at_level(logging.WARNING):
            retriever = get_retriever(
                RetrieverConfig(
                    provider="plugin",
                    settings={"collection_name": "x"},
                    embedder=EmbedderConfig(provider="mock", model="mock"),
                )
            )

        assert "embedder" not in retriever.kwargs
        assert "ignored" in caplog.text

    def test_constructor_parameter_kinds(self):
        class KeywordOnly:
            def __init__(self, *, embedder=None):
                self.embedder = embedder

        class PositionalOnly:
            def __init__(self, embedder, /):
                self.embedder = embedder

        class SwallowsKeywords:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        class NoInitializer:
            pass

        accepts = factory._constructor_accepts_parameter
        assert accepts(KeywordOnly, "embedder", default=False) is True
        assert accepts(PositionalOnly, "embedder", default=False) is False
        assert accepts(SwallowsKeywords, "embedder", default=False) is False
        assert factory._constructor_accepts_embedder(KeywordOnly) is True
        assert factory._constructor_accepts_embedder(PositionalOnly) is False
        assert factory._constructor_accepts_embedder(SwallowsKeywords) is True
        assert factory._constructor_accepts_embedder(NoInitializer) is False
