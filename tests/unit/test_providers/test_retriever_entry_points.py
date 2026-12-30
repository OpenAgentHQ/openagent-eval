"""Resolve retrievers through installed distribution metadata."""

import pytest

from openagent_eval.config.models import EmbedderConfig, RetrieverConfig
from openagent_eval.exceptions.provider import ProviderError, ProviderNotFoundError
from openagent_eval.providers.base.retriever import Retriever
from openagent_eval.providers.factory import get_retriever
from openagent_eval.providers.retrievers.bm25 import BM25Retriever
from openagent_eval.providers.retrievers.http import HttpRetriever
from openagent_eval.providers.retrievers.mock import MockRetriever


class ArchiveRetriever(MockRetriever):
    SETTINGS_KEYS = {"collection_name"}

    def __init__(self, collection_name="archive", embedder=None):
        super().__init__(collection_name=collection_name)
        self.embedder = embedder


class LazyBM25Retriever(BM25Retriever):
    """Replaces ``bm25`` and loads its documents on the first query."""

    async def _ensure_index(self):
        self._raw_docs = [{"content": "alpha"}, {"content": "beta"}, {"content": "c"}]
        await super()._ensure_index()


class TenantRetriever(HttpRetriever):
    """Adds a setting to a built-in without redeclaring ``SETTINGS_KEYS``."""

    def __init__(self, tenant="DEFAULT", **kwargs):
        super().__init__(**kwargs)
        self.tenant = tenant


class RegionalTenantRetriever(TenantRetriever):
    """Defines neither, so the nearest ``__init__`` is still a plugin's own."""


class RenamedHttpRetriever(HttpRetriever):
    """Keeps the built-in's constructor, and so its settings."""


class NamelessRetriever(Retriever):
    """Subclasses Retriever but defines neither name nor description."""

    async def retrieve(self, query, k=5, **kwargs):
        return []


class _ExplodingMeta(type(Retriever)):
    @property
    def name(self):
        raise RuntimeError("lazy name failed")


class ExplodingRetriever(Retriever, metaclass=_ExplodingMeta):
    async def retrieve(self, query, k=5, **kwargs):
        return []


@pytest.fixture
def installed_retrievers(tmp_path, monkeypatch):
    dist = tmp_path / "archive_search-1.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: archive-search\nVersion: 1.0\n"
    )
    (dist / "entry_points.txt").write_text(
        "[openagent_eval.retrievers]\n"
        f"archive = {__name__}:ArchiveRetriever\n"
        f"mock = {__name__}:ArchiveRetriever\n"
        f"bm25 = {__name__}:LazyBM25Retriever\n"
        f"tenant = {__name__}:TenantRetriever\n"
        f"regional = {__name__}:RegionalTenantRetriever\n"
        f"renamed = {__name__}:RenamedHttpRetriever\n"
        f"nameless = {__name__}:NamelessRetriever\n"
        f"exploding = {__name__}:ExplodingRetriever\n"
        "unavailable = missing_retriever_package:Retriever\n"
        "invalid = builtins:str\n"
        "duplicate = builtins:int\n"
        "Duplicate = builtins:str\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))


def test_plugin_uses_existing_settings_and_embedder_path(installed_retrievers, caplog):
    config = RetrieverConfig(
        provider=" Archive ",
        settings={"collection_name": "notices", "collectoin_name": "typo"},
        embedder=EmbedderConfig(provider="mock", model="mock"),
    )
    retriever = get_retriever(config)
    assert isinstance(retriever, ArchiveRetriever)
    assert retriever.collection_name == "notices"
    assert retriever.embedder.name == "mock"
    assert "collectoin_name" in caplog.text
    assert "collectoin_name" in config.settings


@pytest.mark.parametrize("provider", ["tenant", "regional"])
def test_plugin_with_its_own_constructor_receives_its_setting(
    installed_retrievers, caplog, provider
):
    retriever = get_retriever(
        RetrieverConfig(
            provider=provider,
            settings={"url": "http://search.test", "tenant": "acme"},
        )
    )

    assert isinstance(retriever, TenantRetriever)
    assert retriever.tenant == "acme"
    assert "Unknown setting" not in caplog.text


def test_plugin_without_a_constructor_keeps_its_parents_settings_check(
    installed_retrievers, caplog
):
    retriever = get_retriever(
        RetrieverConfig(
            provider="renamed",
            settings={"url": "http://search.test", "tenant": "acme"},
        )
    )

    assert isinstance(retriever, RenamedHttpRetriever)
    assert "Unknown setting 'tenant'" in caplog.text


async def test_replacement_for_a_builtin_may_load_documents_later(
    installed_retrievers,
):
    pytest.importorskip("rank_bm25")

    retriever = get_retriever(RetrieverConfig(provider="bm25"))

    assert isinstance(retriever, LazyBM25Retriever)
    assert retriever.document_count == 0
    assert [d.content for d in await retriever.retrieve("beta", k=1)] == ["beta"]


def test_plugin_precedes_builtin(installed_retrievers):
    assert isinstance(get_retriever(RetrieverConfig(provider="mock")), ArchiveRetriever)


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("unavailable", "Cannot load"),
        ("invalid", "must subclass .*Retriever"),
        ("duplicate", "Multiple installed"),
        ("exploding", "Cannot validate retriever .*lazy name failed"),
    ],
)
def test_invalid_plugin_reports_reason(installed_retrievers, name, message):
    with pytest.raises(ProviderError, match=message):
        get_retriever(RetrieverConfig(provider=name))


def test_unknown_name_lists_plugins_and_builtins(installed_retrievers):
    with pytest.raises(ProviderNotFoundError) as error:
        get_retriever(RetrieverConfig(provider="absent"))
    available = error.value.details["available_retrievers"]
    assert isinstance(available, str)
    choices = available.split(", ")
    assert {"archive", "memory"} <= set(choices)


def test_config_named_retriever_needs_no_name_or_description(installed_retrievers):
    retriever = get_retriever(RetrieverConfig(provider="nameless"))
    assert isinstance(retriever, NamelessRetriever)


def test_retriever_that_raises_during_checks_leaves_others_loadable(
    installed_retrievers,
):
    with pytest.raises(ProviderError):
        get_retriever(RetrieverConfig(provider="exploding"))
    assert isinstance(
        get_retriever(RetrieverConfig(provider="archive")), ArchiveRetriever
    )
