"""Regression coverage for non-blocking synchronous vector SDK queries."""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from openagent_eval.exceptions.provider import ProviderExecutionError
from openagent_eval.providers.embedders.mock import MockEmbedder
from openagent_eval.providers.retrievers.pinecone import PineconeRetriever
from openagent_eval.providers.retrievers.qdrant import QdrantRetriever
from openagent_eval.providers.retrievers.weaviate import WeaviateRetriever

PROVIDERS = ("qdrant", "pinecone", "chroma", "weaviate", "weaviate_vector")


class QueryProbe:
    """Bounded synchronous stand-in with a real concurrency gate."""

    def __init__(self, response: Any, *, overlap: bool = False) -> None:
        self.response = response
        self.overlap = overlap
        self.release = threading.Event()
        self.lock = threading.Lock()
        self.active = 0
        self.peak = 0
        self.threads: set[int] = set()

    def __call__(self, **_kwargs: Any) -> Any:
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
            self.threads.add(threading.get_ident())
            if self.overlap and self.peak >= 2:
                self.release.set()
        try:
            # Bound the baseline too: it cannot strand a test forever.
            self.release.wait(1)
            if isinstance(self.response, Exception):
                raise self.response
            return self.response
        finally:
            with self.lock:
                self.active -= 1


def make_retriever(provider: str, *, overlap: bool = False, error: bool = False):
    """Construct adapters without loading optional SDKs or connecting to a DB."""
    failure = RuntimeError("fixture SDK query failure")
    embedder = MockEmbedder(dimension=4)
    if provider == "qdrant":
        retriever = QdrantRetriever.__new__(QdrantRetriever)
        retriever._collection = "test"
        retriever._embedder = embedder
        retriever._score_space = "similarity"
        response = SimpleNamespace(
            points=[
                SimpleNamespace(
                    payload={"content": "fixture", "source": "test"},
                    score=0.75,
                    id="one",
                )
            ]
        )
        probe = QueryProbe(failure if error else response, overlap=overlap)
        retriever._client = SimpleNamespace(query_points=Mock(side_effect=probe))
    elif provider == "pinecone":
        retriever = PineconeRetriever.__new__(PineconeRetriever)
        retriever._embedder = embedder
        retriever._namespace = "test"
        response = {
            "matches": [
                {
                    "metadata": {"content": "fixture", "source": "test"},
                    "score": 0.75,
                    "id": "one",
                }
            ]
        }
        probe = QueryProbe(failure if error else response, overlap=overlap)
        retriever._index = SimpleNamespace(query=Mock(side_effect=probe))
    elif provider == "chroma":
        pytest.importorskip("chromadb")
        from openagent_eval.providers.retrievers.chroma import ChromaRetriever

        retriever = ChromaRetriever.__new__(ChromaRetriever)
        retriever.collection_name = "test"
        retriever.distance_fn = "cosine"
        response = {
            "ids": [["one"]],
            "documents": [["fixture"]],
            "metadatas": [[{"source": "test"}]],
            "distances": [[0.25]],
        }
        probe = QueryProbe(failure if error else response, overlap=overlap)
        retriever._collection = SimpleNamespace(
            count=Mock(return_value=1), query=Mock(side_effect=probe)
        )
    else:
        retriever = WeaviateRetriever.__new__(WeaviateRetriever)
        retriever._embedder = embedder if provider == "weaviate_vector" else None
        retriever._collection = "test"
        response = SimpleNamespace(
            objects=[
                SimpleNamespace(
                    properties={"content": "fixture", "source": "test"},
                    uuid="one",
                    metadata=SimpleNamespace(certainty=0.75),
                )
            ]
        )
        probe = QueryProbe(failure if error else response, overlap=overlap)
        method = "near_vector" if retriever._embedder is not None else "near_text"
        search = SimpleNamespace(**{method: Mock(side_effect=probe)})
        collection = SimpleNamespace(query=search)
        retriever._client = SimpleNamespace(
            collections=SimpleNamespace(get=Mock(return_value=collection))
        )
    return retriever, probe


@pytest.mark.parametrize("provider", PROVIDERS)
def test_sync_vector_queries_overlap(provider: str) -> None:
    async def run() -> None:
        retriever, probe = make_retriever(provider, overlap=True)
        loop_thread = threading.get_ident()
        first, second = await asyncio.gather(
            retriever.retrieve("one", k=1), retriever.retrieve("two", k=1)
        )
        assert probe.peak == 2
        assert loop_thread not in probe.threads
        for docs in (first, second):
            assert len(docs) == 1
            assert docs[0].id == "one"
            assert docs[0].content == "fixture"
            assert docs[0].metadata == {"source": "test"}
            assert 0 <= docs[0].score <= 1

    asyncio.run(run())


@pytest.mark.parametrize("provider", PROVIDERS)
def test_sync_vector_query_can_time_out(provider: str) -> None:
    async def run() -> None:
        retriever, probe = make_retriever(provider)
        task = asyncio.create_task(retriever.retrieve("slow", k=1))
        # The old implementation completes its blocking call here before
        # wait_for can schedule a timeout; the fixed await yields to the loop.
        await asyncio.sleep(0)
        try:
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(task, timeout=0.05)
        finally:
            # Cancel only the await; the SDK thread is allowed to finish.
            probe.release.set()

    asyncio.run(run())


@pytest.mark.parametrize("provider", PROVIDERS)
def test_sync_vector_query_preserves_provider_errors(provider: str) -> None:
    async def run() -> None:
        retriever, probe = make_retriever(provider, error=True)
        probe.release.set()
        with pytest.raises(ProviderExecutionError):
            await retriever.retrieve("failure", k=1)

    asyncio.run(run())


@pytest.mark.parametrize("provider", ["chroma", "weaviate"])
def test_sync_vector_lookup_helpers_are_also_offloaded(provider: str) -> None:
    async def run() -> None:
        retriever, probe = make_retriever(provider)
        probe.release.set()
        loop_thread = threading.get_ident()
        helper_threads: list[int] = []
        helper = (
            retriever._collection.count
            if provider == "chroma"
            else retriever._client.collections.get
        )
        original = helper.return_value

        def lookup(*_args: Any, **_kwargs: Any) -> Any:
            helper_threads.append(threading.get_ident())
            return original

        helper.side_effect = lookup
        await retriever.retrieve("fixture", k=3)
        assert len(helper_threads) == 1
        assert helper_threads[0] != loop_thread

    asyncio.run(run())
