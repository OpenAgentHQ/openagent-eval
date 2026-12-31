"""Tests for the BM25 retriever."""

from __future__ import annotations

import pytest

# Check rank-bm25 before provider imports so SDK-free installs skip at collection.
rank_bm25 = pytest.importorskip("rank_bm25", reason="rank-bm25 not installed")

from openagent_eval.providers.models import Document  # noqa: E402
from openagent_eval.providers.retrievers.bm25 import BM25Retriever  # noqa: E402

DOCS = [
    {"content": "Python is a high-level programming language", "id": "1"},
    {"content": "RAG combines retrieval and generation", "id": "2"},
    {"content": "A vector database stores embeddings", "id": "3"},
]


@pytest.fixture
def retriever() -> BM25Retriever:
    return BM25Retriever(documents=DOCS)


class TestBM25Retrieve:
    async def test_returns_docs(self, retriever: BM25Retriever):
        docs = await retriever.retrieve("programming language", k=2)
        assert len(docs) == 2
        assert all(isinstance(d, Document) for d in docs)

    async def test_k_defaults_to_the_constructor_value(self):
        docs = [{"content": f"alpha doc {i}"} for i in range(8)]
        retriever = BM25Retriever(documents=docs, k=2)
        assert len(await retriever.retrieve("alpha")) == 2
        assert len(await retriever.retrieve("alpha", k=6)) == 6

    @pytest.mark.parametrize("k", [0, -1])
    async def test_invalid_k_is_rejected(self, k: int):
        with pytest.raises(ValueError, match="k must be positive"):
            await BM25Retriever(documents=DOCS, k=2).retrieve("alpha", k=k)
        with pytest.raises(ValueError, match="k must be positive"):
            await BM25Retriever(documents=DOCS, k=k).retrieve("alpha")

    async def test_scores_normalized(self, retriever: BM25Retriever):
        docs = await retriever.retrieve("vector database", k=3)
        for d in docs:
            assert 0.0 <= d.score <= 1.0

    async def test_integer_ids_become_strings(self):
        docs = [{"content": "alpha", "id": 0}, {"content": "beta", "id": 7}]
        result = await BM25Retriever(documents=docs).retrieve("alpha", k=2)
        assert {d.content: d.id for d in result} == {"alpha": "0", "beta": "7"}

    async def test_empty_corpus(self):
        r = BM25Retriever(documents=[])
        assert await r.retrieve("anything") == []

    async def test_scores_descending(self, retriever: BM25Retriever):
        docs = await retriever.retrieve("retrieval generation RAG", k=3)
        scores = [d.score for d in docs]
        assert scores == sorted(scores, reverse=True)
