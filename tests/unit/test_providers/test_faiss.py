"""FAISS retrieval with local vectors and no network access."""

import pytest

from openagent_eval.providers.embedders.mock import MockEmbedder

pytest.importorskip("faiss")

from openagent_eval.providers.retrievers.faiss import FAISSRetriever  # noqa: E402


async def test_empty_corpus():
    retriever = FAISSRetriever(documents=[], embedder=MockEmbedder())
    assert await retriever.retrieve("anything") == []


async def test_exact_match_ranks_first():
    docs = [{"content": "alpha"}, {"content": "beta"}]
    retriever = FAISSRetriever(documents=docs, embedder=MockEmbedder())
    result = await retriever.retrieve("beta", k=1)
    assert len(result) == 1
    assert result[0].content == "beta"
    assert result[0].score == pytest.approx(1.0)
