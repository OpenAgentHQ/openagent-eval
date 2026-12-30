"""Tests for the BM25 retriever."""

from __future__ import annotations

import pytest

# Check rank-bm25 before provider imports so SDK-free installs skip at collection.
rank_bm25 = pytest.importorskip("rank_bm25", reason="rank-bm25 not installed")

from openagent_eval.exceptions.provider import ProviderError  # noqa: E402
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


class TestBM25Tokenizers:
    def test_word_tokenizer_matches_punctuation_variants(self):
        r = BM25Retriever(documents=[], tokenizer="word")
        assert "mvp" in r._tokenize("Who was the Super Bowl 50 MVP?")
        assert "mvp" in r._tokenize("named Super Bowl MVP, recording")

    def test_word_tokenizer_preserves_contractions_decimals_and_unicode(self):
        r = BM25Retriever(documents=[], tokenizer="word")
        assert r._tokenize("Don't lose 3.5 points at the end.") == [
            "don't",
            "lose",
            "3.5",
            "points",
            "at",
            "the",
            "end",
        ]
        assert r._tokenize("Café, résumé! 'quoted' مرحبا، 日本語؟") == [
            "café",
            "résumé",
            "quoted",
            "مرحبا",
            "日本語",
        ]

    def test_whitespace_and_simple_unchanged(self):
        r_ws = BM25Retriever(documents=[], tokenizer="whitespace")
        r_simple = BM25Retriever(documents=[], tokenizer="simple")
        assert r_ws._tokenize("Super Bowl MVP?") == ["Super", "Bowl", "MVP?"]
        assert r_simple._tokenize("Super Bowl MVP?") == ["super", "bowl", "mvp?"]

    def test_unknown_tokenizer_raises_provider_error(self):
        with pytest.raises(ProviderError, match="whitespace, simple, word") as exc:
            BM25Retriever(documents=[], tokenizer="invalid")
        assert exc.value.provider_name == "bm25"

    async def test_punctuation_only_corpus_returns_empty_without_zero_division(self):
        r = BM25Retriever(
            documents=[{"content": "???"}, {"content": "!!!"}], tokenizer="word"
        )
        assert await r.retrieve("anything") == []

    async def test_word_tokenizer_retrieves_mvp_across_punctuation(self):
        docs = [
            {
                "content": "Von Miller was named Super Bowl MVP, recording sacks.",
                "id": "mvp",
            },
            {"content": "Python is a high-level programming language.", "id": "py"},
        ]
        result = await BM25Retriever(documents=docs, tokenizer="word").retrieve(
            "Who was the Super Bowl 50 MVP?", k=1
        )
        assert len(result) == 1
        assert result[0].id == "mvp"

    def test_word_tokenizer_preserves_combining_marks_and_curly_apostrophes(self):
        r = BM25Retriever(documents=[], tokenizer="word")
        assert r._tokenize("का की राम घर") == ["का", "की", "राम", "घर"]
        assert r._tokenize("தமிழ்") == ["தமிழ்"]
        assert r._tokenize("don\u2019t") == r._tokenize("don't") == ["don't"]

    async def test_word_tokenizer_ranks_hindi_combining_marks_accurately(self):
        docs = [
            {"content": "का", "id": "ka"},
            {"content": "की", "id": "ki"},
            {"content": "राम", "id": "ram"},
            {"content": "घर", "id": "ghar"},
        ]
        result = await BM25Retriever(documents=docs, tokenizer="word").retrieve(
            "की", k=4
        )
        assert result[0].id == "ki"
        assert result[0].score > result[1].score
