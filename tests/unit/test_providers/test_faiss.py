"""FAISS retrieval with local vectors and no network access."""

import json

import pytest

from openagent_eval.config.models import EmbedderConfig, RetrieverConfig
from openagent_eval.exceptions.provider import ProviderError, ProviderExecutionError
from openagent_eval.providers.embedders.mock import MockEmbedder
from openagent_eval.providers.factory import get_retriever

faiss = pytest.importorskip("faiss")
np = pytest.importorskip("numpy")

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


async def test_k_defaults_to_the_constructor_value():
    docs = [{"content": f"alpha doc {i}"} for i in range(8)]
    retriever = FAISSRetriever(documents=docs, embedder=MockEmbedder(), k=2)
    assert len(await retriever.retrieve("alpha")) == 2
    assert len(await retriever.retrieve("alpha", k=6)) == 6


@pytest.mark.parametrize("k", [0, -1])
async def test_invalid_k_is_rejected(k):
    docs = [{"content": "alpha"}, {"content": "beta"}]
    retriever = FAISSRetriever(documents=docs, embedder=MockEmbedder(), k=2)
    with pytest.raises(ValueError, match="k must be positive"):
        await retriever.retrieve("alpha", k=k)
    retriever = FAISSRetriever(documents=docs, embedder=MockEmbedder(), k=k)
    with pytest.raises(ValueError, match="k must be positive"):
        await retriever.retrieve("alpha")


async def test_integer_ids_become_strings():
    docs = [{"content": "alpha", "id": 0}, {"content": "beta", "id": 7}]
    retriever = FAISSRetriever(documents=docs, embedder=MockEmbedder())
    result = await retriever.retrieve("alpha", k=2)
    assert {d.content: d.id for d in result} == {"alpha": "0", "beta": "7"}


DOCS = [
    {"content": "alpha", "id": "a", "metadata": {"source": "one"}},
    {"content": "beta", "id": "b"},
]


class FixedEmbedder(MockEmbedder):
    """Return the vector registered for each text, without normalizing it."""

    def __init__(self, vectors):
        super().__init__()
        self._vectors = vectors

    async def embed(self, texts):
        return [self._vectors[text] for text in texts]

    async def embed_query(self, text):
        return self._vectors[text]


def _config(**settings):
    return RetrieverConfig(
        provider="faiss",
        settings=settings,
        embedder=EmbedderConfig(provider="mock"),
    )


async def _write_index(path, texts):
    vectors = await MockEmbedder().embed(texts)
    matrix = np.asarray(vectors, dtype="float32")
    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)
    faiss.write_index(index, str(path))
    return str(path)


@pytest.mark.parametrize("suffix", ["json", "jsonl"])
async def test_documents_path_returns_content(tmp_path, suffix):
    path = tmp_path / f"corpus.{suffix}"
    if suffix == "json":
        path.write_text(json.dumps(DOCS), encoding="utf-8")
    else:
        path.write_text("\n".join(json.dumps(d) for d in DOCS), encoding="utf-8")
    retriever = get_retriever(_config(documents_path=str(path), metric="cosine"))
    result = await retriever.retrieve("alpha", k=1)
    assert [(d.content, d.id, d.metadata) for d in result] == [
        ("alpha", "a", {"source": "one"})
    ]
    assert result[0].score == pytest.approx(1.0)


@pytest.mark.parametrize("metric", ["cosine", "COSINE"])
async def test_cosine_ignores_vector_length(metric):
    embedder = FixedEmbedder(
        {"long": [10.0, 10.0], "aligned": [0.1, 0.0], "query": [3.0, 0.0]}
    )
    retriever = FAISSRetriever(
        documents=[{"content": "long"}, {"content": "aligned"}],
        embedder=embedder,
        metric=metric,
    )
    result = await retriever.retrieve("query", k=2)
    assert [d.content for d in result] == ["aligned", "long"]
    assert [d.score for d in result] == pytest.approx([1.0, 0.7071], abs=1e-4)


async def test_cosine_zero_vectors_score_zero():
    embedder = FixedEmbedder({"empty": [0.0, 0.0], "query": [0.0, 0.0]})
    retriever = FAISSRetriever(
        documents=[{"content": "empty"}], embedder=embedder, metric="cosine"
    )
    result = await retriever.retrieve("query", k=1)
    assert [d.score for d in result] == [0.0]


@pytest.mark.parametrize("metric", ["L2", "IP"])
async def test_metric_is_case_insensitive(metric):
    retriever = FAISSRetriever(documents=DOCS, embedder=MockEmbedder(), metric=metric)
    result = await retriever.retrieve("beta", k=1)
    assert result[0].content == "beta"
    assert result[0].score == pytest.approx(1.0)


def test_unknown_metric_is_rejected():
    with pytest.raises(ProviderError, match="l2, ip, cosine"):
        FAISSRetriever(embedder=MockEmbedder(), metric="manhattan")


@pytest.mark.parametrize("documents", [None, []])
def test_index_path_without_documents_is_rejected(documents):
    with pytest.raises(ProviderError, match="documents_path"):
        FAISSRetriever(
            documents=documents, embedder=MockEmbedder(), index_path="x.index"
        )


@pytest.mark.parametrize("metric", ["ip", "cosine"])
async def test_index_path_returns_document_content(tmp_path, metric):
    path = await _write_index(tmp_path / "corpus.index", ["alpha", "beta"])
    retriever = get_retriever(_config(index_path=path, documents=DOCS, metric=metric))
    result = await retriever.retrieve("beta", k=1)
    assert [(d.content, d.id) for d in result] == [("beta", "b")]


async def test_index_document_count_mismatch_keeps_failing(tmp_path):
    path = await _write_index(tmp_path / "corpus.index", ["alpha", "beta", "gamma"])
    retriever = FAISSRetriever(documents=DOCS, embedder=MockEmbedder(), index_path=path)
    for _ in range(2):
        with pytest.raises(ProviderExecutionError, match="3 vectors.*2 documents"):
            await retriever.retrieve("alpha")


async def _write_id_index(path, ids):
    vectors = np.asarray(await MockEmbedder().embed(["alpha", "beta"]), dtype="float32")
    index = faiss.IndexIDMap(faiss.IndexFlatIP(vectors.shape[1]))
    index.add_with_ids(vectors, np.asarray(ids, dtype="int64"))
    faiss.write_index(index, str(path))
    return str(path)


@pytest.mark.parametrize("ids", [[10, 20], [-7, -8]])
async def test_index_ids_without_a_document_are_a_provider_error(tmp_path, ids):
    path = await _write_id_index(tmp_path / "ids.index", ids)
    retriever = get_retriever(_config(index_path=path, documents=DOCS, metric="ip"))

    with pytest.raises(ProviderExecutionError, match=f"id {ids[1]} .* 2 documents"):
        await retriever.retrieve("beta", k=1)


async def test_index_ids_that_match_document_positions_work(tmp_path):
    path = await _write_id_index(tmp_path / "ids.index", [0, 1])
    retriever = get_retriever(_config(index_path=path, documents=DOCS, metric="ip"))

    assert [d.content for d in await retriever.retrieve("beta", k=1)] == ["beta"]


async def test_missing_results_are_skipped():
    class PartialIndex:
        ntotal = 2

        def search(self, vectors, k):
            return np.asarray([[1.0, 0.0]]), np.asarray([[1, -1]])

    retriever = FAISSRetriever(documents=DOCS, embedder=MockEmbedder(), metric="ip")
    await retriever._ensure_index()
    retriever._index = PartialIndex()

    assert [d.content for d in await retriever.retrieve("beta", k=2)] == ["beta"]
