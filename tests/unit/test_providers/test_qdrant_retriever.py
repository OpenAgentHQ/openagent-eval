"""Query the Qdrant retriever against qdrant-client's in-process local mode."""

from __future__ import annotations

import asyncio

import pytest

qdrant_client = pytest.importorskip("qdrant_client")
from qdrant_client.models import Distance, PointStruct, VectorParams  # noqa: E402

from openagent_eval.exceptions.provider import ProviderExecutionError  # noqa: E402
from openagent_eval.providers.embedders.mock import MockEmbedder  # noqa: E402
from openagent_eval.providers.retrievers.qdrant import QdrantRetriever  # noqa: E402


@pytest.fixture(
    params=[Distance.COSINE, Distance.DOT, Distance.EUCLID, Distance.MANHATTAN]
)
def retriever(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> QdrantRetriever:
    distance: Distance = request.param
    embedder = MockEmbedder(dimension=8)
    client = qdrant_client.QdrantClient(location=":memory:")
    client.create_collection(
        collection_name="docs",
        vectors_config=VectorParams(size=8, distance=distance),
    )
    texts = ["Paris is the capital of France.", "The Nile is a river."]
    vectors = asyncio.run(embedder.embed(texts))
    client.upsert(
        collection_name="docs",
        points=[
            PointStruct(id=i, vector=vector, payload={"content": text, "source": i})
            for i, (text, vector) in enumerate(zip(texts, vectors, strict=True))
        ],
    )
    monkeypatch.setattr(qdrant_client, "QdrantClient", lambda **kwargs: client)
    return QdrantRetriever(
        collection_name="docs", embedder=embedder, distance=distance.value
    )


def test_retrieve_returns_documents_with_payload(retriever: QdrantRetriever) -> None:
    docs = asyncio.run(retriever.retrieve("Paris is the capital of France.", k=2))
    assert len(docs) == 2
    assert docs[0].content == "Paris is the capital of France."
    assert docs[0].metadata == {"source": 0}
    assert docs[0].id == "0"
    assert docs[0].score == pytest.approx(1.0)
    assert docs[0].score > docs[1].score
    assert all(0.0 <= doc.score <= 1.0 for doc in docs)


def test_retrieve_honours_k(retriever: QdrantRetriever) -> None:
    assert len(asyncio.run(retriever.retrieve("rivers", k=1))) == 1


def test_missing_collection_raises_provider_error(retriever: QdrantRetriever) -> None:
    retriever._collection = "absent"
    with pytest.raises(ProviderExecutionError, match="Qdrant search failed"):
        asyncio.run(retriever.retrieve("anything", k=1))
