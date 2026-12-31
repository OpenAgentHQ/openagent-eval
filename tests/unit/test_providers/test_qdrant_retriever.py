"""Exercise Qdrant retrieval and metric-specific score normalization."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import patch

import pytest

qdrant_client = pytest.importorskip("qdrant_client")
from qdrant_client.models import Distance, PointStruct, VectorParams  # noqa: E402

from openagent_eval.exceptions.provider import (  # noqa: E402
    ProviderError,
    ProviderExecutionError,
)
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


@pytest.mark.parametrize("distance", ["Euclidean", "L2", ""])
def test_unknown_distance_fails_before_connecting(distance: str) -> None:
    with patch.object(qdrant_client, "QdrantClient") as client:
        with pytest.raises(ProviderError, match="Qdrant distance") as exc:
            QdrantRetriever("docs", embedder=MockEmbedder(), distance=distance)
        assert exc.value.provider_name == "qdrant"
        client.assert_not_called()


def test_null_distance_uses_cosine_similarity() -> None:
    with patch.object(qdrant_client, "QdrantClient") as client:
        client.return_value.query_points.return_value.points = [
            qdrant_client.models.ScoredPoint(id=1, version=1, score=0.75)
        ]
        adapter = QdrantRetriever("docs", embedder=MockEmbedder(), distance=None)
        docs = asyncio.run(adapter.retrieve("runbook", k=1))

    client.return_value.get_collection.assert_not_called()
    assert client.return_value.query_points.call_args.kwargs.get("using") is None
    assert docs[0].score == 0.75


@pytest.mark.parametrize("distance", ["Euclid", "Manhattan", "eUcLiD"])
def test_distances_above_one_remain_distinct(distance: str) -> None:
    with patch.object(qdrant_client, "QdrantClient") as client:
        client.return_value.query_points.return_value.points = [
            qdrant_client.models.ScoredPoint(id=i, version=1, score=score)
            for i, score in enumerate([1.1, 7.0])
        ]
        adapter = QdrantRetriever(
            collection_name="docs", embedder=MockEmbedder(), distance=distance
        )
        docs = asyncio.run(adapter.retrieve("runbook", k=2))

    assert [doc.score for doc in docs] == pytest.approx([1 / 2.1, 1 / 8])


def test_retrieve_honours_k(retriever: QdrantRetriever) -> None:
    assert len(asyncio.run(retriever.retrieve("rivers", k=1))) == 1


def test_missing_collection_raises_provider_error(retriever: QdrantRetriever) -> None:
    retriever._collection = "absent"
    with pytest.raises(ProviderExecutionError, match="Qdrant search failed"):
        asyncio.run(retriever.retrieve("anything", k=1))


def test_timeout_is_forwarded_to_qdrant_client() -> None:
    with patch.object(qdrant_client, "QdrantClient") as client:
        QdrantRetriever("docs", embedder=MockEmbedder(), timeout=30)
    assert client.call_args.kwargs["timeout"] == 30


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan"), True])
def test_invalid_timeout_fails_before_connecting(timeout: float) -> None:
    with patch.object(qdrant_client, "QdrantClient") as client:
        with pytest.raises(ProviderError, match="Qdrant timeout"):
            QdrantRetriever("docs", embedder=MockEmbedder(), timeout=timeout)
        client.assert_not_called()


def test_factory_passes_timeout_setting() -> None:
    from openagent_eval.config.models import EmbedderConfig, RetrieverConfig
    from openagent_eval.providers.factory import get_retriever

    with patch.object(qdrant_client, "QdrantClient") as client:
        client.return_value.query_points.return_value.points = []
        retriever = get_retriever(
            RetrieverConfig(
                provider="qdrant",
                settings={"collection_name": "docs", "timeout": 30},
                embedder=EmbedderConfig(provider="mock"),
            )
        )
    assert isinstance(retriever, QdrantRetriever)
    assert client.call_args.kwargs["timeout"] == 30


@pytest.mark.parametrize("mixed", [False, True])
async def test_selects_named_vector_and_its_distance(mixed: bool) -> None:
    from openagent_eval.config.models import EmbedderConfig, RetrieverConfig
    from openagent_eval.providers.factory import get_retriever

    client = qdrant_client.QdrantClient(location=":memory:")
    embedder = MockEmbedder(dimension=4)
    query = await embedder.embed_query("runbook")
    other = [x + 1.0 for x in query]
    config = {"image": VectorParams(size=4, distance=Distance.COSINE)} if mixed else {}
    config["text"] = VectorParams(size=4, distance=Distance.EUCLID)
    client.create_collection("docs", vectors_config=config)
    points = []
    for i, vector in enumerate([query, other]):
        vectors = {"text": vector}
        if mixed:
            vectors["image"] = query if i else [-x for x in query]
        points.append(PointStruct(id=i, vector=vectors, payload={"content": str(i)}))
    client.upsert("docs", points=points)

    with patch.object(qdrant_client, "QdrantClient", return_value=client):
        adapter = get_retriever(
            RetrieverConfig(
                provider="qdrant",
                settings={"collection_name": "docs", "vector_name": "text"},
                embedder=EmbedderConfig(provider="mock", settings={"dimension": 4}),
            )
        )
        docs = await adapter.retrieve("runbook", k=2)
        assert [doc.id for doc in docs] == ["0", "1"]
        assert [doc.score for doc in docs] == pytest.approx([1.0, 1 / 3])
        if mixed:
            image = QdrantRetriever(
                "docs", embedder=embedder, vector_name="image", distance="cOsInE"
            )
            assert (await image.retrieve("runbook", k=1))[0].id == "1"
    client.close()


@pytest.mark.parametrize("field", ["", "  ", 42])
def test_invalid_vector_name_fails_before_connecting(field: Any) -> None:
    with patch.object(qdrant_client, "QdrantClient") as client:
        with pytest.raises(ProviderError, match="vector_name"):
            QdrantRetriever("docs", embedder=MockEmbedder(), vector_name=field)
        client.assert_not_called()


@pytest.mark.parametrize(
    ("vectors", "message"),
    [
        (VectorParams(size=4, distance=Distance.COSINE), "text"),
        ({"image": VectorParams(size=4, distance=Distance.COSINE)}, "text"),
        ({"text": VectorParams(size=4, distance=Distance.EUCLID)}, "Euclid"),
    ],
)
async def test_invalid_named_configuration_fails_before_query(
    vectors: object, message: str
) -> None:
    with patch.object(qdrant_client, "QdrantClient") as client:
        sdk = client.return_value
        sdk.get_collection.return_value.config.params.vectors = vectors
        adapter = QdrantRetriever(
            "docs", embedder=MockEmbedder(), vector_name="text", distance="Cosine"
        )
        with pytest.raises(ProviderError, match=message):
            await adapter.retrieve("runbook")
        sdk.query_points.assert_not_called()


async def test_named_vector_retries_metadata_then_caches_success() -> None:
    with patch.object(qdrant_client, "QdrantClient") as client:
        sdk = client.return_value
        info = sdk.get_collection.return_value
        info.config.params.vectors = {
            "text": VectorParams(size=4, distance=Distance.MANHATTAN)
        }
        sdk.get_collection.side_effect = [TimeoutError("unavailable"), info]
        sdk.query_points.return_value.points = [
            qdrant_client.models.ScoredPoint(
                id=1, version=1, score=3.0, payload={"content": "ok"}
            )
        ]
        adapter = QdrantRetriever(
            "docs", embedder=MockEmbedder(dimension=4), vector_name="text"
        )
        with pytest.raises(ProviderError, match="metadata"):
            await adapter.retrieve("runbook")
        sdk.query_points.assert_not_called()
        results = await asyncio.gather(adapter.retrieve("one"), adapter.retrieve("two"))
        assert [docs[0].score for docs in results] == [0.25, 0.25]
        assert sdk.get_collection.call_count == 2
        assert sdk.query_points.call_args.kwargs["using"] == "text"
