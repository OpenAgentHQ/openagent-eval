"""Exercise Qdrant retrieval and metric-specific score normalization."""

from __future__ import annotations

import asyncio
from unittest.mock import Mock, patch

import httpx
import pytest

qdrant_client = pytest.importorskip("qdrant_client")
import grpc  # noqa: E402
from qdrant_client.http.exceptions import ResponseHandlingException  # noqa: E402
from qdrant_client.models import Distance, PointStruct, VectorParams  # noqa: E402

from openagent_eval.exceptions.provider import (  # noqa: E402
    ProviderConnectionError,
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


def test_embedder_failure_propagates_before_search() -> None:
    embedder = MockEmbedder()
    failure = RuntimeError("embedding backend down")
    with (
        patch.object(qdrant_client, "QdrantClient") as client,
        patch.object(embedder, "embed_query", side_effect=failure),
    ):
        adapter = QdrantRetriever("docs", embedder=embedder)
        with pytest.raises(RuntimeError) as exc:
            asyncio.run(adapter.retrieve("query"))
    assert exc.value is failure
    client.return_value.query_points.assert_not_called()


@pytest.mark.parametrize("error", [httpx.ConnectError, httpx.ReadTimeout])
def test_qdrant_http_transport_failure(error: type[httpx.TransportError]) -> None:
    # Exercise the real client's wrapping of transport errors without a network call.
    client = qdrant_client.QdrantClient(
        url="http://localhost:6333", check_compatibility=False
    )
    try:
        with (
            patch.object(qdrant_client, "QdrantClient", return_value=client),
            patch.object(httpx.Client, "send", side_effect=error("unreachable")),
        ):
            adapter = QdrantRetriever("docs", embedder=MockEmbedder())
            with pytest.raises(ProviderConnectionError) as exc:
                asyncio.run(adapter.retrieve("query"))
        assert exc.value.provider_name == "qdrant"
        assert exc.value.original_error is exc.value.__cause__
        assert isinstance(exc.value.original_error, ResponseHandlingException)
        assert isinstance(exc.value.original_error.source, error)
    finally:
        client.close()


def test_response_validation_failure_is_a_query_error() -> None:
    failure = ResponseHandlingException(ValueError("invalid response"))
    with patch.object(qdrant_client, "QdrantClient") as client:
        client.return_value.query_points.side_effect = failure
        adapter = QdrantRetriever("docs", embedder=MockEmbedder())
        with pytest.raises(ProviderExecutionError) as exc:
            asyncio.run(adapter.retrieve("query"))
    assert exc.value.original_error is failure


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (grpc.StatusCode.UNAVAILABLE, ProviderConnectionError),
        (grpc.StatusCode.DEADLINE_EXCEEDED, ProviderConnectionError),
        (grpc.StatusCode.NOT_FOUND, ProviderExecutionError),
    ],
)
def test_grpc_query_errors(
    status: grpc.StatusCode, expected: type[ProviderError]
) -> None:
    failure = grpc.RpcError()
    with (
        patch.object(qdrant_client, "QdrantClient") as client,
        patch.object(failure, "code", Mock(return_value=status), create=True),
    ):
        client.return_value.query_points.side_effect = failure
        adapter = QdrantRetriever("docs", embedder=MockEmbedder(), prefer_grpc=True)
        with pytest.raises(expected) as exc:
            asyncio.run(adapter.retrieve("query"))
    assert exc.value.__cause__ is failure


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
