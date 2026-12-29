"""Tests for ChromaDB retriever adapter."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

# Skip before provider imports: the Chroma adapter imports chromadb unconditionally.
chromadb = pytest.importorskip("chromadb", reason="chromadb not installed")

from openagent_eval.exceptions.provider import (  # noqa: E402
    ProviderConnectionError,
    ProviderExecutionError,
)
from openagent_eval.providers.retrievers._scoring import (  # noqa: E402
    normalize_distance,
)
from openagent_eval.providers.retrievers.chroma import ChromaRetriever  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def mock_chromadb():
    """Create a mock chromadb module."""
    with patch("openagent_eval.providers.retrievers.chroma.chromadb") as mock_chroma:
        mock_client = MagicMock()
        mock_collection = MagicMock()
        mock_chroma.Client.return_value = mock_client
        mock_client.get_or_create_collection.return_value = mock_collection
        mock_collection.count.return_value = 10  # Default count for most tests
        yield mock_chroma, mock_client, mock_collection


@pytest.fixture
def retriever(mock_chromadb):
    """Create a ChromaRetriever with mocked chromadb."""
    _, _, mock_collection = mock_chromadb
    mock_collection.query.return_value = {
        "ids": [["doc-1", "doc-2"]],
        "documents": [["First document", "Second document"]],
        "metadatas": [[{"source": "file1.txt"}, {"source": "file2.txt"}]],
        "distances": [[0.1, 0.3]],
    }
    return ChromaRetriever(collection_name="test_collection")


# ---------------------------------------------------------------------------
# Initialization tests
# ---------------------------------------------------------------------------
class TestChromaRetrieverInit:
    """Tests for ChromaRetriever initialization."""

    def test_init_in_memory(self, mock_chromadb):
        """Retriever initializes in-memory when no persist_directory."""
        mock_chroma, mock_client, _ = mock_chromadb
        retriever = ChromaRetriever(collection_name="test")
        assert retriever.name == "chroma"
        assert retriever.collection_name == "test"
        assert retriever.distance_fn == "cosine"
        mock_chroma.Client.assert_called_once()

    def test_init_persistent(self, mock_chromadb):
        """Retriever initializes with PersistentClient when persist_directory given."""
        mock_chroma, mock_client, _ = mock_chromadb
        retriever = ChromaRetriever(
            collection_name="test",
            persist_directory="/tmp/chroma_db",
        )
        assert retriever.collection_name == "test"
        mock_chroma.PersistentClient.assert_called_once()

    def test_init_custom_distance_fn(self, mock_chromadb):
        """Retriever uses custom distance function."""
        mock_chroma, mock_client, mock_collection = mock_chromadb
        retriever = ChromaRetriever(
            collection_name="test",
            distance_fn="l2",
        )
        assert retriever.distance_fn == "l2"
        mock_client.get_or_create_collection.assert_called_once_with(
            name="test", metadata={"hnsw:space": "l2"}
        )

    def test_init_default_cosine_metadata(self, mock_chromadb):
        """Default distance_fn passes hnsw:space='cosine' metadata to collection."""
        _, mock_client, _ = mock_chromadb
        ChromaRetriever(collection_name="test")
        mock_client.get_or_create_collection.assert_called_once_with(
            name="test", metadata={"hnsw:space": "cosine"}
        )

    def test_init_connection_error(self):
        """Retriever raises ProviderConnectionError on init failure."""
        with patch(
            "openagent_eval.providers.retrievers.chroma.chromadb"
        ) as mock_chroma:
            mock_chroma.Client.side_effect = Exception("Connection failed")
            with pytest.raises(ProviderConnectionError, match="Failed to initialize"):
                ChromaRetriever(collection_name="test")


# ---------------------------------------------------------------------------
# retrieve() tests
# ---------------------------------------------------------------------------
async def test_optional_metadata_is_absent(retriever):
    retriever._collection.query.return_value["metadatas"] = None
    assert [doc.metadata for doc in await retriever.retrieve("Q")] == [{}, {}]


async def test_incomplete_results_raise_provider_error(retriever):
    retriever._collection.query.return_value["distances"] = None
    with pytest.raises(ProviderExecutionError):
        await retriever.retrieve("Q")


class TestChromaRetrieve:
    """Tests for ChromaRetriever.retrieve()."""

    @pytest.mark.asyncio
    async def test_retrieve_success(self, retriever: ChromaRetriever):
        """retrieve() returns Document list on success."""
        docs = await retriever.retrieve("machine learning", k=2)
        assert len(docs) == 2
        assert docs[0].content == "First document"
        assert docs[0].id == "doc-1"
        assert docs[0].metadata == {"source": "file1.txt"}
        assert docs[1].content == "Second document"
        assert docs[1].id == "doc-2"

    @pytest.mark.asyncio
    async def test_retrieve_scores_normalised(self, retriever: ChromaRetriever):
        """retrieve() normalises cosine distance to 0-1 range."""
        docs = await retriever.retrieve("test", k=2)
        # Cosine distance 0.1: 1 - 0.1 / 2.0 = 0.95
        assert docs[0].score == pytest.approx(0.95)
        # Cosine distance 0.3: 1 - 0.3 / 2.0 = 0.85
        assert docs[1].score == pytest.approx(0.85)

    @pytest.mark.asyncio
    async def test_retrieve_best_match_has_highest_score(self, mock_chromadb):
        """The closest match gets the highest score."""
        _, _, mock_collection = mock_chromadb
        mock_collection.query.return_value = {
            "ids": [["best", "middle", "worst"]],
            "documents": [["Best doc", "Middle doc", "Worst doc"]],
            "metadatas": [[{}, {}, {}]],
            "distances": [[0.0, 0.6, 1.8]],
        }
        retriever = ChromaRetriever(collection_name="ranking")
        docs = await retriever.retrieve("test", k=3)
        scores = [doc.score for doc in docs]
        assert scores[0] == 1.0
        assert scores[0] > scores[1] > scores[2]
        assert all(0.0 <= score <= 1.0 for score in scores)

    @pytest.mark.asyncio
    async def test_retrieve_empty_results(self, mock_chromadb):
        """retrieve() returns empty list when no results."""
        _, _, mock_collection = mock_chromadb
        mock_collection.query.return_value = {
            "ids": [[]],
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]],
        }
        retriever = ChromaRetriever(collection_name="empty")
        docs = await retriever.retrieve("nonexistent query")
        assert docs == []

    @pytest.mark.asyncio
    async def test_retrieve_query_error(self, mock_chromadb):
        """retrieve() raises ProviderExecutionError on query failure."""
        _, _, mock_collection = mock_chromadb
        mock_collection.query.side_effect = Exception("Query failed")
        retriever = ChromaRetriever(collection_name="error")

        with pytest.raises(ProviderExecutionError, match="query failed"):
            await retriever.retrieve("test query")

    @pytest.mark.asyncio
    async def test_retrieve_with_l2_distance(self, mock_chromadb):
        """retrieve() inverts L2 distance into a decreasing similarity."""
        _, _, mock_collection = mock_chromadb
        mock_collection.query.return_value = {
            "ids": [["doc-1"]],
            "documents": [["Test doc"]],
            "metadatas": [[{}]],
            "distances": [[2.5]],  # L2 distance 2.5 -> 1 / (1 + 2.5)
        }
        retriever = ChromaRetriever(collection_name="l2_test", distance_fn="l2")
        docs = await retriever.retrieve("test", k=1)
        assert docs[0].score == pytest.approx(1 / 3.5)

    @pytest.mark.asyncio
    async def test_retrieve_with_ip_distance(self, mock_chromadb):
        """retrieve() converts IP distance to similarity."""
        _, _, mock_collection = mock_chromadb
        mock_collection.query.return_value = {
            "ids": [["doc-1"]],
            "documents": [["Test doc"]],
            "metadatas": [[{}]],
            "distances": [[0.2]],  # IP distance 0.2 -> 1 - 0.2
        }
        retriever = ChromaRetriever(collection_name="ip_test", distance_fn="ip")
        docs = await retriever.retrieve("test", k=1)
        assert docs[0].score == pytest.approx(0.8)

    @pytest.mark.asyncio
    async def test_retrieve_negative_distance_clamped(self, mock_chromadb):
        """retrieve() clamps negative cosine distances to 1.0."""
        _, _, mock_collection = mock_chromadb
        mock_collection.query.return_value = {
            "ids": [["doc-1"]],
            "documents": [["Test doc"]],
            "metadatas": [[{}]],
            "distances": [[-0.5]],  # 1 - (-0.5) / 2 = 1.25 -> clamped
        }
        retriever = ChromaRetriever(collection_name="neg_test")
        docs = await retriever.retrieve("test", k=1)
        assert docs[0].score == 1.0

    @pytest.mark.asyncio
    async def test_retrieve_passes_query_to_collection(
        self, retriever: ChromaRetriever
    ):
        """retrieve() passes query and k to collection.query()."""
        await retriever.retrieve("test query", k=3)
        retriever._collection.query.assert_called_once_with(
            query_texts=["test query"],
            n_results=3,
            include=["documents", "metadatas", "distances"],
        )

    # --- M16 regression test ---
    @pytest.mark.asyncio
    async def test_retrieve_clamps_n_results(self, mock_chromadb):
        """M16: n_results must be clamped to collection.count()."""
        _, _, mock_collection = mock_chromadb
        mock_collection.count.return_value = 2
        mock_collection.query.return_value = {
            "ids": [["d1", "d2"]],
            "documents": [["A", "B"]],
            "metadatas": [[{}, {}]],
            "distances": [[0.1, 0.2]],
        }
        retriever = ChromaRetriever(collection_name="small")
        docs = await retriever.retrieve("query", k=10)
        assert len(docs) == 2
        # The actual call should have n_results=2 (clamped), not 10.
        mock_collection.query.assert_called_once_with(
            query_texts=["query"],
            n_results=2,
            include=["documents", "metadatas", "distances"],
        )


# ---------------------------------------------------------------------------
# Distance normalisation tests
# ---------------------------------------------------------------------------
class TestChromaNormaliseDistance:
    """Tests for normalize_distance() from _scoring module."""

    def test_cosine_normalisation(self):
        """Cosine distance is inverted and divided by 2."""
        assert normalize_distance(0.0, space="cosine") == 1.0
        assert normalize_distance(1.0, space="cosine") == 0.5
        assert normalize_distance(2.0, space="cosine") == 0.0

    def test_l2_normalisation(self):
        """L2 distance is inverted into a decreasing similarity."""
        assert normalize_distance(0.0, space="l2") == 1.0
        assert normalize_distance(0.5, space="l2") == pytest.approx(2 / 3)
        assert normalize_distance(1.5, space="l2") == pytest.approx(1 / 2.5)

    def test_negative_distance_clamped(self):
        """Negative cosine distances are clamped to 1."""
        assert normalize_distance(-1.0, space="cosine") == 1.0
