"""Search a real LanceDB database in a temporary folder."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

lancedb = pytest.importorskip("lancedb")

from openagent_eval.exceptions.provider import ProviderConnectionError  # noqa: E402
from openagent_eval.providers.embedders.mock import MockEmbedder  # noqa: E402
from openagent_eval.providers.retrievers.lancedb import LanceDBRetriever  # noqa: E402

if TYPE_CHECKING:
    from pathlib import Path

TEXTS = ["Paris is the capital of France.", "The Nile is a river.", "Water boils."]


@pytest.fixture
async def folder(tmp_path: Path) -> str:
    """A database whose ``docs`` table holds TEXTS."""
    vectors = await MockEmbedder().embed(TEXTS)
    db = await lancedb.connect_async(str(tmp_path))
    await db.create_table(
        "docs",
        [
            {"id": i, "content": text, "vector": vector, "source": f"{i}.txt"}
            for i, (text, vector) in enumerate(zip(TEXTS, vectors, strict=True))
        ],
    )
    return str(tmp_path)


@pytest.mark.parametrize("metric", ["cosine", "l2"])
async def test_best_match_comes_first(folder: str, metric: str) -> None:
    retriever = LanceDBRetriever(
        uri=folder, table="docs", embedder=MockEmbedder(), metric=metric
    )

    docs = await retriever.retrieve(TEXTS[1], k=3)

    assert (docs[0].content, docs[0].id) == (TEXTS[1], "1")
    assert docs[0].metadata == {"source": "1.txt"}
    assert docs[0].score == pytest.approx(1.0, abs=1e-5)
    scores = [doc.score for doc in docs]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] > scores[-1]


async def test_retrieve_honours_k(folder: str) -> None:
    retriever = LanceDBRetriever(uri=folder, table="docs", embedder=MockEmbedder())

    assert len(await retriever.retrieve("rivers", k=1)) == 1


async def test_missing_table_is_reported(folder: str) -> None:
    retriever = LanceDBRetriever(uri=folder, table="absent", embedder=MockEmbedder())

    with pytest.raises(ProviderConnectionError, match="absent.*not found"):
        await retriever.retrieve("anything")
