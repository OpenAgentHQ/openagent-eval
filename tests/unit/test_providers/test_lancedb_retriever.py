"""LanceDB retriever with a mocked client, so lancedb doesn't need to be installed.

``tests/integration/test_lancedb_retriever.py`` runs it on a real database.
"""

from __future__ import annotations

import asyncio
import sys
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from openagent_eval.config.models import EmbedderConfig, RetrieverConfig
from openagent_eval.exceptions.provider import (
    ProviderConnectionError,
    ProviderError,
    ProviderExecutionError,
)
from openagent_eval.providers.embedders.mock import MockEmbedder
from openagent_eval.providers.factory import get_retriever
from openagent_eval.providers.retrievers.lancedb import LanceDBRetriever

if TYPE_CHECKING:
    from pathlib import Path

COLUMNS = ["id", "content", "vector", "source"]


class FakeLanceDB:
    """Stand in for the lancedb package, with one table."""

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = [
            {"id": 7, "content": "Paris", "source": "a.txt", "_distance": 0.0},
            {"id": 8, "content": "Nile", "source": "b.txt", "_distance": 1.0},
        ]
        # Each query method returns the same query, as LanceDB's builder does.
        self.query = MagicMock()
        for method in ("nearest_to", "column", "distance_type", "select", "limit"):
            getattr(self.query, method).return_value = self.query
        self.query.to_list = AsyncMock(side_effect=lambda: self.rows)
        self.table = MagicMock()
        self.table.query.return_value = self.query
        self.table.schema = AsyncMock(return_value=MagicMock(names=COLUMNS))
        self.db = MagicMock(open_table=AsyncMock(return_value=self.table))
        self.connect_async = AsyncMock(return_value=self.db)


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> FakeLanceDB:
    fake = FakeLanceDB()
    monkeypatch.setitem(sys.modules, "lancedb", fake)
    return fake


def make(folder: Path, **settings: Any) -> LanceDBRetriever:
    options = {"uri": str(folder), "table": "docs", "embedder": MockEmbedder()}
    return LanceDBRetriever(**{**options, **settings})


async def test_retrieve_returns_documents(client: FakeLanceDB, tmp_path: Path) -> None:
    docs = await make(tmp_path).retrieve("capital of France", k=2)

    assert [doc.content for doc in docs] == ["Paris", "Nile"]
    assert [doc.id for doc in docs] == ["7", "8"]
    assert docs[0].metadata == {"source": "a.txt"}


async def test_query_uses_the_settings(client: FakeLanceDB, tmp_path: Path) -> None:
    client.table.schema.return_value.names = ["text", "embedding", "source"]
    embedder = MockEmbedder()
    client.rows = [{"text": "Paris", "source": "a.txt", "_distance": 0.0}]

    (doc,) = await make(
        tmp_path,
        embedder=embedder,
        metric="L2",
        content_column="text",
        vector_column="embedding",
    ).retrieve("q", k=3)

    client.connect_async.assert_awaited_once_with(str(tmp_path))
    client.db.open_table.assert_awaited_once_with("docs")
    client.query.nearest_to.assert_called_once_with(await embedder.embed_query("q"))
    client.query.column.assert_called_once_with("embedding")
    client.query.distance_type.assert_called_once_with("l2")
    client.query.limit.assert_called_once_with(3)
    # The vectors are left out of the results.
    client.query.select.assert_called_once_with(["text", "source", "_distance"])
    assert (doc.content, doc.id) == ("Paris", None)


@pytest.mark.parametrize(
    ("metric", "distances", "scores"),
    [
        ("cosine", [0.0, 0.5, 1.0, 2.0], [1.0, 0.75, 0.5, 0.0]),
        ("l2", [0.0, 1.0, 3.0], [1.0, 0.5, 0.25]),
        ("dot", [0.0, 0.25, 1.0, 5.0], [1.0, 0.75, 0.0, 0.0]),
    ],
)
async def test_closer_documents_score_higher(
    client: FakeLanceDB,
    tmp_path: Path,
    metric: str,
    distances: list[float],
    scores: list[float],
) -> None:
    client.rows = [{"content": "x", "_distance": distance} for distance in distances]

    docs = await make(tmp_path, metric=metric).retrieve("q")

    assert [doc.score for doc in docs] == pytest.approx(scores)


async def test_row_without_a_distance_is_skipped(
    client: FakeLanceDB, tmp_path: Path
) -> None:
    client.rows.append({"id": 9, "content": "", "_distance": float("nan")})

    docs = await make(tmp_path).retrieve("q")

    assert [doc.id for doc in docs] == ["7", "8"]


async def test_null_content_becomes_empty_text(
    client: FakeLanceDB, tmp_path: Path
) -> None:
    client.rows = [{"id": None, "content": None, "_distance": 0.0}]

    (doc,) = await make(tmp_path).retrieve("q")

    assert (doc.content, doc.id) == ("", None)


async def test_table_is_opened_once(client: FakeLanceDB, tmp_path: Path) -> None:
    retriever = make(tmp_path)
    await retriever.retrieve("one")
    await retriever.retrieve("two")

    client.db.open_table.assert_awaited_once()


def test_retriever_works_in_a_second_event_loop(
    client: FakeLanceDB, tmp_path: Path
) -> None:
    retriever = make(tmp_path)

    assert len(asyncio.run(retriever.retrieve("one"))) == 2
    assert len(asyncio.run(retriever.retrieve("two"))) == 2


async def test_missing_folder_is_an_error_and_is_not_created(
    client: FakeLanceDB, tmp_path: Path
) -> None:
    folder = tmp_path / "typo"

    with pytest.raises(ProviderConnectionError, match="LanceDB folder not found"):
        await make(folder).retrieve("q")

    client.connect_async.assert_not_awaited()
    assert not folder.exists()


async def test_remote_uri_is_passed_to_lancedb(client: FakeLanceDB) -> None:
    retriever = LanceDBRetriever(
        uri="s3://bucket/db", table="docs", embedder=MockEmbedder()
    )
    await retriever.retrieve("q")

    client.connect_async.assert_awaited_once_with("s3://bucket/db")


async def test_missing_table_names_the_table(
    client: FakeLanceDB, tmp_path: Path
) -> None:
    client.db.open_table.side_effect = ValueError("Table 'docs' was not found")

    with pytest.raises(ProviderConnectionError, match="table 'docs'.*was not found"):
        await make(tmp_path).retrieve("q")


@pytest.mark.parametrize("setting", ["content_column", "vector_column"])
async def test_missing_column_lists_the_columns(
    client: FakeLanceDB, tmp_path: Path, setting: str
) -> None:
    message = f"no column 'absent'. Set {setting} to one of: id, content, vector"

    with pytest.raises(ProviderConnectionError, match=message):
        await make(tmp_path, **{setting: "absent"}).retrieve("q")


async def test_failed_search_raises_provider_error(
    client: FakeLanceDB, tmp_path: Path
) -> None:
    client.query.to_list.side_effect = ValueError("query dim(8) doesn't match")

    with pytest.raises(ProviderExecutionError, match="LanceDB search failed.*dim"):
        await make(tmp_path).retrieve("q")


def test_embedder_is_required(client: FakeLanceDB, tmp_path: Path) -> None:
    with pytest.raises(ProviderConnectionError, match="requires an embedder"):
        make(tmp_path, embedder=None)


def test_unknown_metric_is_rejected(client: FakeLanceDB, tmp_path: Path) -> None:
    with pytest.raises(ProviderError, match="cosine, l2, dot"):
        make(tmp_path, metric="hamming")


def test_missing_package_names_the_extra(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setitem(sys.modules, "lancedb", None)

    with pytest.raises(ImportError, match=r"openagent-eval\[lancedb\]"):
        make(tmp_path)


def test_factory_builds_it_and_reports_a_misspelled_setting(
    client: FakeLanceDB, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    config = RetrieverConfig(
        provider="lancedb",
        settings={"uri": str(tmp_path), "table": "docs", "metrc": "l2"},
        embedder=EmbedderConfig(provider="mock", model="mock"),
    )

    assert isinstance(get_retriever(config), LanceDBRetriever)
    assert "Did you mean 'metric'?" in caplog.text
