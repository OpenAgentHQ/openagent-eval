"""Score retrievers on the legal benchmark, offline.

    python benchmark.py                          # random and BM25
    python benchmark.py random bm25 embeddings   # also a local embedding model
    python benchmark.py bm25 --k 10

``bm25`` needs the ``bm25`` extra. ``embeddings`` needs
``sentence-transformers`` and downloads all-MiniLM-L6-v2 on first use.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
from pathlib import Path
from typing import TYPE_CHECKING, Any

from openagent_eval.config.models import Config
from openagent_eval.core.engine import Engine
from openagent_eval.providers.base.retriever import Retriever
from openagent_eval.providers.models import Document

if TYPE_CHECKING:
    from collections.abc import Callable

DATA_DIR = Path(__file__).parent / "data"
METRICS = ("hit_rate", "context_recall", "mrr", "ndcg")


class RandomRetriever(Retriever):
    """Return random passages: the score that searching has to beat."""

    name = "random"
    description = "Seeded random passages"

    def __init__(self, documents: list[dict[str, Any]], seed: int = 0) -> None:
        """Store the passages to draw from."""
        self._documents = documents
        self._seed = seed

    async def retrieve(self, query: str, k: int = 5, **_: Any) -> list[Document]:
        """Return ``k`` passages that depend only on the seed and the query."""
        rng = random.Random(f"{self._seed}:{query}")
        return [
            Document(content=d["content"], metadata=d["metadata"], id=d["id"])
            for d in rng.sample(self._documents, min(k, len(self._documents)))
        ]


def _bm25(documents: list[dict[str, Any]]) -> Retriever:
    from openagent_eval.providers.retrievers.bm25 import BM25Retriever

    return BM25Retriever(documents=documents, tokenizer="simple")


def _embeddings(documents: list[dict[str, Any]]) -> Retriever:
    from openagent_eval.providers.embedders.sentence_transformers import (
        SentenceTransformerEmbedder,
    )
    from openagent_eval.providers.retrievers.memory import MemoryRetriever

    embedder = SentenceTransformerEmbedder(model="all-MiniLM-L6-v2")
    return MemoryRetriever(documents=documents, embedder=embedder)


RETRIEVERS: dict[str, Callable[[list[dict[str, Any]]], Retriever]] = {
    "random": RandomRetriever,
    "bm25": _bm25,
    "embeddings": _embeddings,
}


def _read(filename: str) -> list[dict[str, Any]]:
    data: list[dict[str, Any]] = json.loads(
        (DATA_DIR / filename).read_text(encoding="utf-8")
    )
    return data


def score(name: str, k: int = 5) -> dict[str, float]:
    """Return the mean of each metric for one retriever over every question.

    Raises:
        RuntimeError: If any question's retrieval or scoring failed, or the
            installed package is too old to report that.
    """
    config = Config.model_validate(
        {
            "dataset": {"path": str(DATA_DIR / "qa.json"), "format": "json"},
            "llm": {"provider": "mock", "model": "mock-model"},
            "retriever": {"provider": "mock", "settings": {"k": k}},
            "metrics": {"retrieval": list(METRICS), "generation": []},
            "parallel": False,
        }
    )
    engine = Engine(config, retriever=RETRIEVERS[name](_read("corpus.json")))
    try:
        report = asyncio.run(engine.run(_read("qa.json")))
    finally:
        engine.shutdown()

    summary = report.summary
    if "retrieval_failures" not in summary:
        # Older versions don't report failures, so a bad run would look valid.
        raise RuntimeError("benchmark.py needs openagent-eval 1.0.0 or later")
    if summary["retrieval_failures"]:
        raise RuntimeError(f"{name}: retrieval failed: {summary['retrieval_error']}")
    if summary["metric_errors"] or summary["failed_evaluations"]:
        raise RuntimeError(f"{name}: some questions could not be scored: {summary}")
    return {metric: summary["metrics_summary"][metric] for metric in METRICS}


def main() -> None:
    """Print a table of scores."""
    parser = argparse.ArgumentParser(description="Score retrievers on legal questions.")
    parser.add_argument("retrievers", nargs="*", help=", ".join(RETRIEVERS))
    parser.add_argument("--k", type=int, default=5, help="passages per question")
    args = parser.parse_args()
    unknown = sorted(set(args.retrievers) - set(RETRIEVERS))
    if unknown:
        parser.error(f"unknown retriever: {', '.join(unknown)}")
    if args.k < 1:
        parser.error("--k must be at least 1")

    print(f"| Retriever (k={args.k}) | " + " | ".join(METRICS) + " |")
    print("|---|" + "---|" * len(METRICS))
    for name in args.retrievers or ["random", "bm25"]:
        scores = score(name, args.k)
        print(f"| {name} | " + " | ".join(f"{scores[m]:.2f}" for m in METRICS) + " |")


if __name__ == "__main__":
    main()
