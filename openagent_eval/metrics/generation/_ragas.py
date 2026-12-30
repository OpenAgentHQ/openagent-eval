"""Scoring with Ragas metrics (tested with Ragas 0.4)."""

from __future__ import annotations

import math
from typing import Any


def ragas_score(
    metric: Any, *, question: str, answer: str, contexts: list[str]
) -> float:
    """Score one answer with a Ragas metric, limited to 0-1.

    Raises:
        ImportError: If Ragas is not installed.
        ValueError: If Ragas returns no usable score.
    """
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics.base import MetricWithEmbeddings

    # Ragas 0.4 builds an OpenAI embeddings client with no embed_query when
    # none is passed, so answer_relevancy fails on every item. Pass the
    # factory's client for metrics that need one; faithfulness needs none.
    embeddings = None
    if isinstance(metric, MetricWithEmbeddings):
        from ragas.embeddings.base import embedding_factory

        embeddings = embedding_factory()

    dataset = Dataset.from_dict(
        {"question": [question], "answer": [answer], "contexts": [contexts or [""]]}
    )
    result: Any = evaluate(
        dataset,
        metrics=[metric],
        embeddings=embeddings,
        raise_exceptions=True,
        show_progress=False,
        allow_nest_asyncio=False,
    )
    score = float(result[metric.name][0])
    if math.isnan(score):
        raise ValueError(f"Ragas returned no {metric.name} score")
    return max(0.0, min(1.0, score))
