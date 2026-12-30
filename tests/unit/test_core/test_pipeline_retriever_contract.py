"""Regression test for issue #53.

Verifies that ``openagent_eval/core/pipeline.py`` passes
``ground_truth_contexts`` to every retriever through the public
``Retriever.retrieve`` signature instead of special-casing the mock retriever
by name.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from openagent_eval.config.models import (
    Config,
    DatasetConfig,
    LLMConfig,
    MetricsConfig,
    ReportConfig,
    RetrieverConfig,
)
from openagent_eval.core.pipeline import Pipeline
from openagent_eval.providers.base.retriever import Retriever
from openagent_eval.providers.models import Document

if TYPE_CHECKING:
    from openagent_eval.metrics.base import MetricResult


class _NonMockRetriever(Retriever):
    """Non-mock retriever that records the ground_truth_contexts it receives."""

    name = "not-mock"
    description = "Records ground_truth_contexts for regression testing"

    def __init__(self) -> None:
        self.captured_ground_truth_contexts: list[str] | None = None

    async def retrieve(
        self,
        query: str,
        k: int = 5,
        *,
        ground_truth_contexts: list[str] | None = None,
    ) -> list[Document]:
        self.captured_ground_truth_contexts = ground_truth_contexts
        return [
            Document(
                content="retrieved context",
                score=1.0,
                id="doc-1",
            )
        ]


class _LegacyRetriever(Retriever):
    """Out-of-tree retriever written against the old two-argument signature."""

    name = "legacy"
    description = "Legacy retriever with no ground_truth_contexts support"

    async def retrieve(self, query: str, k: int = 5) -> list[Document]:
        return [Document(content=f"legacy doc for {query}", score=1.0, id="legacy-1")]


@pytest.mark.asyncio
async def test_pipeline_passes_ground_truth_contexts_to_non_mock_retriever() -> None:
    """A retriever whose name is not ``mock`` still receives ground_truth_contexts."""
    expected_contexts = ["ground truth context one", "ground truth context two"]

    # A minimal fake LLM so the pipeline can run generation. The provider is not
    # the subject of this test.
    from openagent_eval.providers.llm.mock import MockLLMProvider

    config = Config(
        dataset=DatasetConfig(path="data/questions.json"),
        llm=LLMConfig(provider="mock", model="mock-model"),
        retriever=RetrieverConfig(provider="not-mock"),
        metrics=MetricsConfig(),
        report=ReportConfig(),
        parallel=False,
    )

    retriever = _NonMockRetriever()
    pipeline = Pipeline(config, retriever=retriever, llm=MockLLMProvider())

    await pipeline.execute(
        [
            {
                "question": "What is RAG?",
                "ground_truth": "RAG is retrieval augmented generation.",
                "ground_truth_contexts": expected_contexts,
            }
        ]
    )

    assert retriever.captured_ground_truth_contexts == expected_contexts


@pytest.mark.asyncio
async def test_pipeline_keeps_legacy_retriever_working() -> None:
    """A retriever with the old two-argument signature still returns documents.

    Before the capability-detection fix, the pipeline unconditionally passed
    ``ground_truth_contexts`` to every retriever. A legacy retriever raised
    ``TypeError``, which was swallowed by the bare ``except Exception`` in
    ``_retrieve``, causing it to silently return no documents. This test
    asserts that the legacy retriever's documents actually reach the result.
    """
    from openagent_eval.providers.llm.mock import MockLLMProvider

    config = Config(
        dataset=DatasetConfig(path="data/questions.json"),
        llm=LLMConfig(provider="mock", model="mock-model"),
        retriever=RetrieverConfig(provider="legacy"),
        metrics=MetricsConfig(),
        report=ReportConfig(),
        parallel=False,
    )

    retriever = _LegacyRetriever()
    pipeline = Pipeline(config, retriever=retriever, llm=MockLLMProvider())

    result = await pipeline.execute(
        [
            {
                "question": "What is RAG?",
                "ground_truth": "RAG is retrieval augmented generation.",
                "ground_truth_contexts": ["expected gt context"],
            }
        ]
    )

    assert result.results[0].contexts == ["legacy doc for What is RAG?"]


@pytest.mark.parametrize("k", [1, 5])
async def test_short_result_keeps_requested_cutoff(k: int) -> None:
    from openagent_eval.metrics.retrieval import (
        NDCG,
        ContextPrecision,
        PrecisionAtK,
        RecallAtK,
    )
    from openagent_eval.providers.llm.mock import MockLLMProvider

    config = Config(
        dataset=DatasetConfig(path="unused.json"),
        llm=LLMConfig(provider="mock", model="mock-model"),
        retriever=RetrieverConfig(provider="test", settings={"k": k}),
        cache=False,
        parallel=False,
    )
    metrics = [PrecisionAtK(), RecallAtK(), NDCG(), ContextPrecision()]
    pipeline = Pipeline(
        config,
        retriever=_NonMockRetriever(),
        llm=MockLLMProvider(),
        metrics=[(m.name, m) for m in metrics],
    )
    item = {
        "question": "What is RAG?",
        "ground_truth_contexts": ["retrieved context", "missing context"],
    }

    result = await pipeline.execute([item])

    assert result.results[0].contexts == ["retrieved context"]
    scores = result.results[0].metrics
    assert scores["precision_at_k"] == 1 / k
    assert scores["recall_at_k"] == 0.5
    assert scores["ndcg"] == pytest.approx(1.0 if k == 1 else 0.6131471927654584)
    assert scores["context_precision"] == 1.0


@pytest.mark.parametrize("failed", [False, True])
async def test_dataset_context_has_no_requested_cutoff(failed: bool) -> None:
    from openagent_eval.metrics.retrieval import PrecisionAtK
    from openagent_eval.providers.llm.mock import MockLLMProvider

    class FailingRetriever(_LegacyRetriever):
        async def retrieve(self, query: str, k: int = 5) -> list[Document]:
            raise RuntimeError("retrieval unavailable")

    config = Config(
        dataset=DatasetConfig(path="unused.json"),
        llm=LLMConfig(provider="mock", model="mock-model"),
        metrics=MetricsConfig(retrieval=[]),
        cache=False,
        parallel=False,
    )
    pipeline = Pipeline(
        config,
        retriever=FailingRetriever() if failed else None,
        llm=MockLLMProvider(),
        metrics=[("precision_at_k", PrecisionAtK())],
    )
    item = {"question": "Q?", "context": "source", "ground_truth_contexts": ["source"]}
    result = await pipeline.execute([item])
    assert (result.results[0].metadata["retrieval_error"] is not None) is failed
    assert result.results[0].metrics["precision_at_k"] == 1.0


@pytest.mark.parametrize("explicit", [True, False])
async def test_custom_precision_keeps_its_own_cutoff(explicit: bool) -> None:
    from openagent_eval.metrics.retrieval import PrecisionAtK
    from openagent_eval.providers.llm.mock import MockLLMProvider

    class CustomPrecision(PrecisionAtK):
        def evaluate(self, **kwargs: Any) -> MetricResult:
            if explicit:
                return super().evaluate(k=3, **kwargs)
            kwargs.setdefault("k", 3)
            return super().evaluate(**kwargs)

    config = Config(
        dataset=DatasetConfig(path="unused.json"),
        llm=LLMConfig(provider="mock", model="mock-model"),
        retriever=RetrieverConfig(provider="test", settings={"k": 5}),
        cache=False,
        parallel=False,
    )
    pipeline = Pipeline(
        config,
        retriever=_NonMockRetriever(),
        llm=MockLLMProvider(),
        metrics=[("custom_precision", CustomPrecision())],
    )
    item = {"question": "Q?", "ground_truth_contexts": ["retrieved context"]}
    result = await pipeline.execute([item])
    assert result.results[0].metrics["custom_precision"] == 1 / 3
