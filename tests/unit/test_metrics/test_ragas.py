"""Faithfulness and answer relevancy must call the Ragas 0.4 API (#460)."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from openagent_eval.metrics.generation import _ragas
from openagent_eval.metrics.generation.faithfulness import Faithfulness
from openagent_eval.metrics.generation.relevancy import AnswerRelevancy


class _MetricWithEmbeddings:
    """Stands in for ragas.metrics.base.MetricWithEmbeddings."""

    name = "answer_relevancy"


@pytest.fixture
def ragas(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Fake ``ragas`` whose metrics have no ``evaluate``, as in 0.4.

    Like 0.4, answer_relevancy is a MetricWithEmbeddings, and the factory
    supplies its embeddings client. Faithfulness needs none.
    """
    client = object()
    state = SimpleNamespace(score=0.8, rows=None, options=None, client=client)

    def evaluate(rows: Any, metrics: list[Any], **options: Any) -> dict[str, Any]:
        state.rows, state.options = rows, options
        return {metrics[0].name: [state.score]}

    def embedding_factory() -> object:
        return client

    package, metrics, datasets = (
        ModuleType("ragas"),
        ModuleType("ragas.metrics"),
        ModuleType("datasets"),
    )
    base, embeddings = (
        ModuleType("ragas.metrics.base"),
        ModuleType("ragas.embeddings.base"),
    )
    package.evaluate = evaluate  # type: ignore[attr-defined]
    base.MetricWithEmbeddings = _MetricWithEmbeddings  # type: ignore[attr-defined]
    embeddings.embedding_factory = embedding_factory  # type: ignore[attr-defined]
    metrics.faithfulness = SimpleNamespace(name="faithfulness")  # type: ignore[attr-defined]
    metrics.answer_relevancy = _MetricWithEmbeddings()  # type: ignore[attr-defined]
    datasets.Dataset = SimpleNamespace(from_dict=dict)  # type: ignore[attr-defined]
    for module in (package, metrics, datasets, base, embeddings):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return state


def test_faithfulness_passes_the_question(ragas: SimpleNamespace) -> None:
    result = Faithfulness().evaluate(question="Q?", answer="A.", contexts=["C."])

    assert (result.score, result.metadata["method"]) == (0.8, "ragas")
    assert ragas.rows == {"question": ["Q?"], "answer": ["A."], "contexts": [["C."]]}
    assert ragas.options["raise_exceptions"] is True
    assert ragas.options["embeddings"] is None


def test_answer_relevancy_uses_ragas(ragas: SimpleNamespace) -> None:
    ragas.score = 1.0000001

    result = AnswerRelevancy().evaluate(question="Q?", answer="A.")

    assert (result.score, result.metadata["method"]) == (1.0, "ragas")
    assert ragas.options["embeddings"] is ragas.client


def test_missing_score_is_an_error(ragas: SimpleNamespace) -> None:
    """The metric then tries its next method instead of reporting NaN."""
    ragas.score = float("nan")

    with pytest.raises(ValueError, match="no faithfulness score"):
        _ragas.ragas_score(
            SimpleNamespace(name="faithfulness"),
            question="Q?",
            answer="A.",
            contexts=["C."],
        )
