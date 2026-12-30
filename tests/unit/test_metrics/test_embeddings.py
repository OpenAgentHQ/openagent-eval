"""Tests for the shared embedding similarity."""

from __future__ import annotations

import sys

import pytest

from openagent_eval.metrics import _embeddings
from openagent_eval.metrics.generation.bertscore import BERTScore


class _Vector(tuple):  # type: ignore[type-arg]
    def __matmul__(self, other: _Vector) -> float:
        return float(sum(a * b for a, b in zip(self, other, strict=True)))


class _Model:
    def __init__(self, first: _Vector, second: _Vector) -> None:
        self._vectors = [first, second]

    def encode(self, texts: list[str], **_: object) -> list[_Vector]:
        return self._vectors


@pytest.mark.parametrize(
    ("second", "expected"),
    [((1.0000001, 0.0), 1.0), ((-0.2, 0.9), 0.0), ((0.6, 0.8), 0.6)],
)
def test_bertscore_fallback_stays_between_zero_and_one(
    monkeypatch: pytest.MonkeyPatch, second: tuple[float, float], expected: float
) -> None:
    """Out-of-range cosines used to switch silently to word overlap."""
    model = _Model(_Vector((1.0, 0.0)), _Vector(second))
    monkeypatch.setattr(_embeddings, "_model", lambda: model)
    monkeypatch.setitem(sys.modules, "bert_score", None)

    result = BERTScore().evaluate(answer="a", ground_truth="b")

    assert result.score == expected
    assert result.metadata["method"] == "sentence_transformers_fallback"
