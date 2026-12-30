"""Metric models must not use the Apple GPU at the same time as an embedder."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from openagent_eval.metrics import _embeddings
from openagent_eval.metrics.generation.similarity import SemanticSimilarity
from openagent_eval.utils import mps

if TYPE_CHECKING:
    from collections.abc import Callable


def _similarity(model: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    metric = SemanticSimilarity()
    metric._cached_model = model
    metric.evaluate(answer="a", ground_truth="b")


def _cosine(model: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_embeddings, "_model", lambda: model)
    with pytest.raises(RuntimeError, match="stop here"):
        _embeddings.cosine("a", "b")


@pytest.mark.parametrize("score", [_similarity, _cosine])
@pytest.mark.parametrize(("device", "locked"), [("mps", True), ("cpu", False)])
def test_metric_encode_takes_the_shared_lock_on_mps(
    monkeypatch: pytest.MonkeyPatch,
    score: Callable[[Any, pytest.MonkeyPatch], None],
    device: str,
    locked: bool,
) -> None:
    pytest.importorskip("sklearn")
    seen: list[bool] = []

    def encode(*_: object, **__: object) -> None:
        seen.append(mps._ENCODE_LOCK.locked())
        raise RuntimeError("stop here")

    model = SimpleNamespace(device=SimpleNamespace(type=device), encode=encode)
    score(model, monkeypatch)
    assert seen == [locked]
    assert not mps._ENCODE_LOCK.locked()
