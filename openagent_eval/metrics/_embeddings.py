"""Sentence-embedding similarity shared by metrics."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from openagent_eval.utils.mps import encode_guard

_MODEL_NAME = "all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def _model() -> Any:
    """Load the embedding model once per process."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(_MODEL_NAME)


def cosine(text_a: str, text_b: str) -> float:
    """Return the cosine similarity of two texts, limited to 0-1.

    Rounding can put identical texts just above 1, and unrelated texts can be
    slightly negative.

    Raises:
        ImportError: If sentence-transformers is not installed.
    """
    model = _model()
    with encode_guard(model):
        first, second = model.encode([text_a, text_b], normalize_embeddings=True)
    return max(0.0, min(1.0, float(first @ second)))
