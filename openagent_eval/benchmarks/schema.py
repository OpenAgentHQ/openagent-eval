"""Version 1 of the community benchmark payload schema.

This is the reviewed allowlist from RFC 0001, with the decisions recorded in
issue #438. Every field is listed here. Anything not listed is never sent, and
expanding the payload needs a new review and a new ``SCHEMA_VERSION``.
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

SCHEMA_VERSION = 1

#: A report must have at least this many successful evaluations, and a metric
#: must be scored on at least this many items to be included.
MIN_SAMPLE_COUNT = 10

#: Metric values are rounded to this many decimal places.
METRIC_DECIMALS = 2

#: The public repository that receives submissions as reviewed issues.
BENCHMARK_REPOSITORY = "OpenAgentHQ/openagent-eval-benchmarks"

#: Fixed task vocabulary. Free-form dataset names are never sent.
TASK_LABELS: tuple[str, ...] = (
    "general_qa",
    "customer_support",
    "technical_docs",
    "code",
    "legal",
    "medical",
    "finance",
    "education",
    "ecommerce",
    "other",
)

#: Built-in quality metrics that may be submitted. Latency, token count and
#: cost describe the user's hardware and provider account rather than result
#: quality, and plugin metrics are not reviewed, so they are excluded.
ALLOWED_METRICS: frozenset[str] = frozenset(
    {
        "context_precision",
        "context_recall",
        "recall_at_k",
        "precision_at_k",
        "hit_rate",
        "mrr",
        "ndcg",
        "faithfulness",
        "answer_relevancy",
        "hallucination",
        "semantic_similarity",
        "exact_match",
        "f1_score",
        "bleu",
        "rouge",
        "bertscore",
        "safety",
        "schema_conformance",
        "tool_call_correctness",
    }
)

#: Built-in retrievers. Anything else, including plugins, is sent as ``other``.
RETRIEVER_LABELS: tuple[str, ...] = (
    "chroma",
    "memory",
    "bm25",
    "http",
    "qdrant",
    "pinecone",
    "weaviate",
    "faiss",
    "pgvector",
    "elasticsearch",
    "opensearch",
    "mock",
    "other",
)

#: Retrieval depth buckets as ``(label, lowest k, highest k)``.
TOP_K_BUCKETS: tuple[tuple[str, int, int | None], ...] = (
    ("1-3", 1, 3),
    ("4-5", 4, 5),
    ("6-10", 6, 10),
    ("11-20", 11, 20),
    ("21+", 21, None),
)

TaskLabel = Literal[
    "general_qa",
    "customer_support",
    "technical_docs",
    "code",
    "legal",
    "medical",
    "finance",
    "education",
    "ecommerce",
    "other",
]
RetrieverLabel = Literal[
    "chroma",
    "memory",
    "bm25",
    "http",
    "qdrant",
    "pinecone",
    "weaviate",
    "faiss",
    "pgvector",
    "elasticsearch",
    "opensearch",
    "mock",
    "other",
]
TopKBucket = Literal["1-3", "4-5", "6-10", "11-20", "21+"]


class BenchmarkConfig(BaseModel):
    """Coarse configuration descriptors used to group comparable runs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    retriever: RetrieverLabel
    top_k: TopKBucket | None = Field(
        None, description="Retrieval depth bucket, or None when not set"
    )


class BenchmarkPayload(BaseModel):
    """The complete document a submission contains. Nothing else is sent."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    openagent_eval_version: str = Field(..., max_length=32)
    task: TaskLabel
    pipeline: Literal["rag", "agent"]
    sample_count: int = Field(..., ge=MIN_SAMPLE_COUNT)
    metrics: dict[str, float] = Field(..., min_length=1)
    config: BenchmarkConfig

    @field_validator("metrics")
    @classmethod
    def _allowlisted_metrics(cls, value: dict[str, float]) -> dict[str, float]:
        """Reject metric names outside the allowlist and non-finite values."""
        unknown = sorted(set(value) - ALLOWED_METRICS)
        if unknown:
            raise ValueError(f"metrics not in the benchmark allowlist: {unknown}")
        if not all(math.isfinite(score) for score in value.values()):
            raise ValueError("metric values must be finite numbers")
        return value
