"""Evaluation metrics for OpenAgent Eval.

This package provides all evaluation metrics organized by category:
- Retrieval metrics: Context precision, recall, MRR, NDCG, etc.
- Generation metrics: Faithfulness, relevancy, hallucination, BLEU, ROUGE, etc.
- NLI components: Claim checking for faithfulness, hallucination and safety
- Performance metrics: Latency tracking
- Cost metrics: Token counting and cost estimation

All metrics implement the BaseMetric interface and return MetricResult.
"""

from openagent_eval.metrics.agent import ToolCallCorrectness
from openagent_eval.metrics.base import BaseMetric, MetricResult
from openagent_eval.metrics.cost import CostEstimateMetric, TokenCountMetric
from openagent_eval.metrics.generation import (
    BLEU,
    ROUGE,
    AnswerRelevancy,
    AsyncLLMJudgeMetric,
    BERTScore,
    ExactMatch,
    F1Score,
    Faithfulness,
    HallucinationDetection,
    JudgeCriteria,
    LLMJudgeMetric,
    SafetyMetric,
    SchemaConformance,
    SemanticSimilarity,
)
from openagent_eval.metrics.nli import (
    Claim,
    ClaimExtractor,
    EvidenceFinder,
    EvidenceMatch,
    NLIJudge,
    NLILabel,
    NLIResult,
)
from openagent_eval.metrics.performance import LatencyMetric
from openagent_eval.metrics.retrieval import (
    MRR,
    NDCG,
    ContextPrecision,
    ContextRecall,
    HitRate,
    PrecisionAtK,
    RecallAtK,
)

__all__ = [
    # Base
    "BaseMetric",
    "MetricResult",
    "ToolCallCorrectness",
    # Retrieval
    "ContextPrecision",
    "ContextRecall",
    "HitRate",
    "MRR",
    "NDCG",
    "PrecisionAtK",
    "RecallAtK",
    # Generation
    "AnswerRelevancy",
    "BERTScore",
    "BLEU",
    "ExactMatch",
    "F1Score",
    "Faithfulness",
    "HallucinationDetection",
    "LLMJudgeMetric",
    "AsyncLLMJudgeMetric",
    "JudgeCriteria",
    "ROUGE",
    "SafetyMetric",
    "SchemaConformance",
    "SemanticSimilarity",
    # NLI
    "NLIJudge",
    "NLIResult",
    "NLILabel",
    "ClaimExtractor",
    "Claim",
    "EvidenceFinder",
    "EvidenceMatch",
    # Performance
    "LatencyMetric",
    # Cost
    "CostEstimateMetric",
    "TokenCountMetric",
]

# Metric registry for dynamic lookup
METRIC_REGISTRY: dict[str, type[BaseMetric]] = {
    "tool_call_correctness": ToolCallCorrectness,
    "context_precision": ContextPrecision,
    "context_recall": ContextRecall,
    "recall_at_k": RecallAtK,
    "precision_at_k": PrecisionAtK,
    "hit_rate": HitRate,
    "mrr": MRR,
    "ndcg": NDCG,
    "faithfulness": Faithfulness,
    "answer_relevancy": AnswerRelevancy,
    "hallucination": HallucinationDetection,
    "semantic_similarity": SemanticSimilarity,
    "exact_match": ExactMatch,
    "f1_score": F1Score,
    "bleu": BLEU,
    "rouge": ROUGE,
    "bertscore": BERTScore,
    "safety": SafetyMetric,
    "schema_conformance": SchemaConformance,
    "latency": LatencyMetric,
    "token_count": TokenCountMetric,
    "cost_estimate": CostEstimateMetric,
}


def get_metric(name: str) -> type[BaseMetric]:
    """Get a metric class by name.

    Args:
        name: The metric name.

    Returns:
        The metric class.

    Raises:
        KeyError: If metric not found.
    """
    if name not in METRIC_REGISTRY:
        available = ", ".join(sorted(METRIC_REGISTRY.keys()))
        raise KeyError(f"Metric '{name}' not found. Available metrics: {available}")
    return METRIC_REGISTRY[name]


def list_metrics() -> list[str]:
    """List all available metric names.

    Returns:
        Sorted list of metric names.
    """
    return sorted(METRIC_REGISTRY.keys())
