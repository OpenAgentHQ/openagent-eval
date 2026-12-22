"""Pydantic models for configuration validation."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, SecretStr, field_validator


class OutputFormat(StrEnum):
    """Output format for reports."""

    TERMINAL = "terminal"
    MARKDOWN = "markdown"
    HTML = "html"
    JSON = "json"


class LLMConfig(BaseModel):
    """LLM provider configuration."""

    provider: str = Field(
        ..., description="LLM provider name (e.g., openai, gemini, anthropic)"
    )
    model: str = Field(..., description="Model identifier (e.g., gpt-4o)")
    api_key: SecretStr | None = Field(
        None, description="API key (can use environment variable)"
    )
    temperature: float = Field(
        0.0, ge=0.0, le=2.0, description="Temperature for generation"
    )
    max_tokens: int | None = Field(None, ge=1, description="Maximum tokens to generate")
    rate_limit: float | None = Field(
        None,
        gt=0.0,
        description="Maximum LLM requests per second (None disables rate limiting)",
    )

    @field_validator("api_key")
    @classmethod
    def validate_api_key(cls, v: SecretStr | None) -> SecretStr | None:
        """Validate API key format."""
        if v is not None and len(v) < 10:
            raise ValueError("API key appears to be invalid (too short)")
        return v


class RetrieverConfig(BaseModel):
    """Retriever configuration."""

    provider: str = Field(..., description="Retriever provider name (e.g., chroma)")
    settings: dict[str, Any] = Field(
        default_factory=dict, description="Provider-specific settings"
    )
    embedder: EmbedderConfig | None = Field(
        None,
        description="Embedder config for retrievers that need local embeddings "
        "(e.g. memory, faiss, qdrant, pinecone, pgvector). Ignored by "
        "server-side embedding backends (chroma, weaviate).",
    )


class EmbedderConfig(BaseModel):
    """Embedder configuration for retrievers that embed locally.

    Example:
        ```yaml
        retriever:
          provider: memory
          embedder:
            provider: sentence_transformers
            model: all-MiniLM-L6-v2
        ```
    """

    provider: str = Field(
        ..., description="Embedder provider name (e.g., sentence_transformers)"
    )
    model: str = Field("all-MiniLM-L6-v2", description="Embedding model identifier")
    settings: dict[str, Any] = Field(
        default_factory=dict, description="Provider-specific settings (e.g. device)"
    )


class MetricsConfig(BaseModel):
    """Metrics configuration.

    Metric names must match the keys in ``openagent_eval.metrics.METRIC_REGISTRY``
    (e.g. ``context_precision``, ``context_recall``, ``mrr``, ``faithfulness``,
    ``answer_relevancy``, ``latency``, ``token_count``, ``cost_estimate``).
    """

    retrieval: list[str] = Field(
        default_factory=lambda: ["context_precision", "context_recall", "mrr"],
        description="Retrieval metrics to compute",
    )
    generation: list[str] = Field(
        default_factory=lambda: ["faithfulness", "answer_relevancy"],
        description="Generation metrics to compute",
    )
    performance: list[str] = Field(
        default_factory=lambda: ["latency"],
        description="Performance metrics to track",
    )
    cost: list[str] = Field(
        default_factory=lambda: ["token_count"],
        description="Cost metrics to track",
    )
    agent: list[str] = Field(
        default_factory=list, description="Recorded agent trace metrics"
    )


class AgentConfig(BaseModel):
    """Agent configuration for ``pipeline: agent``."""

    target: str | None = Field(
        None,
        description=(
            "Agent class as 'module:Class' or 'file.py:Class' "
            "(not needed when an agent is passed to Engine)"
        ),
    )
    settings: dict[str, Any] = Field(
        default_factory=dict, description="Keyword arguments for the agent class"
    )
    tools: str | None = Field(
        None,
        description=(
            "Tools as 'module:attribute' or 'file.py:attribute', "
            "a dict of tool name to callable"
        ),
    )
    max_steps: int = Field(
        10, ge=1, le=100, description="Most steps an agent may take per task"
    )

    @field_validator("target", "tools")
    @classmethod
    def validate_import_path(cls, v: str | None) -> str | None:
        """Require the 'module:attribute' or 'file.py:attribute' form."""
        if v is None:
            return v
        module, sep, attr = v.rpartition(":")
        if not sep or not module.strip() or not attr.strip():
            raise ValueError(
                f"must look like 'module:attribute' or 'file.py:attribute', got {v!r}"
            )
        return v.strip()


class DatasetConfig(BaseModel):
    """Dataset configuration."""

    path: str = Field(..., description="Path to dataset file")
    format: str | None = Field(
        None, description="Dataset format (json, jsonl, csv, hf)"
    )
    limit: int | None = Field(None, ge=1, description="Maximum number of items to load")
    shuffle: bool = Field(False, description="Whether to shuffle the dataset")


class CorpusCheckType(StrEnum):
    """Types of corpus checks that can be performed."""

    CONTRADICTION = "contradiction"
    STALENESS = "staleness"
    DUPLICATE = "duplicate"
    COVERAGE = "coverage"


class CorpusConfig(BaseModel):
    """Corpus audit configuration.

    Example:
        ```yaml
        corpus:
          path: ./knowledge_base/
          checks:
            - contradiction
            - staleness
            - duplicate
            - coverage
          llm_provider: openai
          model: gpt-4o-mini
          max_documents: 1000
          similarity_threshold: 0.92
          staleness_days: 365
        ```
    """

    path: str = Field(..., description="Path to the corpus directory or file")
    checks: list[CorpusCheckType] = Field(
        default_factory=lambda: list(CorpusCheckType),
        description="Which checks to perform",
    )
    llm_provider: str | None = Field(
        None, description="LLM provider for contradiction detection (LLM-as-Judge)"
    )
    model: str | None = Field(None, description="LLM model for contradiction detection")
    max_documents: int = Field(1000, ge=1, description="Maximum documents to audit")
    similarity_threshold: float = Field(
        0.92,
        ge=0.0,
        le=1.0,
        description="Embedding similarity threshold for duplicate detection",
    )
    staleness_days: int = Field(
        365,
        ge=1,
        description="Documents older than this many days are flagged as stale",
    )
    embedding_model: str = Field(
        "all-MiniLM-L6-v2", description="Embedding model for duplicate detection"
    )


class ReportConfig(BaseModel):
    """Report configuration."""

    output: OutputFormat = Field(OutputFormat.TERMINAL, description="Output format")
    output_dir: str = Field("./reports", description="Output directory for reports")
    include_examples: bool = Field(True, description="Include examples in reports")
    max_examples: int = Field(10, ge=1, description="Maximum examples to include")


class Config(BaseModel):
    """Main configuration model for OpenAgent Eval."""

    dataset: DatasetConfig = Field(..., description="Dataset configuration")
    llm: LLMConfig = Field(..., description="LLM provider configuration")
    retriever: RetrieverConfig = Field(
        default_factory=lambda: RetrieverConfig(provider="chroma"),
        description="Retriever configuration",
    )
    metrics: MetricsConfig = Field(
        default_factory=MetricsConfig, description="Metrics configuration"
    )
    report: ReportConfig = Field(
        default_factory=ReportConfig, description="Report configuration"
    )
    corpus: CorpusConfig | None = Field(
        None, description="Corpus audit configuration (optional)"
    )
    pipeline: Literal["rag", "agent"] = Field(
        "rag",
        description="'rag' (retrieve, generate, score) or 'agent' (multi-step tool use)",
    )
    agent: AgentConfig | None = Field(
        None, description="Agent configuration for pipeline 'agent'"
    )

    # Global settings
    verbose: bool = Field(False, description="Enable verbose output")
    parallel: bool = Field(True, description="Enable parallel evaluation")
    max_workers: int = Field(4, ge=1, description="Maximum parallel workers")
    timeout: float = Field(300.0, ge=1.0, description="Evaluation timeout in seconds")
    cache: bool = Field(
        False,
        description="Enable local disk caching of LLM responses (off by default)",
    )
    cache_dir: str = Field(
        ".cache/openagent_eval",
        description="Directory for the disk LLM response cache",
    )
    cache_backend: Literal["disk", "redis"] = Field(
        "disk",
        description="Where cached LLM responses are stored: 'disk' or 'redis'",
    )
    cache_url: SecretStr | None = Field(
        None,
        description=(
            "Redis URL for cache_backend 'redis'. Falls back to OAEVAL_CACHE_URL, "
            "then redis://localhost:6379/0"
        ),
    )
    cache_ttl: int | None = Field(
        None,
        ge=1,
        description="Seconds each Redis cache entry is kept (none: until cleared)",
    )

    model_config = {
        "case_sensitive": False,
        "validate_assignment": True,
    }
