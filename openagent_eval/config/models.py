"""Pydantic models for configuration validation."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Any, Literal

import httpx
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationInfo,
    field_validator,
    model_validator,
)


class OutputFormat(StrEnum):
    """Output format for reports."""

    TERMINAL = "terminal"
    MARKDOWN = "markdown"
    HTML = "html"
    JSON = "json"


class LLMConfig(BaseModel):
    """LLM provider configuration."""

    # Errors would otherwise quote the input, which can contain an API key.
    model_config = ConfigDict(hide_input_in_errors=True)

    provider: str = Field(
        ..., description="LLM provider name (e.g., openai, gemini, anthropic)"
    )
    model: str = Field(..., description="Model identifier (e.g., gpt-4o)")
    base_url: str | None = Field(None, description="API root for openai_compatible")
    api_key: SecretStr | None = Field(
        None, description="API key (can use environment variable)"
    )
    temperature: float | None = Field(
        0.0, ge=0.0, le=2.0, description="Temperature for generation"
    )
    max_tokens: int | None = Field(None, ge=1, description="Maximum tokens to generate")
    rate_limit: float | None = Field(
        None,
        gt=0.0,
        description="Maximum LLM requests per second (None disables rate limiting)",
    )

    @model_validator(mode="after")
    def _resolve_temperature(self) -> LLMConfig:
        """Keep the model default across report serialization and variant runs."""
        if self.provider.lower().strip() == "bedrock":
            # Some Converse models reject even an explicit temperature of zero.
            if "temperature" not in self.model_fields_set:
                self.temperature = None
            elif self.temperature is not None and self.temperature > 1:
                raise ValueError("Bedrock temperature must be between 0 and 1")
        elif self.temperature is None:
            raise ValueError("temperature must be a number")
        return self

    @model_validator(mode="after")
    def _validate_endpoint(self) -> LLMConfig:
        if self.provider.strip().lower() == "openai_compatible":
            if not self.base_url:
                raise ValueError("openai_compatible requires base_url")
            try:
                url = httpx.URL(self.base_url)
            except httpx.InvalidURL:
                raise ValueError("Invalid base_url") from None
            if (
                url.scheme not in {"http", "https"}
                or not url.host
                or url.userinfo
                or url.query
                or url.fragment
                or "%" in url.host
                or "\\" in self.base_url
            ):
                raise ValueError(
                    "base_url must be an HTTP(S) API root without credentials, query or fragment"
                )
        return self

    @field_validator("api_key")
    @classmethod
    def validate_api_key(
        cls, v: SecretStr | None, info: ValidationInfo
    ) -> SecretStr | None:
        """Validate API key format."""
        if info.data.get("provider", "").strip().lower() == "openai_compatible":
            return v
        if v is not None and len(v) < 10:
            raise ValueError("API key appears to be invalid (too short)")
        return v


class RetrieverConfig(BaseModel):
    """Retriever configuration."""

    model_config = ConfigDict(hide_input_in_errors=True)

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

    model_config = ConfigDict(hide_input_in_errors=True)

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

    model_config = {"extra": "forbid"}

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

    @model_validator(mode="before")
    @classmethod
    def _select_metric_groups(cls, data: Any) -> Any:
        """Keep defaults for an empty mapping, otherwise enable only named groups."""
        groups = ("retrieval", "generation", "performance", "cost", "agent")
        if isinstance(data, Mapping) and any(group in data for group in groups):
            return {**{group: [] for group in groups}, **dict(data)}
        return data


#: Sections every variant shares, so variants are compared on equal terms.
VARIANT_FIXED_SECTIONS = frozenset(
    {"dataset", "metrics", "report", "variants", "pipeline", "agent"}
)


class VariantConfig(BaseModel):
    """One configuration to compare in a multi-variant run.

    ``name`` labels the variant. Every other key overrides the base config,
    and nested sections are merged, so ``llm: {model: gpt-4o}`` keeps the
    base ``llm.provider``. A section that names a different ``provider`` than
    the base replaces the base section instead of being merged into it.
    ``dataset``, ``metrics``, ``report``, ``pipeline`` and ``agent`` can't be
    overridden: all variants run the same items, metrics and pipeline. Any
    other key must be a ``Config`` field.
    """

    model_config = ConfigDict(extra="allow", hide_input_in_errors=True)

    name: str = Field(
        ...,
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$",
        description="Variant label, used in reports",
    )

    @property
    def overrides(self) -> dict[str, Any]:
        """The config sections this variant overrides."""
        return dict(self.model_extra or {})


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
    split: str | None = Field(
        None, description="Hugging Face split to load (default: train)"
    )

    @property
    def is_hub_dataset(self) -> bool:
        """An explicit HF source may name a Hub dataset or a local directory."""
        from pathlib import Path

        return (self.format or "").strip().lower() == "hf" and not Path(
            self.path
        ).exists()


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

    variants: list[VariantConfig] = Field(
        default_factory=list,
        description="Configurations to compare on the same dataset in one run",
    )

    # Global settings
    verbose: bool = Field(False, description="Enable verbose output")
    parallel: bool = Field(True, description="Enable parallel evaluation")
    max_workers: int = Field(4, ge=1, description="Maximum parallel workers")
    timeout: float = Field(
        300.0,
        ge=1.0,
        description="Timeout per item in seconds, for retrieval and generation",
    )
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
        "hide_input_in_errors": True,
        "validate_assignment": True,
    }

    @field_validator("variants")
    @classmethod
    def validate_variants(cls, v: list[VariantConfig]) -> list[VariantConfig]:
        """Require unique names and only real, overridable config fields."""
        if len(v) == 1:
            raise ValueError("list at least two variants to compare, or none")
        names = [variant.name for variant in v]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"variant names must be unique: {', '.join(duplicates)}")
        for variant in v:
            fixed = sorted(VARIANT_FIXED_SECTIONS & variant.overrides.keys())
            if fixed:
                raise ValueError(
                    f"variant {variant.name!r} can't override {', '.join(fixed)}; "
                    "all variants share the dataset, metrics and report settings"
                )
        allowed = sorted(set(cls.model_fields) - VARIANT_FIXED_SECTIONS)
        for variant in v:
            unknown = sorted(variant.overrides.keys() - set(cls.model_fields))
            if unknown:
                raise ValueError(
                    f"variant {variant.name!r} has unknown key(s) "
                    f"{', '.join(unknown)}; a variant can override "
                    f"{', '.join(allowed)}"
                )
        return v
