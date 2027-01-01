"""Configuration validator for OpenAgent Eval."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from openagent_eval.exceptions import ConfigurationError

if TYPE_CHECKING:
    from openagent_eval.config.models import Config, MetricsConfig


def validate_metric_selection(metrics: MetricsConfig) -> None:
    """Require at least one metric when validating or testing an evaluation."""
    if not (
        metrics.retrieval
        or metrics.generation
        or metrics.performance
        or metrics.cost
        or metrics.agent
    ):
        raise ConfigurationError(
            message="At least one metric must be configured",
            field="metrics",
        )


def validate_config(config: Config) -> list[str]:
    """Validate configuration and return any warnings.

    Args:
        config: The configuration to validate.

    Returns:
        List of warning messages (empty if no warnings).

    Raises:
        ConfigurationError: If configuration is invalid.
    """
    warnings: list[str] = []
    validate_metric_selection(config.metrics)

    # Validate dataset path exists. HuggingFace hub datasets (format="hf") are
    # referenced by name rather than a local file, so skip this check for them.
    dataset_path = Path(config.dataset.path)
    if not config.dataset.is_hub_dataset and not dataset_path.exists():
        raise ConfigurationError(
            message=f"Dataset file not found: {config.dataset.path}",
            field="dataset.path",
            details={"path": str(dataset_path)},
        )

    # Validate output directory is writable
    output_dir = Path(config.report.output_dir)
    if not output_dir.exists():
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            warnings.append(f"Created output directory: {output_dir}")
        except Exception as e:
            raise ConfigurationError(
                message=f"Cannot create output directory: {e}",
                field="report.output_dir",
                details={"path": str(output_dir)},
            ) from e

    # Warn about potentially expensive operations
    if config.metrics.generation and len(config.metrics.generation) > 5:
        warnings.append(
            f"Running {len(config.metrics.generation)} generation metrics may be slow and expensive"
        )

    # Warn about timeout
    if config.timeout < 60:
        warnings.append(
            "Timeout is set to less than 60 seconds, evaluations may time out"
        )

    return warnings


def find_unknown_providers(config: Config) -> list[str]:
    """Return an error for each LLM provider or retriever that doesn't exist.

    Providers installed as plugins count as known. Nothing is imported or
    created, so a missing API key or package isn't reported here.
    """
    from openagent_eval.providers.factory import (
        available_llm_providers,
        available_retrievers,
    )

    if config.pipeline == "agent":
        return []  # an agent run creates neither of them
    errors = []
    for label, name, known in (
        ("LLM provider", config.llm.provider, available_llm_providers()),
        ("retriever", config.retriever.provider, available_retrievers()),
    ):
        # Provider names ignore case and outer spaces, as in the factory.
        if name.lower().strip() not in known:
            errors.append(f"Unknown {label} '{name}'. Valid names: {', '.join(known)}")
    return errors


def find_unknown_metrics(metrics: MetricsConfig) -> list[str]:
    """Return an error that names every metric that doesn't exist, if any."""
    from openagent_eval.metrics import list_metrics

    known = list_metrics()
    names = (
        metrics.retrieval
        + metrics.generation
        + metrics.performance
        + metrics.cost
        + metrics.agent
    )
    unknown = [name for name in dict.fromkeys(names) if name not in known]
    if not unknown:
        return []
    listed = ", ".join(f"'{name}'" for name in unknown)
    return [f"Unknown metric(s) {listed}. Valid names: {', '.join(known)}"]


def uses_retriever(config: Any) -> bool:
    """Whether the config itself names a retriever or a retrieval metric.

    A generation-only config gets a default retriever it never asked for.
    """
    configured: set[str] = getattr(config, "model_fields_set", set())
    if "retriever" in configured:
        return True
    metrics = getattr(config, "metrics", None)
    requested: set[str] = getattr(metrics, "model_fields_set", set())
    return "retrieval" in requested and bool(getattr(metrics, "retrieval", None))


def validate_api_keys(config: Config) -> list[str]:
    """Check if required API keys are set.

    Args:
        config: The configuration to check.

    Returns:
        List of missing API key names.
    """
    import os

    missing_keys: list[str] = []

    provider_env_map = {
        "openai": "OPENAI_API_KEY",
        "gemini": "GEMINI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "groq": "GROQ_API_KEY",
        "openrouter": "OPENROUTER_API_KEY",
    }

    provider = config.llm.provider.lower().strip()
    if provider in provider_env_map:
        env_var = provider_env_map[provider]
        resolved_key = (
            config.llm.api_key.get_secret_value()
            if config.llm.api_key is not None
            else None
        )
        if not resolved_key and not os.environ.get(env_var):
            missing_keys.append(env_var)

    return missing_keys
