"""Validate command for OpenAgent Eval."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import typer
from rich.console import Console
from rich.markup import escape

from openagent_eval.cli.utils.discovery import get_config_path
from openagent_eval.config.loader import load_config
from openagent_eval.config.validator import (
    find_unknown_metrics,
    find_unknown_providers,
    validate_api_keys,
    validate_config,
)
from openagent_eval.core.variants import variant_configs
from openagent_eval.datasets.factory import load_dataset
from openagent_eval.exceptions import (
    ConfigurationError,
    DatasetValidationError,
    OpenAgentEvalError,
)

if TYPE_CHECKING:
    from openagent_eval.config.models import Config

console = Console()

# How many invalid dataset entries to list
_MAX_DATASET_ERRORS = 3


def validate_command(
    config_path: str | None = typer.Argument(
        None,
        help="Path to configuration file. Auto-discovered if not provided.",
    ),
) -> None:
    """Validate configuration file syntax, schema, datasets, and providers.

    Args:
        config_path (str | None): Path to the YAML configuration file. If not provided,
            auto-discovery will search for standard config filenames in the current directory.
            Defaults to None.

    Returns:
        None. Prints validation results step-by-step and a final status summary.
        Raises typer.Exit(code=2) if validation errors are found or files are missing.

    Example:
        $ oaeval validate config.yaml
    """
    # Get config path (explicit or auto-discovered)
    try:
        path = get_config_path(config_path)
    except SystemExit as exc:
        raise typer.Exit(code=2) from exc

    console.print("[bold blue]OpenAgent Eval[/bold blue] - Configuration Validator")
    console.print(f"[dim]Config: {escape(str(path))}[/dim]\n")

    # Track validation state
    warnings: list[str] = []
    errors: list[str] = []

    # 1. Validate YAML syntax
    console.print("[bold]1. Checking YAML syntax...[/bold]")
    try:
        config = load_config(path)
        console.print("  [green]OK[/green] YAML syntax valid")
    except ConfigurationError as e:
        console.print(f"  [red]FAILED[/red] {escape(e.message)}")
        errors.append(e.message)
        # Can't continue without valid config
        _print_summary(True, warnings, errors)
        return

    # 2. Validate configuration schema
    console.print("\n[bold]2. Validating configuration schema...[/bold]")
    try:
        config_warnings = validate_config(config)
        warnings.extend(config_warnings)
        console.print("  [green]OK[/green] Configuration schema valid")
    except ConfigurationError as e:
        console.print(f"  [red]FAILED[/red] {escape(e.message)}")
        errors.append(e.message)

    # 3. Check API keys
    console.print("\n[bold]3. Checking API keys...[/bold]")
    missing_keys = validate_api_keys(config)
    if missing_keys:
        for key in missing_keys:
            msg = f"Missing API key: {key}"
            warnings.append(msg)
            console.print(f"  [yellow]WARNING[/yellow] {escape(msg)}")
    else:
        console.print("  [green]OK[/green] All required API keys configured")

    # 4. Validate dataset path
    console.print("\n[bold]4. Checking dataset...[/bold]")
    dataset_errors = _check_dataset(config)
    if dataset_errors:
        errors.extend(dataset_errors)

    # 5. Validate output directory
    console.print("\n[bold]5. Checking output directory...[/bold]")
    output_dir = Path(config.report.output_dir)
    if output_dir.exists():
        console.print(
            "  [green]OK[/green] Output directory exists: "
            f"{escape(config.report.output_dir)}"
        )
    else:
        warnings.append(f"Output directory will be created: {config.report.output_dir}")
        console.print(
            f"  [yellow]NOTE[/yellow] Will create: {escape(config.report.output_dir)}"
        )

    # 6. Check provider configuration
    console.print("\n[bold]6. Checking provider configuration...[/bold]")
    llm = escape(f"{config.llm.provider} ({config.llm.model})")
    console.print(f"  [dim]LLM: {llm}[/dim]")
    console.print(f"  [dim]Retriever: {escape(config.retriever.provider)}[/dim]")
    errors.extend(_check_providers(config))

    # 7. Check metrics
    console.print("\n[bold]7. Checking metrics...[/bold]")
    all_metrics = (
        config.metrics.retrieval
        + config.metrics.generation
        + config.metrics.performance
        + config.metrics.cost
        + config.metrics.agent
    )
    console.print(f"  [dim]Configured: {len(all_metrics)} metrics[/dim]")
    for label, names in (
        ("Retrieval", config.metrics.retrieval),
        ("Generation", config.metrics.generation),
        ("Performance", config.metrics.performance),
        ("Cost", config.metrics.cost),
        ("Agent", config.metrics.agent),
    ):
        if names:
            console.print(f"    [dim]{label}: {escape(', '.join(names))}[/dim]")
    for message in find_unknown_metrics(config.metrics):
        console.print(f"  [red]FAILED[/red] {escape(message)}")
        errors.append(message)

    # Print summary
    _print_summary(bool(errors), warnings, errors)


def _check_providers(config: Config) -> list[str]:
    """Print and return an error for each provider name that doesn't exist.

    With variants, each variant's own providers are the ones that run.
    """
    if not config.variants:
        problems = find_unknown_providers(config)
    else:
        try:
            problems = [
                f"Variant '{name}': {problem}"
                for name, variant in variant_configs(config)
                for problem in find_unknown_providers(variant)
            ]
        except ConfigurationError as e:
            problems = [e.message]
    for problem in problems:
        console.print(f"  [red]FAILED[/red] {escape(problem)}")
    return problems


def _dataset_problems(error: OpenAgentEvalError | OSError) -> list[str]:
    """Describe why a dataset failed to load, listing a few item errors if any."""
    if not isinstance(error, OpenAgentEvalError):
        return [str(error)]
    problems = [error.message]
    if isinstance(error, DatasetValidationError):
        problems += error.validation_errors[:_MAX_DATASET_ERRORS]
    return problems


def _check_dataset(config: Config) -> list[str]:
    """Load the dataset as ``oaeval run`` would and return any errors.

    Hub datasets are not checked, because loading one downloads it.
    """
    if config.dataset.is_hub_dataset:
        console.print(
            f"  Hugging Face Hub dataset: {escape(config.dataset.path)} "
            "(not downloaded)"
        )
        return []
    try:
        items = load_dataset(config.dataset)
    except (OpenAgentEvalError, OSError) as e:
        message = "Dataset can't be loaded: " + "; ".join(_dataset_problems(e))
        console.print(f"  [red]FAILED[/red] {escape(message)}")
        return [message]
    console.print(
        f"  [green]OK[/green] Dataset loaded: {escape(config.dataset.path)} "
        f"({len(items)} items)"
    )
    return []


def _print_summary(has_errors: bool, warnings: list[str], errors: list[str]) -> None:
    """Print validation summary.

    Args:
        has_errors: Whether any errors were found.
        warnings: List of warning messages.
        errors: List of error messages.
    """
    console.print("\n[bold]Summary:[/bold]")

    if has_errors:
        console.print(f"[red]FAILED[/red] {len(errors)} error(s) found")
        for error in errors:
            console.print(f"  [red]- {escape(error)}[/red]")
        console.print("\n[dim]Fix the errors above and try again.[/dim]")
        raise typer.Exit(code=2)
    else:
        console.print("[green]PASSED[/green] Configuration is valid")
        if warnings:
            console.print(f"[yellow]WARNING[/yellow] {len(warnings)} warning(s)")
            for warning in warnings:
                console.print(f"  [yellow]- {escape(warning)}[/yellow]")
        console.print("\n[dim]Ready to run: oaeval run <config>[/dim]")
