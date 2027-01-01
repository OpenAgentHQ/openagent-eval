"""Run command for OpenAgent Eval."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, NoReturn

import typer
from rich.console import Console
from rich.markup import escape
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)

from openagent_eval import __version__
from openagent_eval.cli.commands._variants import (
    describe_variants,
    run_variant_comparison,
)
from openagent_eval.cli.context import get_context
from openagent_eval.cli.utils.discovery import get_config_path
from openagent_eval.cli.utils.display import display_run_result
from openagent_eval.cli.utils.exit_codes import DATASET_ERROR, exit_code_for
from openagent_eval.cli.utils.helpers import (
    apply_output_override,
    execute_evaluation,
    get_report_generator,
    load_config_from_path,
    load_dataset_for_run,
)
from openagent_eval.config.models import Config, MetricsConfig
from openagent_eval.exceptions import ConfigurationError
from openagent_eval.reports.manager import ReportManager

console = Console()
err_console = Console(stderr=True)


def run_command(
    config_path: str | None = typer.Argument(
        None,
        help="Path to configuration file. Auto-discovered if not provided.",
    ),
    output: str = typer.Option(
        None,
        "--output",
        "-o",
        help="Override output format (terminal, markdown, html, json).",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Enable verbose output.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Validate config and show evaluation plan without running.",
    ),
    metrics: str | None = typer.Option(
        None,
        "--metrics",
        "-m",
        help="Comma-separated list of metrics to run (overrides config).",
    ),
) -> None:
    """Run evaluation pipeline with the specified configuration.

    Args:
        config_path (str | None): Path to the YAML configuration file. If not provided,
            auto-discovery will search for standard config filenames in the current directory.
            Defaults to None.
        output (str): Override the output report format (terminal, markdown, html, json).
            Defaults to None.
        verbose (bool): Enable verbose output, showing the evaluation plan and detailed progress.
            Defaults to False.
        dry_run (bool): Validate the configuration and print the evaluation plan without
            executing the pipeline. Defaults to False.
        metrics (str | None): A comma-separated list of metrics to execute, overriding
            the configuration settings. Defaults to None.

    Returns:
        None. Generates evaluation reports and saves them to the configured directory.
        Raises typer.Exit(code=2) if configuration loading or validation fails,
        3 if the dataset can't be loaded, 4 for a provider error, 5 for a metric
        error and 1 for any other failure.

    Example:
        $ oaeval run config.yaml --output html --verbose
    """
    ctx = get_context()

    # Merge command-level verbose with global
    if verbose:
        ctx.verbose = True

    # Get config path (explicit or auto-discovered)
    try:
        resolved_path = get_config_path(config_path)
    except SystemExit as exc:
        raise typer.Exit(code=2) from exc

    path = resolved_path

    if not ctx.quiet and not ctx.json_output:
        console.print(f"[bold blue]OpenAgent Eval[/bold blue] v{__version__}")
        console.print(f"[dim]Configuration: {path}[/dim]\n")

    # Load configuration
    try:
        config = load_config_from_path(path)
    except ConfigurationError as e:
        console.print(f"[red]Error:[/red] {e.message}")
        raise typer.Exit(code=2) from e

    try:
        apply_output_override(config, output)
    except ConfigurationError as e:
        _exit_with_error(e)

    # Override metrics if specified
    if metrics is not None:
        _apply_metrics_override(config, metrics)

    # Dry-run mode
    if dry_run:
        try:
            _run_dry_run(config, path)
        except ConfigurationError as e:
            _exit_with_error(e)
        return

    if not (
        config.metrics.retrieval
        or config.metrics.generation
        or config.metrics.performance
        or config.metrics.cost
        or config.metrics.agent
    ):
        err_console.print(
            "[yellow]Warning:[/yellow] No metrics are selected; "
            "continuing without scoring."
        )

    if config.variants:
        try:
            dataset_items = _load_dataset(config)
            if not ctx.quiet and not ctx.json_output:
                console.print(
                    f"Comparing {len(config.variants)} variants on "
                    f"{len(dataset_items)} items...\n"
                )
            run_variant_comparison(
                config, dataset_items, console, json_output=ctx.json_output
            )
        except ConfigurationError as e:
            _exit_with_evaluation_error(e)
        return

    # Show evaluation plan if verbose
    if ctx.verbose and not ctx.json_output:
        _show_evaluation_plan(config)

    # Run evaluation with progress
    start_time = time.time()

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        console=console,
        disable=ctx.quiet or ctx.json_output,
    ) as progress:
        task = progress.add_task("Loading dataset...", total=None)
        dataset_items = _load_dataset(config)
        total_items = len(dataset_items)
        progress.update(task, description=f"Loaded {total_items} items")

        progress.update(
            task,
            description=f"Running evaluation ({total_items} items)...",
            total=total_items,
            completed=0,
        )
        try:
            report = execute_evaluation(config, dataset_items)
        except ConfigurationError as e:
            _exit_with_evaluation_error(e)
        progress.update(task, completed=total_items)

        progress.update(task, description="Generating report...")
        format_name = config.report.output.value
        manager = ReportManager()
        output_dir = Path(config.report.output_dir)
        report_path = manager.save_report(report, output_dir)

        # Also emit the requested report format to disk (terminal only prints).
        format_file: Path | None = None
        if format_name != "terminal":
            generator = get_report_generator(format_name)
            ext = {"markdown": ".md", "html": ".html", "json": ".json"}.get(
                format_name, ".txt"
            )
            # Limited JSON exports must not overwrite the full history record.
            export_dir = output_dir / "exports" if format_name == "json" else output_dir
            format_file = export_dir / f"{report_path.stem}{ext}"
            generator.generate_to_file(report, format_file)

        progress.update(task, description="Complete!")

    elapsed = time.time() - start_time

    if ctx.json_output:
        _output_json_result(report, report_path, elapsed, format_file)
    else:
        display_run_result(
            report, format_name, report_path, output_dir, verbose, format_file
        )


def _load_dataset(config: Config) -> list[dict[str, Any]]:
    """Load the dataset, or exit with the code for dataset errors."""
    try:
        return load_dataset_for_run(config)
    except ConfigurationError as e:
        _exit_with_error(e, DATASET_ERROR)


def _exit_with_evaluation_error(error: ConfigurationError) -> NoReturn:
    """Exit with the code of whatever stopped the evaluation.

    An evaluation error is wrapped in a ``ConfigurationError``, which says
    nothing about its category, so the cause decides.
    """
    _exit_with_error(error, exit_code_for(error.__cause__ or error))


def _exit_with_error(error: ConfigurationError, code: int | None = None) -> NoReturn:
    """Print a short error instead of a traceback and exit with its code."""
    # Escape: provider messages contain "[openai]" and "[providers]", which Rich
    # would otherwise treat as markup and drop.
    err_console.print(f"[red]Error:[/red] {escape(error.message)}")
    raise typer.Exit(code=exit_code_for(error) if code is None else code) from error


def _apply_metrics_override(config: Config, metrics_str: str) -> None:
    """Apply metrics override from CLI flag.

    Args:
        config: Configuration object.
        metrics_str: Comma-separated metrics string.

    Raises:
        typer.Exit: With code 2 if no name in the list is a known metric.
    """
    metric_list = [m.strip() for m in metrics_str.split(",") if m.strip()]

    # Categorize metrics
    retrieval_metrics = [
        "context_precision",
        "context_recall",
        "mrr",
        "ndcg",
        "hit_rate",
        "precision_at_k",
        "recall_at_k",
    ]
    generation_metrics = [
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
    ]
    performance_metrics = ["latency"]
    cost_metrics = ["token_count", "cost_estimate"]

    known = set(retrieval_metrics + generation_metrics + performance_metrics)
    known.update(cost_metrics)
    known.add("tool_call_correctness")
    # Without this check the run would make (paid) LLM calls and score nothing.
    if known.isdisjoint(metric_list):
        err_console.print(
            f"[red]Error:[/red] no known metric in --metrics: "
            f"{escape(metrics_str.strip() or '(empty)')}"
        )
        err_console.print(f"Valid metrics: {', '.join(sorted(known))}")
        raise typer.Exit(code=2)

    config.metrics = MetricsConfig(
        retrieval=[m for m in metric_list if m in retrieval_metrics],
        generation=[m for m in metric_list if m in generation_metrics],
        performance=[m for m in metric_list if m in performance_metrics],
        cost=[m for m in metric_list if m in cost_metrics],
        agent=[m for m in metric_list if m == "tool_call_correctness"],
    )

    dropped = [m for m in metric_list if m not in known]
    if dropped:
        err_console.print(
            f"[yellow]Warning:[/yellow] ignoring unknown metric(s): "
            f"{escape(', '.join(dropped))}"
        )


def _run_dry_run(config: Config, config_path: Path) -> None:
    """Run dry-run mode showing evaluation plan.

    Args:
        config: Configuration object.
        config_path: Path to config file.
    """
    console.print("[bold blue]OpenAgent Eval[/bold blue] - Dry Run Mode\n")

    # Show configuration summary
    console.print("[bold]Configuration Summary:[/bold]")
    console.print(f"  [dim]Config file: {config_path}[/dim]")
    console.print(f"  [dim]Dataset: {config.dataset.path}[/dim]")
    console.print(f"  [dim]LLM: {config.llm.provider} ({config.llm.model})[/dim]")
    console.print(f"  [dim]Retriever: {config.retriever.provider}[/dim]")
    console.print(f"  [dim]Output: {config.report.output.value}[/dim]")
    console.print(f"  [dim]Output dir: {config.report.output_dir}[/dim]")

    # Show metrics
    all_metrics = (
        config.metrics.retrieval
        + config.metrics.generation
        + config.metrics.performance
        + config.metrics.cost
        + config.metrics.agent
    )
    console.print(f"\n[bold]Metrics ({len(all_metrics)}):[/bold]")
    if config.metrics.retrieval:
        console.print(f"  [dim]Retrieval: {', '.join(config.metrics.retrieval)}[/dim]")
    if config.metrics.generation:
        console.print(
            f"  [dim]Generation: {', '.join(config.metrics.generation)}[/dim]"
        )
    if config.metrics.performance:
        console.print(
            f"  [dim]Performance: {', '.join(config.metrics.performance)}[/dim]"
        )
    if config.metrics.cost:
        console.print(f"  [dim]Cost: {', '.join(config.metrics.cost)}[/dim]")
    if config.metrics.agent:
        console.print(f"  [dim]Agent: {', '.join(config.metrics.agent)}[/dim]")

    # Try to load dataset
    console.print("\n[bold]Dataset:[/bold]")
    dataset_items = _load_dataset(config)
    console.print(f"  [green]OK[/green] Loaded {len(dataset_items)} items")

    if dataset_items:
        console.print("\n  [dim]Sample item:[/dim]")
        sample = dataset_items[0]
        for key, value in list(sample.items())[:3]:
            if isinstance(value, str) and len(value) > 50:
                value = value[:50] + "..."
            console.print(f"    [dim]{key}: {value}[/dim]")

    # Show warnings
    console.print("\n[bold]Warnings:[/bold]")
    if config.timeout < 60:
        console.print(
            f"  [yellow]Timeout is low ({config.timeout}s) - evaluations may time out[/yellow]"
        )
    if len(config.metrics.generation) > 5:
        console.print(
            f"  [yellow]Running {len(config.metrics.generation)} generation metrics may be slow[/yellow]"
        )

    if config.variants:
        describe_variants(config, console)

    console.print("\n[dim]This was a dry run. No evaluations were performed.[/dim]")
    console.print("[dim]Run 'oaeval run <config>' to execute the evaluation.[/dim]")


def _show_evaluation_plan(config: Config) -> None:
    """Show evaluation plan in verbose mode.

    Args:
        config: Configuration object.
    """
    console.print("[bold]Evaluation Plan:[/bold]")
    console.print(f"  Max workers: {config.max_workers}")
    console.print(f"  Timeout: {config.timeout}s")
    console.print(f"  Parallel: {config.parallel}")
    console.print("")


def _output_json_result(
    report: object, report_path: Path, elapsed: float, format_file: Path | None = None
) -> None:
    """Output result as JSON.

    Args:
        report: Evaluation report.
        report_path: Path to saved report.
        elapsed: Elapsed time in seconds.
        format_file: Optional rendered export.
    """
    import json

    result = {
        "status": "success",
        "report_path": str(report_path),
        "elapsed_seconds": round(elapsed, 2),
    }

    if hasattr(report, "summary"):
        result["summary"] = report.summary

    if format_file is not None:
        result["export_path"] = str(format_file)
    typer.echo(json.dumps(result, indent=2))
