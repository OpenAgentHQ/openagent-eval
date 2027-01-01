"""Audit command for corpus health checking."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import typer
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from openagent_eval import __version__
from openagent_eval.cli.context import get_context
from openagent_eval.cli.utils.exit_codes import PROVIDER_ERROR, exit_code_for
from openagent_eval.cli.utils.helpers import load_config_from_path
from openagent_eval.config.models import LLMConfig
from openagent_eval.corpus.auditor import CorpusAuditor
from openagent_eval.corpus.models import AuditReport, IssueSeverity
from openagent_eval.exceptions import ConfigurationError, OpenAgentEvalError
from openagent_eval.exceptions.corpus import (
    CorpusAuditError,
    CorpusNotFoundError,
    CorpusValidationError,
)
from openagent_eval.providers.factory import get_llm_provider

if TYPE_CHECKING:
    from openagent_eval.config.models import CorpusConfig
    from openagent_eval.providers.base.llm import LLMProvider

console = Console()
# Errors stay off stdout, which JSON mode reserves for the report.
err_console = Console(stderr=True)


def _display_text(value: str, target: Console) -> str:
    """Preserve readable text on streams that cannot encode every character."""
    return escape(
        value.encode(target.encoding, errors="backslashreplace").decode(target.encoding)
    )


# Built-in defaults, used when neither a CLI flag nor a config value is given.
# Kept in sync with the CorpusAuditor / CorpusConfig defaults.
_DEFAULT_STALENESS_DAYS = 365
_DEFAULT_SIMILARITY_THRESHOLD = 0.92
_DEFAULT_MAX_DOCUMENTS = 1000
_DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def _resolve_audit_settings(
    corpus_cfg: CorpusConfig | None,
    *,
    corpus_path: str | None,
    checks: str | None,
    staleness_days: int | None,
    similarity_threshold: float | None,
    max_documents: int | None,
) -> tuple[str | None, str | None, int, float, int]:
    """Merge CLI flags with an optional ``corpus:`` config section.

    Precedence (highest first): an explicitly-provided CLI flag, then the
    value from the config file's ``corpus:`` section, then the built-in
    default. A CLI flag counts as "explicitly provided" when it is not
    ``None`` (the sentinel default the command declares for each option),
    mirroring how ``run`` treats its override flags.

    Returns:
        ``(corpus_path, checks, staleness_days, similarity_threshold,
        max_documents)`` with the tuning knobs resolved to concrete values.
    """
    if corpus_cfg is not None:
        if corpus_path is None:
            corpus_path = corpus_cfg.path
        if checks is None and corpus_cfg.checks:
            checks = ",".join(check.value for check in corpus_cfg.checks)
        if staleness_days is None:
            staleness_days = corpus_cfg.staleness_days
        if similarity_threshold is None:
            similarity_threshold = corpus_cfg.similarity_threshold
        if max_documents is None:
            max_documents = corpus_cfg.max_documents

    if staleness_days is None:
        staleness_days = _DEFAULT_STALENESS_DAYS
    if similarity_threshold is None:
        similarity_threshold = _DEFAULT_SIMILARITY_THRESHOLD
    if max_documents is None:
        max_documents = _DEFAULT_MAX_DOCUMENTS

    return corpus_path, checks, staleness_days, similarity_threshold, max_documents


def _build_audit_llm(
    corpus_cfg: CorpusConfig | None, provider: str | None, model: str | None
) -> LLMProvider | None:
    """Build the contradiction judge from CLI flags or the config section.

    Returns None when no LLM was asked for. Exits with code 2 when the
    settings are incomplete, and with code 4 when the provider can't be created.
    """
    if corpus_cfg is not None:
        provider = provider or corpus_cfg.llm_provider
        model = model or corpus_cfg.model
    if provider is None and model is None:
        return None
    if not provider or not model:
        err_console.print(
            "[red]Error:[/red] The contradiction check needs both an LLM provider "
            "and a model (--llm-provider and --llm-model, or corpus.llm_provider "
            "and corpus.model)."
        )
        raise typer.Exit(code=2)
    try:
        return get_llm_provider(LLMConfig(provider=provider, model=model))
    except (OpenAgentEvalError, ImportError) as e:
        err_console.print(f"[red]Error:[/red] {_display_text(str(e), err_console)}")
        raise typer.Exit(code=PROVIDER_ERROR) from e


def audit_command(
    corpus_path: str | None = typer.Argument(
        None,
        help="Path to the corpus directory or file to audit. "
        "Falls back to the config file's 'corpus.path' when omitted.",
    ),
    config_path: str | None = typer.Option(
        None,
        "--config",
        "-C",
        help="Path to a config file whose 'corpus:' section provides audit "
        "settings. Explicit CLI flags override the file's values.",
    ),
    checks: str | None = typer.Option(
        None,
        "--checks",
        "-c",
        help="Comma-separated checks to perform (contradiction, staleness, duplicate, coverage).",
    ),
    staleness_days: int | None = typer.Option(
        None,
        "--staleness-days",
        min=1,
        help="Days threshold for staleness detection. [default: 365 or config value]",
    ),
    similarity_threshold: float | None = typer.Option(
        None,
        "--similarity-threshold",
        min=0.0,
        max=1.0,
        help="Similarity threshold for duplicate detection (0.0-1.0). "
        "[default: 0.92 or config value]",
    ),
    max_documents: int | None = typer.Option(
        None,
        "--max-documents",
        min=1,
        help="Maximum documents to audit. [default: 1000 or config value]",
    ),
    llm_provider: str | None = typer.Option(
        None,
        "--llm-provider",
        help="LLM provider for the contradiction check, which is skipped without "
        "one. Falls back to 'corpus.llm_provider'.",
    ),
    llm_model: str | None = typer.Option(
        None,
        "--llm-model",
        help="LLM model for the contradiction check. Falls back to 'corpus.model'.",
    ),
    output: Literal["json"] | None = typer.Option(
        None,
        "--output",
        "-o",
        help="Output format (omit for terminal output).",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Enable verbose output.",
    ),
) -> None:
    """Audit the health of a RAG document corpus for quality and coherence.

    Args:
        corpus_path (str | None): Path to the corpus directory or file.
            Falls back to 'corpus.path' from the config file if not provided.
            Defaults to None.
        config_path (str | None): Path to a YAML config file whose 'corpus:' section
            provides settings. Defaults to None.
        checks (str | None): Comma-separated checks to perform (contradiction,
            staleness, duplicate, coverage). Defaults to None.
        staleness_days (int | None): Threshold in days to mark a document as stale.
            Defaults to None.
        similarity_threshold (float | None): Threshold (0.0-1.0) to detect duplicates.
            Defaults to None.
        max_documents (int | None): Maximum number of documents to audit. Defaults to None.
        llm_provider (str | None): LLM provider for the contradiction check.
            Defaults to None, which skips that check.
        llm_model (str | None): LLM model for the contradiction check. Defaults to None.
        output (Literal["json"] | None): Use 'json' for machine-readable JSON,
            or omit for standard terminal format. Defaults to None.
        verbose (bool): Show detailed audit metrics and diagnostic summaries.
            Defaults to False.

    Returns:
        None. Displays a health score and a list of detected corpus issues to the console,
        or outputs JSON to standard output.
        Raises typer.Exit(code=2) if config loading, corpus paths, or checks are invalid.
        Raises typer.Exit(code=4) if the LLM provider can't be created.
        Raises typer.Exit(code=6) if the audit fails or none of its checks can run.

    Example:
        $ oaeval audit ./knowledge_base/ --checks contradiction,duplicate --verbose
    """
    ctx = get_context()

    if verbose:
        ctx.verbose = True

    # Load the optional corpus config section from a config file. Explicit CLI
    # flags take precedence over the file's values (see _resolve_audit_settings).
    corpus_cfg: CorpusConfig | None = None
    if config_path is not None:
        try:
            config = load_config_from_path(Path(config_path))
        except ConfigurationError as e:
            err_console.print(
                f"[red]Error:[/red] {_display_text(e.message, err_console)}"
            )
            raise typer.Exit(code=2) from e
        corpus_cfg = config.corpus
        if corpus_cfg is None:
            err_console.print(
                f"[red]Error:[/red] No 'corpus:' section found in {_display_text(config_path, err_console)}"
            )
            raise typer.Exit(code=2)

    corpus_path, checks, staleness_days, similarity_threshold, max_documents = (
        _resolve_audit_settings(
            corpus_cfg,
            corpus_path=corpus_path,
            checks=checks,
            staleness_days=staleness_days,
            similarity_threshold=similarity_threshold,
            max_documents=max_documents,
        )
    )

    if corpus_path is None:
        err_console.print(
            "[red]Error:[/red] No corpus path provided. Pass it as an argument "
            "or set 'corpus.path' in the config file."
        )
        raise typer.Exit(code=2)

    # JSON mode prints the report alone, so its output can be piped to a parser.
    json_output = ctx.json_output or output == "json"
    quiet = ctx.quiet or json_output
    if not quiet:
        console.print(f"[bold blue]OpenAgent Eval[/bold blue] v{__version__}")
        console.print(f"[dim]Corpus: {_display_text(corpus_path, console)}[/dim]\n")

    # Validate path
    path = Path(corpus_path)
    if not path.exists():
        err_console.print(
            f"[red]Error:[/red] Path does not exist: {_display_text(corpus_path, err_console)}"
        )
        raise typer.Exit(code=2)

    # Parse checks
    check_list = None
    if checks:
        check_list = [c.strip() for c in checks.split(",") if c.strip()]
        valid_checks = {"contradiction", "staleness", "duplicate", "coverage"}
        for check in check_list:
            if check not in valid_checks:
                err_console.print(
                    f"[red]Error:[/red] Unknown check: {_display_text(check, err_console)}"
                )
                err_console.print(
                    f"[dim]Valid checks: {', '.join(sorted(valid_checks))}[/dim]"
                )
                raise typer.Exit(code=2)

    # Create auditor
    try:
        auditor = CorpusAuditor(
            llm_provider=(
                _build_audit_llm(corpus_cfg, llm_provider, llm_model)
                if check_list is None or "contradiction" in check_list
                else None
            ),
            embedding_model=(
                corpus_cfg.embedding_model if corpus_cfg else _DEFAULT_EMBEDDING_MODEL
            ),
            checks=check_list,
            staleness_days=staleness_days,
            similarity_threshold=similarity_threshold,
            max_documents=max_documents,
        )
    except CorpusValidationError as e:
        err_console.print(f"[red]Error:[/red] {_display_text(e.message, err_console)}")
        raise typer.Exit(code=2) from e

    # Run audit with progress
    start_time = time.time()

    # Animated Unicode progress is useful only on a compatible interactive stream.
    # FORCE_COLOR can enable Rich colors on a pipe without making it a terminal.
    show_progress = (
        not quiet
        and console.is_terminal
        and console.file.isatty()
        and not console.options.ascii_only
    )
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        console=console,
        disable=not show_progress,
    ) as progress:
        task = progress.add_task("Loading corpus...", total=None)

        def progress_callback(description: str, completed: int, total: int) -> None:
            progress.update(
                task, description=description, completed=completed, total=total
            )

        try:
            report = asyncio.run(
                auditor.audit(corpus_path, progress_callback=progress_callback)
            )
        except (CorpusNotFoundError, CorpusValidationError) as e:
            err_console.print(
                f"[red]Error:[/red] {_display_text(e.message, err_console)}"
            )
            raise typer.Exit(code=2) from e
        except CorpusAuditError as e:
            err_console.print(
                f"[red]Error:[/red] {_display_text(e.message, err_console)}"
            )
            raise typer.Exit(code=exit_code_for(e)) from e

    elapsed = time.time() - start_time

    # Output results
    if json_output:
        _output_json(report, elapsed)
    else:
        _display_report(report, elapsed, verbose)


def _display_report(report: AuditReport, elapsed: float, verbose: bool) -> None:
    """Display the audit report in the terminal.

    Args:
        report: The audit report.
        elapsed: Time elapsed in seconds.
        verbose: Whether to show verbose output.
    """
    # Health score panel
    separator = "-" if console.options.ascii_only else "—"
    score_color = (
        "green"
        if report.health_score >= 0.8
        else "yellow"
        if report.health_score >= 0.5
        else "red"
    )
    score_label = (
        "Healthy"
        if report.health_score >= 0.8
        else "Needs Attention"
        if report.health_score >= 0.5
        else "Unhealthy"
    )

    console.print()
    console.print(
        Panel(
            f"[{score_color} bold]{report.health_score:.1%}[/{score_color} bold] {separator} {score_label}",
            title="[bold]Corpus Health Score[/bold]",
            border_style=score_color,
        )
    )

    # Summary
    console.print(f"\n[bold]Summary:[/bold] {_display_text(report.summary, console)}")

    if report.skipped_checks:
        count = len(report.skipped_checks)
        console.print(
            f"\n[yellow]{count} check{'' if count == 1 else 's'} skipped "
            "(not part of the score):[/yellow]"
        )
        for name, reason in report.skipped_checks.items():
            console.print(
                f"  {_display_text(name, console)}: {_display_text(reason, console)}"
            )
    for warning in report.warnings:
        console.print(f"\n[yellow]Warning:[/yellow] {_display_text(warning, console)}")

    # Issues table
    if report.issues:
        table = Table(title="Issues Found", show_lines=True)
        table.add_column("Severity", style="bold", min_width=8, overflow="fold")
        table.add_column("Type", min_width=8, overflow="fold")
        table.add_column("Title", overflow="fold")
        table.add_column("Documents", overflow="fold")

        severity_styles = {
            IssueSeverity.CRITICAL: "red bold",
            IssueSeverity.HIGH: "red",
            IssueSeverity.MEDIUM: "yellow",
            IssueSeverity.LOW: "dim",
        }

        for issue in sorted(
            report.issues, key=lambda i: list(IssueSeverity).index(i.severity)
        ):
            style = severity_styles.get(issue.severity, "")
            docs = ", ".join(issue.document_ids[:3])
            if len(issue.document_ids) > 3:
                docs += f" (+{len(issue.document_ids) - 3} more)"

            table.add_row(
                f"[{style}]{issue.severity.value.upper()}[/{style}]",
                issue.issue_type.value,
                _display_text(issue.title, console),
                _display_text(docs, console),
            )

        console.print()
        console.print(table)
    elif report.skipped_checks or report.warnings:
        console.print("\nNo issues found in the checks that ran.")
    else:
        console.print("\n[green]No issues found![/green]")

    # Verbose details
    if verbose:
        console.print(
            f"\n[dim]Checks performed: {', '.join(report.checks_performed)}[/dim]"
        )
        console.print(f"[dim]Documents analyzed: {report.total_documents}[/dim]")
        console.print(f"[dim]Time elapsed: {elapsed:.1f}s[/dim]")

        # Group by type
        by_type = report.issues_by_type
        if by_type:
            console.print("\n[bold]Issues by Type:[/bold]")
            for issue_type, issues in by_type.items():
                console.print(f"  {issue_type.value}: {len(issues)}")


def _output_json(report: AuditReport, elapsed: float) -> None:
    """Output the report as JSON.

    Args:
        report: The audit report.
        elapsed: Time elapsed in seconds.
    """
    import json

    result = {
        "status": "success",
        "health_score": report.health_score,
        "total_documents": report.total_documents,
        "issues_count": len(report.issues),
        "issues": [
            {
                "type": issue.issue_type.value,
                "severity": issue.severity.value,
                "title": issue.title,
                "description": issue.description,
                "document_ids": issue.document_ids,
                "metadata": issue.metadata,
            }
            for issue in report.issues
        ],
        "checks_performed": report.checks_performed,
        "skipped_checks": report.skipped_checks,
        "warnings": report.warnings,
        "summary": report.summary,
        "elapsed_seconds": round(elapsed, 2),
    }

    # Not console.print: Rich wraps long lines, which breaks the JSON.
    typer.echo(json.dumps(result, indent=2))
